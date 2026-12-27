"""Patch scorer S and the mask losses."""

import math

import torch
import torch.nn as nn


class ScorerNetwork(nn.Module):

    def __init__(self, image_size: int, patch_size: int, hidden_dim: int = 64,
                 use_dino_attention_input: bool = False, mask_budget: float = 0.5):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.hidden_dim = hidden_dim
        self.use_dino_attention_input = use_dino_attention_input

        # stride-2 convs down to patch_size
        self.conv = nn.Sequential(
            nn.Conv2d(3, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )
        self.pool_to_grid = nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size))
        # per-patch hidden feature
        self.local_feature_head = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        self.mask_head = nn.Conv2d(hidden_dim, 1, kernel_size=1)

        rho = min(max(float(mask_budget), 1e-3), 1 - 1e-3)
        self.mask_bias = nn.Parameter(torch.tensor([math.log((1 - rho) / rho)]))

        score_in_dim = hidden_dim + (1 if use_dino_attention_input else 0)
        self.score_mlp = nn.Sequential(
            nn.Linear(score_in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def analyze(self, images: torch.Tensor) -> torch.Tensor:
        """images -> per-patch feature map"""
        feats = self.conv(images)
        feats = self.pool_to_grid(feats)                 # (B, hidden_dim, grid, grid)
        local_feats = self.local_feature_head(feats)     # (B, hidden_dim, grid, grid)
        return local_feats

    def propose_mask(self, local_feats: torch.Tensor) -> torch.Tensor:
        """auxiliary logits S' (B, num_patches), only for L_distill"""
        mask_logits = self.mask_head(local_feats)        # (B, 1, grid, grid)
        return mask_logits.flatten(2).squeeze(1)         # (B, num_patches)

    def score(self, local_feats: torch.Tensor,
              dinov2_attention: torch.Tensor | None = None) -> torch.Tensor:
        """raw score logits (B, num_patches)"""
        feats_flat = local_feats.flatten(2).transpose(1, 2)   # (B, num_patches, hidden_dim)
        if self.use_dino_attention_input:
            if dinov2_attention is None:
                raise ValueError(
                    "use_dino_attention_input=True but no dinov2_attention was passed"
                )
            feats_flat = torch.cat([feats_flat, dinov2_attention.unsqueeze(-1)], dim=-1)
        return self.score_mlp(feats_flat).squeeze(-1)          # (B, num_patches)

    # alias of score()
    def refine(self, local_feats: torch.Tensor,
               dinov2_attention: torch.Tensor | None = None) -> torch.Tensor:
        return self.score(local_feats, dinov2_attention)


def soft_mask(scores: torch.Tensor, temperature: float = 1.0,
              normalize: bool = False, bias: torch.Tensor | float = 0.0) -> torch.Tensor:
    s = scores
    if normalize:
        mu = s.mean(dim=1, keepdim=True)
        sd = s.std(dim=1, keepdim=True) + 1e-6
        s = (s - mu) / sd
    return torch.sigmoid((s - bias) / max(temperature, 1e-6))


def mask_sparsity_loss(mask: torch.Tensor, target: float | None = None) -> torch.Tensor:
    """target=None: mean(M_s), plain L1.  target=rho: (mean(M_s) - rho)^2 per image."""
    per_image = mask.mean(dim=1)              # (B,) - not a single batch-wide scalar
    if target is None:
        return per_image.mean()
    return ((per_image - target) ** 2).mean()


def mask_bimodality_loss(mask: torch.Tensor) -> torch.Tensor:
    """4*M*(1-M): 0 at M=0 or 1, 1 at M=0.5. pushes the mask towards binary values"""
    return (4.0 * mask * (1.0 - mask)).mean()


def mask_consistency_loss(mask: torch.Tensor, batch_size: int, obs_horizon: int,
                          num_cameras: int) -> torch.Tensor:
    if obs_horizon < 2:
        return mask.new_zeros(())
    N = mask.shape[-1]
    m = mask.reshape(batch_size, obs_horizon, num_cameras, N)
    return (m[:, 1:] - m[:, :-1]).pow(2).mean()


def select_top_k(scores: torch.Tensor, k: int):

    k = min(k, scores.shape[1])
    topk_scores, topk_indices = torch.topk(scores, k=k, dim=1, largest=True, sorted=True)
    return topk_indices, topk_scores


def select_adaptive_k(scores: torch.Tensor, threshold: float = 0.9,
                       min_k: int = 8, max_k: int | None = None,
                       temperature: float = 1.0):

    B, N = scores.shape
    if max_k is None:
        max_k = N
    max_k = min(max_k, N)
    min_k = min(min_k, max_k)

    probs = torch.softmax(scores / temperature, dim=1)              # (B, N)
    sorted_probs, sorted_idx = torch.sort(probs, dim=1, descending=True)
    cumsum = torch.cumsum(sorted_probs, dim=1)                       # (B, N)

    reached = cumsum >= threshold                                    # (B, N) bool
    any_reached = reached.any(dim=1)
    first_reach_idx = reached.float().argmax(dim=1)
    k_per_sample = torch.where(
        any_reached, first_reach_idx + 1, torch.full_like(first_reach_idx, N)
    )
    k_per_sample = k_per_sample.clamp(min=min_k, max=max_k)          # (B,)

    topk_indices = sorted_idx[:, :max_k]                              # (B, max_k)
    topk_scores = torch.gather(scores, dim=1, index=topk_indices)      # (B, max_k)
    position = torch.arange(max_k, device=scores.device).unsqueeze(0)  # (1, max_k)
    valid_mask = position < k_per_sample.unsqueeze(1)                 # (B, max_k)

    return topk_indices, topk_scores, valid_mask, k_per_sample
