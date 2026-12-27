import torch
import torch.nn as nn

from .attention_mask import build_block_causal_mask, to_additive_mask


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, additive_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=additive_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class PolicyTransformer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, action_horizon: int,
                 mlp_ratio: float = 4.0, dropout: float = 0.1, goal_conditioning: bool = True,
                 num_views: int = 1, num_goal_views: int = 1):
        super().__init__()
        self.d_model = d_model
        self.action_horizon = action_horizon
        self.goal_conditioning = goal_conditioning
        self.num_views = num_views
        self.num_goal_views = num_goal_views if goal_conditioning else 0

        # block-type embeddings: 0=Obs, 1=Goal, 2=Action
        self.block_type_embed = nn.Embedding(3, d_model)
        # positions inside the Action block
        self.action_pos_embed = nn.Parameter(torch.randn(1, action_horizon, d_model) * 0.02)
        # per-view embedding so the Obs block can tell the cameras apart
        if num_views > 1:
            self.view_pos_embed = nn.Parameter(torch.randn(1, num_views, d_model) * 0.02)
        # same for the Goal block
        if self.num_goal_views > 1:
            self.goal_view_pos_embed = nn.Parameter(
                torch.randn(1, self.num_goal_views, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # Obs, (Goal,) Action
        block_sizes = ([num_views, self.num_goal_views, action_horizon] if goal_conditioning
                        else [num_views, action_horizon])
        mask = build_block_causal_mask(block_sizes)
        self.register_buffer("additive_mask", to_additive_mask(mask), persistent=False)

    def forward(self, obs_token: torch.Tensor, goal_token: torch.Tensor | None,
                action_tokens: torch.Tensor) -> torch.Tensor:
        """obs_token: (B, V, D), where V must equal num_views."""

        device = obs_token.device

        obs = obs_token + self.block_type_embed(torch.zeros(1, dtype=torch.long, device=device))
        if self.num_views > 1:
            obs = obs + self.view_pos_embed
        act_type = self.block_type_embed(torch.full((1,), 2, dtype=torch.long, device=device))
        act = action_tokens + act_type + self.action_pos_embed

        if self.goal_conditioning:
            goal = goal_token + self.block_type_embed(torch.ones(1, dtype=torch.long, device=device))
            if self.num_goal_views > 1:
                goal = goal + self.goal_view_pos_embed
            x = torch.cat([obs, goal, act], dim=1)  # (B, V+Vg+H, D)
            action_slice_start = self.num_views + self.num_goal_views
        else:
            x = torch.cat([obs, act], dim=1)  # (B, V+H, D)
            action_slice_start = self.num_views

        mask = self.additive_mask.to(dtype=x.dtype)
        for block in self.blocks:
            x = block(x, mask)
        x = self.final_norm(x)

        action_out = x[:, action_slice_start:, :]  # slice off everything before the Action block
        return action_out
