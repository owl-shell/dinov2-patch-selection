import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.patch_selection import PatchSelection
from src.models.scorer import select_top_k, select_adaptive_k, soft_mask


def grid_size(cfg) -> int:
    return cfg.data.image_size // cfg.data.patch_size


def upsample_grid_to_image(grid: np.ndarray, image_size: int) -> np.ndarray:
    g = grid.shape[0]
    factor = image_size // g
    return np.kron(grid, np.ones((factor, factor)))


@torch.no_grad()
def visualize_patch_selection(model: PatchSelection, cfg, obs_image: torch.Tensor,
                               device, out_path: str = None, sample_title: str = "",
                               return_fig: bool = False):
    was_training = model.training
    model.eval()
    img_batch = obs_image.unsqueeze(0).to(device)

    scores, _, _ = model.score_patches(img_batch)

    # soft mask M_s = sigmoid(S / tau), next to the hard selection below
    tau = model.current_temperature()
    mask_soft = soft_mask(scores, tau)                       # (1, num_patches)

    if getattr(cfg.scorer, "adaptive_k", False):
        topk_idx_full, topk_scores_full, valid_mask, k_per_sample = select_adaptive_k(
            scores,
            threshold=getattr(cfg.scorer, "adaptive_k_threshold", 0.9),
            min_k=getattr(cfg.scorer, "adaptive_k_min", 8),
            max_k=getattr(cfg.scorer, "adaptive_k_max", None),
            temperature=getattr(cfg.scorer, "adaptive_k_temperature", 1.0),
        )
        k_used = int(k_per_sample[0].item())
        topk_idx = topk_idx_full[:, :k_used]
        selection_title = f"Adaptive Top-K selected patches\n(k={k_used}/{{total}} kept)"
    else:
        topk_idx, topk_scores = select_top_k(scores, model.top_k)
        k_used = model.top_k
        selection_title = f"Top-{model.top_k} selected patches\n({model.top_k}/{{total}} kept)"

    g = grid_size(cfg)
    image_size = cfg.data.image_size

    scores_grid = scores.reshape(g, g).cpu().numpy()
    s_min, s_max = scores_grid.min(), scores_grid.max()
    scores_norm = (scores_grid - s_min) / (s_max - s_min + 1e-8)

    topk_mask_flat = np.zeros(g * g, dtype=np.float32)
    topk_mask_flat[topk_idx[0].cpu().numpy()] = 1.0
    topk_mask_grid = topk_mask_flat.reshape(g, g)

    img_np = obs_image.permute(1, 2, 0).cpu().numpy()
    heatmap_upsampled = upsample_grid_to_image(scores_norm, image_size)
    topk_upsampled = upsample_grid_to_image(topk_mask_grid, image_size)
    # not min-max normalised: the absolute value of M_s matters here
    mask_grid = mask_soft.reshape(g, g).cpu().numpy()
    mask_upsampled = upsample_grid_to_image(mask_grid, image_size)
    frac_mid = float(((mask_grid > 0.1) & (mask_grid < 0.9)).mean())

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))

    axes[0].imshow(img_np)
    axes[0].set_title("Observation")
    axes[0].axis("off")

    axes[1].imshow(img_np)
    axes[1].imshow(heatmap_upsampled, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
    axes[1].set_title("Scorer heatmap")
    axes[1].axis("off")

    axes[2].imshow(img_np)
    axes[2].imshow(topk_upsampled, cmap="Greens", alpha=0.5, vmin=0, vmax=1)
    axes[2].set_title(selection_title.format(total=g * g))
    axes[2].axis("off")

    axes[3].imshow(img_np)
    axes[3].imshow(heatmap_upsampled, cmap="inferno", alpha=0.45, vmin=0, vmax=1)
    patch_px = image_size // g
    for idx in topk_idx[0].cpu().numpy():
        row, col = divmod(int(idx), g)
        y0, x0 = row * patch_px, col * patch_px
        axes[3].add_patch(
            plt.Rectangle((x0, y0), patch_px, patch_px, fill=False,
                          edgecolor="#22C55E", linewidth=1.4)
        )
    axes[3].set_title("Scorer heatmap + Top-K outlines")
    axes[3].axis("off")

    axes[4].imshow(img_np)
    axes[4].imshow(mask_upsampled, cmap="viridis", alpha=0.6, vmin=0, vmax=1)
    axes[4].set_title(f"Soft mask $M_s=\\sigma(S/\\tau)$, $\\tau$={tau:.2f}\n"
                      f"mean={mask_grid.mean():.2f}, in 0.1-0.9 band={frac_mid:.0%}")
    axes[4].axis("off")

    fig.suptitle(sample_title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    if out_path:
        fig.savefig(out_path, dpi=150)

    if was_training:
        model.train()

    if return_fig:
        return fig
    plt.close(fig)
    return None