import torch
import torch.nn as nn


def diffusion_bc_loss(model: nn.Module, batch: dict) -> torch.Tensor:
    return model.compute_loss(batch)
