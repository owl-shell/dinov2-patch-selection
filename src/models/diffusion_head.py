import math

import torch
import torch.nn as nn


class DDPMScheduler:

    def __init__(self, num_train_timesteps: int = 100, s: float = 0.008, device=None):
        self.num_train_timesteps = num_train_timesteps
        steps = num_train_timesteps + 1
        t = torch.linspace(0, num_train_timesteps, steps, device=device) / num_train_timesteps
        alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        self.betas = torch.clamp(betas, min=1e-4, max=0.999)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)  # (num_train_timesteps,)

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        return self

    def add_noise(self, clean_actions: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor):
        acp = self.alphas_cumprod.to(clean_actions.device)[timesteps]  # (B,)
        sqrt_acp = acp.sqrt().view(-1, 1, 1)
        sqrt_one_minus_acp = (1 - acp).sqrt().view(-1, 1, 1)
        return sqrt_acp * clean_actions + sqrt_one_minus_acp * noise

    @torch.no_grad()
    def step(self,
             model_output_noise: torch.Tensor,
             timestep: int, sample: torch.Tensor,
             prev_timestep: int | None = None,
             clip_sample: bool = True):
        t = timestep
        prev_t = prev_timestep if prev_timestep is not None else t - 1

        alpha_cumprod_t = self.alphas_cumprod[t]
        alpha_cumprod_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else torch.ones_like(alpha_cumprod_t)
        current_alpha_t = alpha_cumprod_t / alpha_cumprod_prev
        current_beta_t = 1 - current_alpha_t

        pred_original_sample = (sample - (1 - alpha_cumprod_t).sqrt() * model_output_noise) / alpha_cumprod_t.sqrt()
        if clip_sample:
            pred_original_sample = pred_original_sample.clamp(-1.0, 1.0)

        pred_original_sample_coeff = alpha_cumprod_prev.sqrt() * current_beta_t / (1 - alpha_cumprod_t)
        current_sample_coeff = current_alpha_t.sqrt() * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t)
        mean = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * sample

        if prev_t >= 0:
            variance = current_beta_t * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod_t)
            noise = torch.randn_like(sample)
            return mean + variance.clamp(min=1e-20).sqrt() * noise
        return mean


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """timesteps: (B,) long/float -> (B, dim)"""
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=timesteps.device).float() / half
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)  # (B, half)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim or dim-1)
        if self.dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb


class DiffusionActionEmbedding(nn.Module):

    def __init__(self, action_dim: int, d_model: int):
        super().__init__()
        self.action_proj = nn.Linear(action_dim, d_model)
        self.time_embed = SinusoidalTimestepEmbedding(d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )

    def forward(self, noisy_actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        act_tok = self.action_proj(noisy_actions)             # (B, H, D)
        t_emb = self.time_mlp(self.time_embed(timesteps))      # (B, D)
        return act_tok + t_emb.unsqueeze(1)


class NoisePredictionHead(nn.Module):
    
    def __init__(self, d_model: int, action_dim: int):
        super().__init__()
        self.proj = nn.Linear(d_model, action_dim)

    def forward(self, action_tokens_out: torch.Tensor) -> torch.Tensor:
        return self.proj(action_tokens_out)  # (B, H, action_dim)
