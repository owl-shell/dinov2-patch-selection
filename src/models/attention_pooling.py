"""Attention pooling: a learnable query cross-attends over the patch tokens of one view."""

import torch
import torch.nn as nn


MASK_FLOOR = 1e-6


class AttentionPoolAggregation(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 6, dropout: float = 0.0,
                 num_queries: int = 1):
        """num_queries: tokens emitted per view (1 by default)"""
        super().__init__()
        self.num_queries = int(num_queries)
        self.query = nn.Parameter(torch.randn(1, self.num_queries, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_in = nn.LayerNorm(embed_dim)
        self.norm_out = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, patch_tokens: torch.Tensor, key_padding_mask: torch.Tensor | None = None,
                soft_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N = patch_tokens.shape[0], patch_tokens.shape[1]
        q = self.query.expand(B, -1, -1)               # (B, m, D)
        kv = self.norm_in(patch_tokens)                 # (B, k, D)

        attn_mask = None
        if soft_mask is not None:
            # (B, 1, N) -> (B*num_heads, 1, N), the shape nn.MultiheadAttention wants
            bias = torch.log(soft_mask.clamp_min(MASK_FLOOR)).unsqueeze(1)      # (B, 1, N)
            # same mask for every query: (B*num_heads, m, N)
            bias = bias.expand(B, self.num_queries, bias.shape[-1]).contiguous()
            attn_mask = bias.repeat_interleave(self.attn.num_heads, dim=0)

        pooled, _ = self.attn(query=q, key=kv, value=kv, key_padding_mask=key_padding_mask,
                              attn_mask=attn_mask, need_weights=False)
        pooled = pooled + q                              # residual around the query
        pooled = pooled + self.mlp(self.norm_out(pooled))
        return pooled  # (B, m, D)