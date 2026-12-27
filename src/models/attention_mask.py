import torch


def build_block_causal_mask(block_sizes: list[int], device=None) -> torch.Tensor:

    seq_len = sum(block_sizes)
    block_id = torch.zeros(seq_len, dtype=torch.long, device=device)
    start = 0
    for b_idx, size in enumerate(block_sizes):
        block_id[start:start + size] = b_idx
        start += size

    # mask[i, j] = True iff query i's block >= key j's block
    query_block = block_id.unsqueeze(1)  # (seq_len, 1)
    key_block = block_id.unsqueeze(0)    # (1, seq_len)
    mask = query_block >= key_block      # (seq_len, seq_len), True = allowed
    return mask


def to_additive_mask(bool_mask: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    
    additive = torch.zeros_like(bool_mask, dtype=dtype)
    additive = additive.masked_fill(~bool_mask, float("-inf"))
    return additive
