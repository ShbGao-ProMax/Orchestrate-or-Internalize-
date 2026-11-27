
from typing import Tuple

import torch
import torch.nn.functional as F

from lmms_engine.utils.import_utils import is_flash_attn_2_available

if is_flash_attn_2_available():
    from flash_attn import flash_attn_varlen_func
else:
    flash_attn_varlen_func = None


def fa2_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: Tuple[int, int] = (-1, -1),
    dropout_p: float = 0.0,
) -> torch.Tensor:
    assert flash_attn_varlen_func is not None, "flash_attn is not installed; use backend='sdpa' or install flash-attn."
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=causal,
        softmax_scale=softmax_scale,
        window_size=window_size,
        dropout_p=dropout_p,
    )


def sdpa_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: Tuple[int, int] = (-1, -1),
    dropout_p: float = 0.0,
) -> torch.Tensor:
    total_q, num_heads_q, head_dim = q.shape
    total_k, num_heads_k, _ = k.shape

    if num_heads_k != num_heads_q:
        assert (
            num_heads_q % num_heads_k == 0
        ), f"num_heads_q ({num_heads_q}) must be divisible by num_heads_k ({num_heads_k})"
        repeat = num_heads_q // num_heads_k
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

    q_ = q.transpose(0, 1).unsqueeze(0)
    k_ = k.transpose(0, 1).unsqueeze(0)
    v_ = v.transpose(0, 1).unsqueeze(0)

    device = q.device
    q_seq_id = torch.zeros(total_q, dtype=torch.long, device=device)
    q_seq_id[cu_seqlens_q[1:-1].long()] = 1
    q_seq_id = q_seq_id.cumsum(0)

    k_seq_id = torch.zeros(total_k, dtype=torch.long, device=device)
    k_seq_id[cu_seqlens_k[1:-1].long()] = 1
    k_seq_id = k_seq_id.cumsum(0)

    allow = q_seq_id.unsqueeze(1) == k_seq_id.unsqueeze(0)

    if causal or window_size != (-1, -1):
        q_starts = cu_seqlens_q[q_seq_id]
        k_starts = cu_seqlens_k[k_seq_id]
        q_pos = (torch.arange(total_q, device=device) - q_starts).unsqueeze(1)
        k_pos = (torch.arange(total_k, device=device) - k_starts).unsqueeze(0)

        if causal:
            offset = max_seqlen_k - max_seqlen_q
            allow &= k_pos <= (q_pos + offset)

        left, right = window_size
        if left >= 0:
            allow &= k_pos >= (q_pos - left)
        if right >= 0:
            allow &= k_pos <= (q_pos + right)

    attn_mask = torch.zeros(total_q, total_k, dtype=q.dtype, device=device)
    attn_mask.masked_fill_(~allow, float("-inf"))
    attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)

    out = F.scaled_dot_product_attention(
        q_,
        k_,
        v_,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        scale=softmax_scale,
        is_causal=False,
    )
    return out.squeeze(0).transpose(0, 1).contiguous()


_BACKENDS = {
    "flash_attention_2": fa2_varlen_attn,
    "sdpa": sdpa_varlen_attn,
}


def varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: Tuple[int, int] = (-1, -1),
    dropout_p: float = 0.0,
    backend: str = "flash_attention_2",
) -> torch.Tensor:
    if backend not in _BACKENDS:
        raise ValueError(f"Unknown attention backend: {backend!r}. Available: {list(_BACKENDS)}")
    return _BACKENDS[backend](
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        causal=causal,
        softmax_scale=softmax_scale,
        window_size=window_size,
        dropout_p=dropout_p,
    )


__all__ = ["fa2_varlen_attn", "sdpa_varlen_attn", "varlen_attn"]
