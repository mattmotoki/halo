"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in a batched block mask. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from itertools import count
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.attention_sink import fused_sink_scale_transpose
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes a size-one axis, including a single sparse tile.
_MIN_ROW_LENGTH = _TILE + 1

_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float
    dtype: torch.dtype


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """Cache one batched mask per window on the forward's position IDs. Synthetic tail tokens reach only themselves."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32, memory_format=torch.contiguous_format)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        padded = first.shape[-1]
        mask = _compiled_block_mask(mask_mod, B=batch, H=None, Q_LEN=padded, KV_LEN=padded, device=first.device)
    cache[key] = (padding_mask, mask)
    return mask


def _projection_layout(tensor: torch.Tensor, padding: int, records_grad: bool) -> torch.Tensor:
    """Keep the projected [batch, seq, heads, width] storage for every FlexAttention graph."""
    projected = tensor.transpose(1, 2)
    if padding:
        projected = torch.nn.functional.pad(projected, (0, 0, 0, 0, 0, padding))
    elif tensor.is_inference() and not torch.is_grad_enabled():
        # Give Dynamo the ordinary token-major base used by the warmed scoring graph, sharing inference storage.
        projected = projected.new_empty(0).set_(projected)
    elif projected.is_contiguous() and tensor.requires_grad == records_grad:
        return tensor
    projected = projected.contiguous()
    if projected.requires_grad != records_grad:
        # Warmup uses a token-major base for each input, including a projection frozen for this step.
        projected = projected.detach().requires_grad_(records_grad)
    return projected.transpose(1, 2)


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.shape != (batch, length):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} takes a [batch, seq] padding mask, got {tuple(attention_mask.shape)}."
        )
    if sinks.shape != (batch, query.shape[1], length, 1):
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes [batch, heads, seq, 1] sinks, got {tuple(sinks.shape)}.")
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    with (
        torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext(),
        torch.set_grad_enabled(records_grad),
        torch.autocast(query.device.type, enabled=False),
    ):
        block_mask = _block_mask(position_ids, attention_mask, sliding_window, batch, length)
        padding = max(_MIN_ROW_LENGTH - length, 0)
        query, key, value, position_bias = (
            _projection_layout(t, padding, records_grad) for t in (query, key, value, position_bias)
        )
        out, aux = _compiled_flex(
            query,
            key,
            value,
            score_mod=_relative_score_mod(position_bias),
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=key.shape[1] != query.shape[1],
            return_aux=AuxRequest(lse=True),
            kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
        )
    return fused_sink_scale_transpose(out, aux.lse, sinks), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warm_flex_call(call: _WarmupCall, batch: int, positions: torch.Tensor, records_grad: bool) -> None:
    def projected(heads, width):
        return torch.zeros(
            batch,
            positions.size(1),
            heads,
            width,
            device=positions.device,
            dtype=call.dtype,
            requires_grad=records_grad,
        ).transpose(1, 2)

    out, _ = inkling2_relative_flex_attention(
        None,
        projected(call.heads, call.head_dim),
        projected(call.kv_heads, call.head_dim),
        projected(call.kv_heads, call.head_dim),
        None,
        call.scaling,
        position_bias=projected(call.heads, call.extent),
        sinks=projected(call.heads, 1),
        position_ids=positions,
    )
    if records_grad:
        out.sum().backward()


@torch.inference_mode(False)
@torch.enable_grad()
def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype | None = None, device: torch.device | None = None
) -> None:
    """Compile one-row and dynamic-batch training and scoring calls. Multi-rank loads pass the run dtype at the fence."""
    if dtype is None and (not torch.cuda.is_available() or get_global_world_size() > 1):
        return
    calls = {
        _WarmupCall(
            m.num_heads,
            m.num_key_value_heads,
            m.head_dim,
            m.rel_extent,
            m.scaling,
            dtype or m.relative_position_bias.proj.dtype,
        )
        for m in model.modules()
        if isinstance(m, _ATTENTION_CLASSES) and m.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        # Dynamo equates axes of the same size. Keep batch and sparse tile count distinct from fixed head geometry.
        sizes = (call.heads, call.kv_heads, call.head_dim, call.extent, call.heads // call.kv_heads)
        axes = (n for n in count(2) if n not in sizes)
        many, tiles = next(axes), next(axes)
        seq = (tiles - 1) * _TILE + 3
        position_ids = torch.arange(seq, device=device).unsqueeze(0)
        for batch in (1, many):
            for records_grad in (True, False):
                _warm_flex_call(call, batch, position_ids, records_grad)
    logger.info(f"Compiled the single-row and batched {INKLING2_RELATIVE_FLEX} kernels for {len(calls)} signature(s)")
