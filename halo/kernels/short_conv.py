"""Token-major causal depthwise convolution with optional per-head, per-token taps."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_DTYPES = (torch.float32, torch.bfloat16)
_MASK_TYPES = (torch.bool, torch.int32, torch.int64, torch.float32)
_TOKEN_TILE = tl.constexpr(16)
_CHANNEL_TILE = 64
_MAX_TAPS = 8
_MAX_HEAD_WIDTH = 256
_MAX_GRID_YZ = 65535
_META_ARGS = ("seq", "mk", "mb", "ms", "pk", "pb", "ps")
_DY_STRIDES = ("yb", "ys", "yh")


def _plain_tensor(x):
    return (
        type(x) in (torch.Tensor, torch.nn.Parameter)
        and x.layout == torch.strided
        and not x.is_nested
        and not x.is_neg()
    )


def _supports_short_conv(x, weight, bias=None, conv_mask=None, position_ids=None, *, dynamic_weights=None) -> bool:
    """Whether these tensors fit a token-major launch on the same CUDA device."""
    if not _plain_tensor(x) or not x.is_cuda or x.ndim != 3 or min(x.shape) == 0:
        return False
    inputs = (x, weight, bias, dynamic_weights)
    if any(
        not _plain_tensor(t) or t.device != x.device or t.dtype not in _DTYPES or not t.is_contiguous()
        for t in inputs
        if t is not None
    ):
        return False
    b, s, h = x.shape
    if weight is None or weight.ndim != 2 or b > _MAX_GRID_YZ:
        return False
    width, k = weight.shape if dynamic_weights is None else reversed(weight.shape)
    if (
        width != h
        or not 1 <= k <= _MAX_TAPS
        or (bias is not None and (bias.shape != (h,) or bias.dtype != weight.dtype))
    ):
        return False
    if dynamic_weights is not None:
        if dynamic_weights.ndim != 4 or dynamic_weights.shape[:2] != (b, s) or dynamic_weights.shape[-1] != k:
            return False
        heads = dynamic_weights.shape[-2]
        if bias is not None or not 1 <= heads <= _MAX_GRID_YZ or h % heads or h // heads > _MAX_HEAD_WIDTH:
            return False
    elif triton.cdiv(h, _CHANNEL_TILE) > _MAX_GRID_YZ:
        return False
    return all(
        _plain_tensor(t)
        and t.device == x.device
        and t.dtype in dtypes
        and not t.requires_grad
        and t.ndim == 2
        and t.shape[0] in (1, b)
        and t.shape[1] == s
        for t, dtypes in ((conv_mask, _MASK_TYPES), (position_ids, (torch.int32, torch.int64)))
        if t is not None
    )


@triton.jit
def _mask_value(ptr, kind, offset, valid):
    if kind == 1:
        value = (tl.load(ptr + offset, valid, 0) != 0).to(tl.float32)
    elif kind == 2:
        value = tl.load(ptr.to(tl.pointer_type(tl.int32)) + offset, valid, 0).to(tl.float32)
    elif kind == 3:
        value = tl.load(ptr.to(tl.pointer_type(tl.int64)) + offset, valid, 0).to(tl.float32)
    elif kind == 4:
        value = tl.load(ptr.to(tl.pointer_type(tl.float32)) + offset, valid, 0)
    else:
        value = tl.full(offset.shape, 1, tl.float32)
    return value


@triton.jit
def _reach(ptr, kind, offset, valid, K: tl.constexpr, HEADS: tl.constexpr):
    if kind == 2:
        distance = tl.load(ptr.to(tl.pointer_type(tl.int32)) + offset, valid, 0).to(tl.int64)
    elif kind == 3:
        distance = tl.load(ptr.to(tl.pointer_type(tl.int64)) + offset, valid, 0)
    else:
        distance = tl.full(offset.shape, K, tl.int64)
    # The static convolution removes crossings only at positive lags.
    return distance if HEADS else tl.maximum(distance, 0)


@triton.jit
def _tile(H: tl.constexpr, HEADS: tl.constexpr, BH: tl.constexpr):
    d: tl.constexpr = H // HEADS if HEADS else BH
    batch = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0) * _TOKEN_TILE + tl.arange(0, _TOKEN_TILE)
    c = tl.arange(0, BH)
    h = tl.program_id(1) * d + c
    return batch, t, h, (h < H) & (c < d)


@triton.jit
def _tap(w, dynamic, lag, row, h, valid_t, valid_h, H: tl.constexpr, K: tl.constexpr, HEADS: tl.constexpr):
    if HEADS:
        static = tl.load(w + lag * H + h, valid_h, 0).to(tl.float32)
        projected = tl.load(dynamic + (row * HEADS + tl.program_id(1)) * K + lag, valid_t, 0).to(tl.float32)
        tap = static[None, :] + projected[:, None]
    else:
        tap = tl.load(w + h * K + K - 1 - lag, valid_h, 0).to(tl.float32)[None, :]
    return tap


@triton.jit(do_not_specialize=_META_ARGS, do_not_specialize_on_alignment=("x", "w", "bias", "dyn", "mask", "pos"))
def _forward(
    x,
    w,
    bias,
    dyn,
    mask,
    pos,
    out,
    seq,
    mk,
    mb: tl.int64,
    ms: tl.int64,
    pk,
    pb: tl.int64,
    ps: tl.int64,
    H: tl.constexpr,
    K: tl.constexpr,
    HEADS: tl.constexpr,
    BIAS: tl.constexpr,
    SCALE: tl.constexpr,
    BH: tl.constexpr,
):
    b, t, h, vh = _tile(H, HEADS, BH)
    row = b * seq + t
    valid = (t < seq)[:, None] & vh[None, :]
    residual = tl.load(x + row[:, None] * H + h[None, :], valid, 0).to(tl.float32)
    acc = tl.full((_TOKEN_TILE, BH), 0, tl.float32)
    if BIAS:
        acc += tl.load(bias + h, vh, 0).to(tl.float32)[None, :]
    reach = _reach(pos, pk, b * pb + t.to(tl.int64) * ps, t < seq, K, HEADS)
    for tap in tl.static_range(K):
        lag = tap if HEADS else K - 1 - tap
        use = (t < seq) & (t >= lag) & (reach >= lag)
        mask_val = _mask_value(mask, mk, b * mb + (t - lag).to(tl.int64) * ms, use)
        value = tl.load(x + (row - lag)[:, None] * H + h[None, :], use[:, None] & vh[None, :], 0).to(tl.float32)
        weight = _tap(w, dyn, lag, row, h, t < seq, vh, H, K, HEADS)
        if HEADS:
            acc += (value * mask_val[:, None]) * weight
        else:
            # The native causal convolution accumulates taps from oldest to newest using FMA.
            acc = tl.fma(value * mask_val[:, None], weight, acc)
    tl.store(out + row[:, None] * H + h[None, :], (acc + residual) * SCALE, valid)


@triton.jit(
    do_not_specialize=(*_META_ARGS, *_DY_STRIDES), do_not_specialize_on_alignment=("w", "dyn", "mask", "pos", "dy")
)
def _input_grad(
    dy,
    w,
    dyn,
    mask,
    pos,
    dx,
    seq,
    mk,
    mb: tl.int64,
    ms: tl.int64,
    pk,
    pb: tl.int64,
    ps: tl.int64,
    yb: tl.int64,
    ys: tl.int64,
    yh: tl.int64,
    H: tl.constexpr,
    K: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    BH: tl.constexpr,
):
    b, t, h, vh = _tile(H, HEADS, BH)
    row = b * seq + t
    base = dy + b * yb + h[None, :].to(tl.int64) * yh
    grad = tl.load(base + (t.to(tl.int64) * ys)[:, None], (t < seq)[:, None] & vh[None, :], 0).to(tl.float32) * SCALE
    acc = tl.full((_TOKEN_TILE, BH), 0, tl.float32)
    for lag in tl.static_range(K):
        dest = t + lag
        use = (dest < seq) & (_reach(pos, pk, b * pb + dest.to(tl.int64) * ps, dest < seq, K, HEADS) >= lag)
        g = tl.load(base + (dest.to(tl.int64) * ys)[:, None], use[:, None] & vh[None, :], 0).to(tl.float32)
        weight = _tap(w, dyn, lag, row + lag, h, use, vh, H, K, HEADS)
        if HEADS:
            acc += (g * SCALE) * weight
        else:
            acc = tl.fma(g * SCALE, weight, acc)
    mask_val = _mask_value(mask, mk, b * mb + t.to(tl.int64) * ms, t < seq)
    tl.store(dx + row[:, None] * H + h[None, :], grad + acc * mask_val[:, None], (t < seq)[:, None] & vh[None, :])


@triton.jit(
    do_not_specialize=(*_META_ARGS, *_DY_STRIDES, "grad_bits"),
    do_not_specialize_on_alignment=("x", "dy", "mask", "pos", "dw", "db", "dd"),
)
def _tap_grad(
    x,
    dy,
    mask,
    pos,
    dw,
    db,
    dd,
    seq,
    mk,
    mb: tl.int64,
    ms: tl.int64,
    pk,
    pb: tl.int64,
    ps: tl.int64,
    yb: tl.int64,
    ys: tl.int64,
    yh: tl.int64,
    grad_bits,
    H: tl.constexpr,
    K: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    BH: tl.constexpr,
):
    b, t, h, vh = _tile(H, HEADS, BH)
    row = b * seq + t
    offsets = b * yb + t.to(tl.int64)[:, None] * ys + h.to(tl.int64)[None, :] * yh
    grad = tl.load(dy + offsets, (t < seq)[:, None] & vh[None, :], 0).to(tl.float32) * SCALE
    group = b * tl.num_programs(0) + tl.program_id(0)
    if grad_bits & 2:
        tl.store(db + group * H + h, tl.sum(grad, 0), vh)
    if grad_bits & 5:
        reach = _reach(pos, pk, b * pb + t.to(tl.int64) * ps, t < seq, K, HEADS)
        for lag in tl.static_range(K):
            use = (t < seq) & (t >= lag) & (reach >= lag)
            mask_val = _mask_value(mask, mk, b * mb + (t - lag).to(tl.int64) * ms, use)
            value = tl.load(x + (row - lag)[:, None] * H + h[None, :], use[:, None] & vh[None, :], 0).to(tl.float32)
            term = grad * (value * mask_val[:, None])
            if grad_bits & 1:
                index = (group * K + lag) * H + h if HEADS else (group * H + h) * K + K - 1 - lag
                tl.store(dw + index, tl.sum(term, 0), vh)
            if HEADS and grad_bits & 4:
                tl.store(dd + (row * HEADS + tl.program_id(1)) * K + lag, tl.sum(term, 1), t < seq)


def _metadata(t, placeholder):
    # One pointer signature covers optional metadata and the dtypes used by the collators.
    if t is None:
        return triton.reinterpret(placeholder, tl.uint8), (0, 0, 0)
    return triton.reinterpret(t, tl.uint8), (
        _MASK_TYPES.index(t.dtype) + 1,
        t.stride(0) if t.shape[0] > 1 else 0,
        t.stride(1),
    )


class _ShortConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mask, positions, dynamic):
        b, s, h = x.shape
        heads = 0 if dynamic is None else dynamic.shape[-2]
        k = weight.shape[0 if heads else 1]
        bh = triton.next_power_of_2(h // heads) if heads else _CHANNEL_TILE
        grid = (triton.cdiv(s, _TOKEN_TILE.value), heads or triton.cdiv(h, bh), b)
        scale = 1 / math.sqrt((2 if heads else 1) * k + 1)
        mask_ptr, m = _metadata(mask, x)
        pos_ptr, p = _metadata(positions, x)
        y = torch.empty_like(x)
        with torch.cuda.device_of(x):
            _forward[grid](
                x,
                weight,
                weight if bias is None else bias,
                weight if dynamic is None else dynamic,
                mask_ptr,
                pos_ptr,
                y,
                s,
                *m,
                *p,
                h,
                k,
                heads,
                bias is not None,
                scale,
                bh,
                enable_fp_fusion=False,
            )
        # The input gradient reads only weights. Frozen convolutions need no saved activation.
        ctx.save_for_backward(
            x if ctx.needs_input_grad[1] or ctx.needs_input_grad[5] else None, weight, dynamic, mask, positions
        )
        ctx.grid = grid
        ctx.geometry = (h, k, heads, scale, bh)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, w, dyn, mask, pos = ctx.saved_tensors
        h, k, heads, scale, bh = ctx.geometry
        b, s, _ = grad.shape
        need_x, need_w, need_b, _, _, need_d = ctx.needs_input_grad
        dy = grad.resolve_neg()
        mask_ptr, m = _metadata(mask, w)
        pos_ptr, p = _metadata(pos, w)
        dx = dw = db = dd = None
        with torch.cuda.device_of(w):
            if need_x:
                dx = torch.empty_like(dy, memory_format=torch.contiguous_format)
                _input_grad[ctx.grid](
                    dy,
                    w,
                    w if dyn is None else dyn,
                    mask_ptr,
                    pos_ptr,
                    dx,
                    s,
                    *m,
                    *p,
                    *dy.stride(),
                    h,
                    k,
                    heads,
                    scale,
                    bh,
                    enable_fp_fusion=False,
                )
            if need_w or need_b or need_d:
                groups = b * ctx.grid[0]
                # Unused destinations retain the pointer signature of the training warm-up.
                unused = triton.reinterpret(w, tl.float32)
                partial_w = w.new_empty((groups, *w.shape), dtype=torch.float32) if need_w else unused
                partial_b = w.new_empty((groups, h), dtype=torch.float32) if need_b else unused
                dd = torch.empty_like(dyn) if need_d else None
                _tap_grad[ctx.grid](
                    x if x is not None else dy,
                    dy,
                    mask_ptr,
                    pos_ptr,
                    partial_w,
                    partial_b,
                    dd if dd is not None else (w if dyn is None else dyn),
                    s,
                    *m,
                    *p,
                    *dy.stride(),
                    int(need_w) | int(need_b) << 1 | int(need_d) << 2,
                    h,
                    k,
                    heads,
                    scale,
                    bh,
                    enable_fp_fusion=False,
                )
                if need_w:
                    dw = partial_w.sum(0).to(w.dtype)
                if need_b:
                    db = partial_b.sum(0).to(w.dtype)
        return dx, dw, db, None, None, dd


def fused_short_conv(
    x, weight, bias=None, conv_mask=None, position_ids=None, *, dynamic_weights=None, allow_fallback=False
):
    """Convolve [B,S,H] with [H,K] chronological taps or [K,H] lag taps plus [B,S,heads,K] projected weights."""
    if not _supports_short_conv(x, weight, bias, conv_mask, position_ids, dynamic_weights=dynamic_weights):
        if allow_fallback:
            return None
        raise ValueError(
            "short convolution requires matching contiguous bf16/fp32 CUDA states and weights, with 1..8 taps"
        )
    return _ShortConv.apply(x, weight, bias, conv_mask, position_ids, dynamic_weights)


@torch.enable_grad()
def warm_short_conv(
    device, hidden_size, kernel_size, input_dtype, weight_dtype, *, num_heads=0, dynamic_dtype=None, bias=False
):
    """Warm all three kernels for one convolution layout, including frozen and trainable weights."""
    if torch.device(device).type != "cuda" or not 1 <= kernel_size <= _MAX_TAPS or hidden_size <= 0:
        return
    if (num_heads or triton.cdiv(hidden_size, _CHANNEL_TILE)) > _MAX_GRID_YZ:
        return
    if num_heads and (hidden_size % num_heads or hidden_size // num_heads > _MAX_HEAD_WIDTH):
        return
    x = torch.zeros(1, 2, hidden_size, device=device, dtype=input_dtype, requires_grad=True)
    shape = (kernel_size, hidden_size) if num_heads else (hidden_size, kernel_size)
    w = torch.zeros(shape, device=device, dtype=weight_dtype, requires_grad=True)
    b = torch.zeros(hidden_size, device=device, dtype=weight_dtype, requires_grad=True) if bias else None
    dyn = None
    if num_heads:
        dyn = torch.zeros(1, 2, num_heads, kernel_size, device=device, dtype=dynamic_dtype, requires_grad=True)
    y = fused_short_conv(x, w, b, dynamic_weights=dyn)
    torch.autograd.grad(y, tuple(t for t in (x, w, b, dyn) if t is not None), torch.ones_like(y))
