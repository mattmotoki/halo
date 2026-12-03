"""Inkling-2-Mini's pair of RMS norms and its tanh-gated message blend."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

_STATE_STRIDES = ("xr", "xc", "mr", "mc")
_LOGIT_STRIDES = ("fr", "fc", "gr", "gc")
_GATE_DTYPES = (torch.float32, torch.bfloat16)
_MAX_WIDTH = 65536


def supports_message_gate(hidden: torch.Tensor, message: torch.Tensor) -> bool:
    """Whether the two states can share a row kernel on this device."""
    return (
        type(hidden) is torch.Tensor
        and type(message) is torch.Tensor
        and hidden.is_cuda
        and hidden.device == message.device
        and hidden.layout == message.layout == torch.strided
        and not hidden.is_nested
        and not message.is_nested
        and hidden.shape == message.shape
        and hidden.ndim > 0
        and 0 < hidden.shape[-1] <= _MAX_WIDTH
        and hidden.dtype in _GATE_DTYPES
        and message.dtype in _GATE_DTYPES
    )


def _rows(x: torch.Tensor) -> torch.Tensor:
    # Unbinding the four messages leaves gaps between rows. reshape retains their strides.
    if x.layout != torch.strided or x.is_nested:
        raise ValueError("message gate kernels require strided tensors and strided output gradients")
    return x.resolve_neg().reshape(-1, x.shape[-1])


@triton.jit
def _load_row(ptr, sr, sc, row, col, width: tl.constexpr):
    return tl.load(ptr + row * sr + col.to(tl.int64) * sc, col < width, other=0).to(tl.float32)


@triton.jit(do_not_specialize=_STATE_STRIDES, do_not_specialize_on_alignment=("x", "message"))
def _pair_norm_fwd(x, message, output, inv_rms, xr, xc, mr, mc, eps, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    value = _load_row(x, xr, xc, row, col, H) if half == 0 else _load_row(message, mr, mc, row, col, H)
    inv = 1.0 / tl.sqrt(tl.sum(value * value, 0) / H + eps)
    dest = 2 * row + half
    tl.store(inv_rms + dest, inv)
    tl.store(output + dest * H + col, value * inv, col < H)


@triton.jit(
    do_not_specialize=(*_STATE_STRIDES, "yr", "yc", "grad_mask"),
    do_not_specialize_on_alignment=("x", "message", "dy", "dx", "dm"),
)
def _pair_norm_bwd(
    x, message, inv_rms, dy, dx, dm, xr, xc, mr, mc, yr, yc, grad_mask, H: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    half = tl.program_id(1)
    if grad_mask & (1 << half):
        col = tl.arange(0, BLOCK)
        value = _load_row(x, xr, xc, row, col, H) if half == 0 else _load_row(message, mr, mc, row, col, H)
        grad = _load_row(dy + half.to(tl.int64) * H * yc, yr, yc, row, col, H)
        inv = tl.load(inv_rms + 2 * row + half)
        normalized = value * inv
        dx_row = inv * (grad - normalized * (tl.sum(grad * normalized, 0) / H))
        if half == 0:
            tl.store(dx + row * H + col, dx_row, col < H)
        else:
            tl.store(dm + row * H + col, dx_row, col < H)


@triton.jit(
    do_not_specialize=(*_STATE_STRIDES, *_LOGIT_STRIDES),
    do_not_specialize_on_alignment=("x", "message", "forget", "gain"),
)
def _blend_fwd(x, message, forget, gain, output, xr, xc, mr, mc, fr, fc, gr, gc, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    memory = _load_row(x, xr, xc, row, col, H)
    signal = _load_row(message, mr, mc, row, col, H)
    f = tanh(_load_row(forget, fr, fc, row, col, H))
    g = tanh(_load_row(gain, gr, gc, row, col, H))
    tl.store(output + row * H + col, (1.0 - f) * memory + g * signal, col < H)


@triton.jit(
    do_not_specialize=(*_STATE_STRIDES, *_LOGIT_STRIDES, "yr", "yc", "grad_mask"),
    do_not_specialize_on_alignment=("x", "message", "forget", "gain", "dy", "dx", "dm", "df", "dg"),
)
def _blend_bwd(
    x,
    message,
    forget,
    gain,
    dy,
    dx,
    dm,
    df,
    dg,
    xr,
    xc,
    mr,
    mc,
    fr,
    fc,
    gr,
    gc,
    yr,
    yc,
    grad_mask,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * H + col
    grad = _load_row(dy, yr, yc, row, col, H)
    if grad_mask & 5:
        f = tanh(_load_row(forget, fr, fc, row, col, H))
        if grad_mask & 1:
            tl.store(dx + offset, (1.0 - f) * grad, col < H)
        if grad_mask & 4:
            memory = _load_row(x, xr, xc, row, col, H)
            tl.store(df + offset, -(grad * memory) * tl.fma(-f, f, 1.0), col < H)
    if grad_mask & 10:
        g = tanh(_load_row(gain, gr, gc, row, col, H))
        if grad_mask & 2:
            tl.store(dm + offset, g * grad, col < H)
        if grad_mask & 8:
            signal = _load_row(message, mr, mc, row, col, H)
            tl.store(dg + offset, (grad * signal) * tl.fma(-g, g, 1.0), col < H)


def _grad_buffers(inputs, needs_grad):
    # Unused pointers keep their input dtype and therefore share the warm-up's binary.
    mask = sum(1 << index for index, needed in enumerate(needs_grad) if needed)
    buffers = [
        torch.empty_like(x, memory_format=torch.contiguous_format) if needed else x
        for x, needed in zip(inputs, needs_grad, strict=True)
    ]
    return mask, buffers


class _PairRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, out_dtype):
        x, m = _rows(hidden), _rows(message)
        rows, width = x.shape
        output = x.new_empty((*hidden.shape[:-1], 2 * width), dtype=out_dtype)
        inv_rms = x.new_empty((rows, 2), dtype=torch.float32)
        if rows:
            with torch.cuda.device_of(x):
                _pair_norm_fwd[(rows, 2)](
                    x, m, output, inv_rms, *x.stride(), *m.stride(), eps, width, triton.next_power_of_2(width)
                )
        ctx.save_for_backward(x, m, inv_rms)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, m, inv_rms = ctx.saved_tensors
        rows, width = x.shape
        mask, (dx, dm) = _grad_buffers((x, m), ctx.needs_input_grad[:2])
        if rows:
            dy = _rows(grad)
            with torch.cuda.device_of(x):
                _pair_norm_bwd[(rows, 2)](
                    x, m, inv_rms, dy, dx, dm, *x.stride(), *m.stride(), *dy.stride(), mask, width,
                    triton.next_power_of_2(width),
                )  # fmt: skip
        shape = (*grad.shape[:-1], width)
        return dx.reshape(shape) if mask & 1 else None, dm.reshape(shape) if mask & 2 else None, None, None


class _TanhMessageBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, forget_logits, message_logits):
        inputs = tuple(_rows(x) for x in (hidden, message, forget_logits, message_logits))
        rows, width = inputs[0].shape
        output = hidden.new_empty(hidden.shape, dtype=torch.float32)
        if rows:
            with torch.cuda.device_of(hidden):
                _blend_fwd[(rows, triton.cdiv(width, 256))](
                    *inputs, output, *(s for x in inputs for s in x.stride()), width, 256, enable_fp_fusion=False
                )
        ctx.save_for_backward(*inputs)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        inputs = ctx.saved_tensors
        rows, width = inputs[0].shape
        mask, grads = _grad_buffers(inputs, ctx.needs_input_grad)
        if rows:
            dy = _rows(grad)
            with torch.cuda.device_of(grad):
                _blend_bwd[(rows, triton.cdiv(width, 256))](
                    *inputs, dy, *grads, *(s for x in inputs for s in x.stride()), *dy.stride(), mask, width, 256,
                )  # fmt: skip
        return tuple(
            g.reshape(grad.shape) if needed else None for g, needed in zip(grads, ctx.needs_input_grad, strict=True)
        )


def fused_pair_rms_norm_concat(
    hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """Normalize each state in fp32 and write the two results side by side in the projection dtype."""
    if not supports_message_gate(hidden, message) or out_dtype not in _GATE_DTYPES:
        raise ValueError(
            "fused_pair_rms_norm_concat requires two bf16 or fp32 CUDA states of equal shape and a bf16 or fp32 output"
        )
    return _PairRMSNorm.apply(hidden, message, eps, out_dtype)


def fused_tanh_message_blend(
    hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
) -> torch.Tensor:
    """Apply the two tanh gates to the state and message and return their sum in fp32."""
    if not all(supports_message_gate(hidden, other) for other in (message, forget_logits, message_logits)):
        raise ValueError("fused_tanh_message_blend requires four matching CUDA tensors of width 1..65536")
    return _TanhMessageBlend.apply(hidden, message, forget_logits, message_logits)


@torch.enable_grad()
def warm_message_gate_kernels(
    device: torch.device,
    hidden_size: int,
    state_dtype: torch.dtype,
    message_dtype: torch.dtype,
    projection_dtype: torch.dtype,
    forget_dtype: torch.dtype,
    gain_dtype: torch.dtype,
) -> None:
    """Compile the pair norm and blend in both directions for one set of activation and projection dtypes."""
    if (
        device.type != "cuda"
        or not 0 < hidden_size <= _MAX_WIDTH
        or any(dtype not in _GATE_DTYPES for dtype in (state_dtype, message_dtype, projection_dtype))
    ):
        return
    hidden, message = (
        torch.zeros(2, hidden_size, device=device, dtype=dtype, requires_grad=True)
        for dtype in (state_dtype, message_dtype)
    )
    pair = fused_pair_rms_norm_concat(hidden, message, 1e-6, projection_dtype)
    torch.autograd.grad(pair, (hidden, message), torch.ones_like(pair))
    if forget_dtype in _GATE_DTYPES and gain_dtype in _GATE_DTYPES:
        forget, gain = (
            torch.zeros(2, hidden_size, device=device, dtype=dtype, requires_grad=True)
            for dtype in (forget_dtype, gain_dtype)
        )
        mix = fused_tanh_message_blend(hidden, message, forget, gain)
        torch.autograd.grad(mix, (hidden, message, forget, gain), torch.ones_like(mix))
