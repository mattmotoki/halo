"""Apply an attention sink from the log normalizer and write the result in token-major order."""

import torch
from torch.autograd.function import once_differentiable

from halo.env import uses_inkling2_fused_residual

if torch.version.cuda is not None:
    import triton
    import triton.language as tl

_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_ROWS = 16
_INPUT_META = ("length", "xb", "xh", "xs", "xd", "lb", "lh", "ls", "sb", "sh", "ss")

if torch.version.cuda is not None:

    @triton.jit
    def _offset(token, batch_stride, head_stride, token_stride):
        batch = tl.program_id(2).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        return batch * batch_stride + head * head_stride + token * token_stride

    @triton.jit
    def _share(lse, sinks, token, length, lb, lh, ls, sb, sh, ss, ACC: tl.constexpr):
        normal = tl.load(lse + _offset(token, lb, lh, ls), token < length, other=-float("inf")).to(ACC)
        # A fully masked query attends only to the zero-valued sink.
        sink = tl.load(sinks + _offset(token, sb, sh, ss), token < length, other=0).to(ACC)
        return tl.sigmoid(normal - tl.where(normal == -float("inf"), 0.0, sink))

    @triton.jit(do_not_specialize=_INPUT_META, do_not_specialize_on_alignment=("x", "lse", "sinks"))
    def _sink_fwd(
        x,
        lse,
        sinks,
        y,
        length,
        xb,
        xh,
        xs,
        xd,
        lb,
        lh,
        ls,
        sb,
        sh,
        ss,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        ROWS: tl.constexpr,
        ACC: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        col = tl.arange(0, BLOCK)
        share = _share(lse, sinks, token, length, lb, lh, ls, sb, sh, ss, ACC)
        src = _offset(token, xb, xh, xs)[:, None] + col[None, :] * xd
        real = (token < length)[:, None] & (col < D)[None, :]
        value = tl.load(x + src, real, other=0).to(ACC)
        heads = tl.num_programs(1)
        dest = _offset(token, length.to(tl.int64) * heads, 1, heads)
        tl.store(
            y + dest[:, None] * D + col[None, :],
            tl.where((share != 0)[:, None], value, 0.0) * share[:, None],
            real,
        )

    @triton.jit(
        do_not_specialize=(*_INPUT_META, "padded", "yb", "ys", "yh", "yd", "grad_mask"),
        do_not_specialize_on_alignment=("x", "lse", "sinks", "dy", "dx", "dl", "ds"),
    )
    def _sink_bwd(
        x,
        lse,
        sinks,
        dy,
        dx,
        dl,
        ds,
        length,
        padded,
        xb,
        xh,
        xs,
        xd,
        lb,
        lh,
        ls,
        sb,
        sh,
        ss,
        yb,
        ys,
        yh,
        yd,
        grad_mask,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        ROWS: tl.constexpr,
        ACC: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        col = tl.arange(0, BLOCK)
        share = _share(lse, sinks, token, length, lb, lh, ls, sb, sh, ss, ACC)
        src = _offset(token, yb, yh, ys)[:, None] + col[None, :] * yd
        real = (token < length)[:, None] & (col < D)[None, :]
        grad = tl.load(dy + src, real, other=0).to(ACC)
        head = tl.program_id(2).to(tl.int64) * tl.num_programs(1) + tl.program_id(1)
        row = head * padded + token
        if grad_mask & 1:
            tl.store(
                dx + row[:, None] * D + col[None, :],
                tl.where((share != 0)[:, None], grad, 0.0) * share[:, None],
                (token < padded)[:, None] & (col < D)[None, :],
            )
        if grad_mask & 6:
            active = ((share != 0) & (share != 1))[:, None]
            src = _offset(token, xb, xh, xs)[:, None] + col[None, :] * xd
            value = tl.load(x + src, real, other=0).to(ACC)
            dot = tl.sum(tl.where(active, grad, 0.0) * tl.where(active, value, 0.0), axis=1)
            delta = dot * (share * (1 - share))
            if grad_mask & 2:
                tl.store(dl + row, delta, token < padded)
            if grad_mask & 4:
                tl.store(ds + head * length + token, -delta, token < length)


class _SinkScaleTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, lse, sinks):
        batch, heads, _, width = out.shape
        length = sinks.shape[2]
        output = out.new_empty((batch, length, heads, width))
        ctx.acc = tl.float64 if torch.float64 in (out.dtype, lse.dtype, sinks.dtype) else tl.float32
        with torch.cuda.device_of(out):
            _sink_fwd[(triton.cdiv(length, _ROWS), heads, batch)](
                out, lse, sinks, output, length, *out.stride(), *lse.stride(), *sinks.stride()[:3],
                width, triton.next_power_of_2(width), _ROWS, ctx.acc,
            )  # fmt: skip
        ctx.save_for_backward(out, lse, sinks)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        out, lse, sinks = ctx.saved_tensors
        batch, heads, padded, width = out.shape
        grad = grad.resolve_neg()
        # A disabled output keeps its pointer dtype so each set of trainable inputs uses the same binary.
        mask = sum(1 << bit for bit, needed in enumerate(ctx.needs_input_grad) if needed)
        buffers = tuple(
            torch.empty_like(t, memory_format=torch.contiguous_format) if needed else t
            for t, needed in zip((out, lse, sinks), ctx.needs_input_grad, strict=True)
        )
        with torch.cuda.device_of(out):
            _sink_bwd[(triton.cdiv(padded, _ROWS), heads, batch)](
                out, lse, sinks, grad, *buffers, sinks.shape[2], padded, *out.stride(), *lse.stride(),
                *sinks.stride()[:3], *grad.stride(), mask, width, triton.next_power_of_2(width), _ROWS, ctx.acc,
            )  # fmt: skip
        return tuple(t if needed else None for t, needed in zip(buffers, ctx.needs_input_grad, strict=True))


def fused_sink_scale_transpose(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Scale [B,H,P,D] attention by sigmoid(lse - sink) and return contiguous [B,S,H,D]. S can omit padded tokens."""
    batch, heads, padded, width = out.shape
    length = sinks.size(2)
    if lse.shape != (batch, heads, padded) or sinks.shape != (batch, heads, length, 1) or length > padded:
        raise ValueError("expected [B,H,P,D] output, [B,H,P] log normalizer and [B,H,S,1] sinks with S <= P")
    if out.device != lse.device or out.device != sinks.device:
        raise ValueError("attention output, log normalizer and sinks must share a device")
    if (
        torch.version.cuda is not None
        and out.is_cuda
        and uses_inkling2_fused_residual()
        and 0 < width <= 256
        and batch
        and heads
        and length
        and all(type(t) is torch.Tensor and t.dtype in _DTYPES for t in (out, lse, sinks))
    ):
        return _SinkScaleTranspose.apply(out.resolve_neg(), lse.resolve_neg(), sinks.resolve_neg())
    dtype = torch.float64 if torch.float64 in (out.dtype, lse.dtype, sinks.dtype) else torch.float32
    normal = lse[:, :, :length].to(dtype)
    masked = normal.isneginf()
    logits = normal - sinks.squeeze(-1).to(dtype)
    share = logits.masked_fill(masked, 0).sigmoid().unsqueeze(-1)
    values = out[:, :, :length].to(dtype).masked_fill(masked.unsqueeze(-1), 0)
    scaled = (values * share).masked_fill(masked.unsqueeze(-1), 0)
    return scaled.to(out.dtype).transpose(1, 2).contiguous()
