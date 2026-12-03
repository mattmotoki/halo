"""Streaming attention over finished residual blocks and a partial block, with unweighted RMS normalization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One binary serves every decoder layer and loop pass, including the first call with no finished blocks.
_BLOCK_LANES = 16
_QUERY_LANES = 8
_SOFTMAX_ROWS = 8
_HIDDEN_TILE = 512
_MIX_QUERIES = 4
_MAX_HIDDEN = 8192
_DTYPES = (torch.bfloat16, torch.float32)
_QUERY_GRAD_ROWS = 32
_STATE_STRIDES = ("br", "bk", "bc", "pr", "pc")
_QUERY_STRIDES = ("qr", "qc")
_GRAD_STRIDES = ("gr", "gq", "gc")


@triton.jit
def _load_state(blocks, partial, row, k, col, valid, n_prev, br, bk, bc, pr, pc):
    # An input view can span more than 2**31 elements even at one token.
    if k < n_prev:
        x = tl.load(blocks + row * br + k * bk.to(tl.int64) + col * bc, valid, other=0.0).to(tl.float32)
    else:
        x = tl.load(partial + row * pr + col * pc, valid, other=0.0).to(tl.float32)
    return x


@triton.jit(
    do_not_specialize=("n_prev", "n_queries", *_STATE_STRIDES, *_QUERY_STRIDES),
    do_not_specialize_on_alignment=("blocks", "partial", "queries"),
)
def _scores_kernel(
    blocks,
    partial,
    queries,
    inv_rms,
    scores,
    n_prev,
    n_queries,
    eps,
    scale,
    br: tl.int64,
    bk: tl.int64,
    bc: tl.int64,
    pr: tl.int64,
    pc: tl.int64,
    qr: tl.int64,
    qc: tl.int64,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    col = tl.arange(0, WIDTH).to(tl.int64)
    state = _load_state(blocks, partial, row, k, col, col < H, n_prev, br, bk, bc, pr, pc)
    inv = tl.rsqrt(tl.sum(state * state, 0) * (1.0 / H) + eps)
    state *= inv
    slot = row * (n_prev + 1) + k
    tl.store(inv_rms + slot, inv)
    for q in range(n_queries):
        query = tl.load(queries + q * qr.to(tl.int64) + col * qc, col < H, other=0.0).to(tl.float32)
        tl.store(scores + slot * n_queries + q, tl.sum(state * query, 0) * scale)


@triton.jit(do_not_specialize=("rows", "n_prev", "n_queries"))
def _softmax_kernel(
    scores,
    weights,
    ds,
    projection,
    rows,
    n_prev,
    n_queries,
    scale,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    Q: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, K)
    q = tl.arange(0, Q)
    slot = row[:, None] * (n_prev + 1) + k[None, :]
    offsets = slot[:, :, None] * n_queries + q[None, None, :]
    valid = (row[:, None] < rows) & (k[None, :] <= n_prev)
    active = valid[:, :, None] & (q[None, None, :] < n_queries)
    score = tl.load(scores + offsets, active, other=0.0)
    peak = tl.max(tl.where(k[None, :, None] <= n_prev, score, -float("inf")), 1)
    numerator = tl.where(k[None, :, None] <= n_prev, tl.exp(score - peak[:, None, :]), 0.0)
    w = numerator / tl.sum(numerator, 1)[:, None, :]
    if ds is not None:
        grad = tl.load(weights + offsets, active, other=0.0)
        dlogit = w * (grad - tl.sum(w * grad, 1)[:, None, :])
        tl.store(ds + offsets, dlogit * scale, active)
        # dot(u, du) = sum_q(w * dot(u, dy) + dlogit * score) for the normalized state u.
        tl.store(projection + slot, tl.sum(w * grad + tl.where(dlogit == 0.0, 0.0, dlogit * score), 2), valid)
    tl.store(weights + offsets, w, active)


@triton.jit(
    do_not_specialize=("n_prev", "n_queries", *_STATE_STRIDES),
    do_not_specialize_on_alignment=("blocks", "partial"),
)
def _mix_kernel(
    blocks,
    partial,
    inv_rms,
    weights,
    output,
    n_prev,
    n_queries,
    br: tl.int64,
    bk: tl.int64,
    bc: tl.int64,
    pr: tl.int64,
    pc: tl.int64,
    H: tl.constexpr,
    TILE: tl.constexpr,
    Q: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    row = tile // tl.cdiv(H, TILE)
    col = (tile % tl.cdiv(H, TILE) * TILE + tl.arange(0, TILE)).to(tl.int64)
    q = tl.program_id(1) * Q + tl.arange(0, Q)
    slot = row * (n_prev + 1)
    y = tl.full((Q, TILE), 0.0, tl.float32)
    for k in range(n_prev + 1):
        x = _load_state(blocks, partial, row, k, col, col < H, n_prev, br, bk, bc, pr, pc)
        u = x * tl.load(inv_rms + slot + k)
        w = tl.load(weights + (slot + k) * n_queries + q, q < n_queries, other=0.0)
        y += w[:, None] * u[None, :]
    tl.store(
        output + (row * n_queries + q[:, None]) * H + col[None, :], y, (q[:, None] < n_queries) & (col[None, :] < H)
    )


@triton.jit(
    do_not_specialize=("n_prev", "n_queries", *_STATE_STRIDES, *_GRAD_STRIDES),
    do_not_specialize_on_alignment=("blocks", "partial", "dy"),
)
def _weight_grad_kernel(
    blocks,
    partial,
    inv_rms,
    dy,
    dw,
    n_prev,
    n_queries,
    br: tl.int64,
    bk: tl.int64,
    bc: tl.int64,
    pr: tl.int64,
    pc: tl.int64,
    gr: tl.int64,
    gq: tl.int64,
    gc: tl.int64,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    col = tl.arange(0, WIDTH).to(tl.int64)
    slot = row * (n_prev + 1) + k
    x = _load_state(blocks, partial, row, k, col, col < H, n_prev, br, bk, bc, pr, pc)
    u = x * tl.load(inv_rms + slot)
    for q in range(n_queries):
        grad = tl.load(dy + row * gr + q * gq.to(tl.int64) + col * gc, col < H, other=0.0)
        tl.store(dw + slot * n_queries + q, tl.sum(grad * u, 0))


@triton.jit(
    do_not_specialize=("n_prev", "n_queries", *_STATE_STRIDES, *_QUERY_STRIDES, *_GRAD_STRIDES),
    do_not_specialize_on_alignment=("blocks", "partial", "queries", "dy", "db", "dp"),
)
def _state_grad_kernel(
    blocks,
    partial,
    queries,
    inv_rms,
    weights,
    dy,
    ds,
    projection,
    db,
    dp,
    write_db: tl.int1,
    write_dp: tl.int1,
    n_prev,
    n_queries,
    br: tl.int64,
    bk: tl.int64,
    bc: tl.int64,
    pr: tl.int64,
    pc: tl.int64,
    qr: tl.int64,
    qc: tl.int64,
    gr: tl.int64,
    gq: tl.int64,
    gc: tl.int64,
    H: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    row_and_block = tile // tl.cdiv(H, TILE)
    row = (row_and_block // (n_prev + 1)).to(tl.int64)
    k = row_and_block % (n_prev + 1)
    col = (tile % tl.cdiv(H, TILE) * TILE + tl.arange(0, TILE)).to(tl.int64)
    if ((k < n_prev) & write_db) | ((k == n_prev) & write_dp):
        slot = row * (n_prev + 1) + k
        du = tl.full((TILE,), 0, tl.float32)
        for q in range(n_queries):
            grad = tl.load(dy + row * gr + q * gq.to(tl.int64) + col * gc, col < H, other=0.0)
            query = tl.load(queries + q * qr.to(tl.int64) + col * qc, col < H, other=0.0).to(tl.float32)
            w = tl.load(weights + slot * n_queries + q)
            ds_scaled = tl.load(ds + slot * n_queries + q)
            du += w * grad + ds_scaled * query
        x = _load_state(blocks, partial, row, k, col, col < H, n_prev, br, bk, bc, pr, pc)
        inv = tl.load(inv_rms + slot)
        dx = inv * (du - (x * inv) * (tl.load(projection + slot) * (1.0 / H)))
        if k < n_prev:
            tl.store(db + (row * n_prev + k) * H + col, dx, col < H)
        else:
            tl.store(dp + row * H + col, dx, col < H)


@triton.jit(
    do_not_specialize=("rows", "n_prev", "n_queries", *_STATE_STRIDES),
    do_not_specialize_on_alignment=("blocks", "partial"),
)
def _query_grad_kernel(
    blocks,
    partial,
    inv_rms,
    ds,
    pieces,
    rows,
    n_prev,
    n_queries,
    br: tl.int64,
    bk: tl.int64,
    bc: tl.int64,
    pr: tl.int64,
    pc: tl.int64,
    H: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64)
    row = group * ROWS + tl.arange(0, ROWS)
    col = (tl.program_id(1) * COLS + tl.arange(0, COLS)).to(tl.int64)
    q = tl.program_id(2)
    valid = (row[:, None] < rows) & (col[None, :] < H)
    total = tl.full((ROWS, COLS), 0, tl.float32)
    for k in range(n_prev + 1):
        x = _load_state(blocks, partial, row[:, None], k, col[None, :], valid, n_prev, br, bk, bc, pr, pc)
        slot = row * (n_prev + 1) + k
        inv = tl.load(inv_rms + slot, row < rows, other=0.0)
        grad = tl.load(ds + slot * n_queries + q, row < rows, other=0.0)
        total += (x * inv[:, None]) * grad[:, None]
    tl.store(pieces + (group * n_queries + q) * H + col, tl.sum(total, 0), col < H)


def _row_stride(tensor: torch.Tensor, inner: int) -> int | None:
    """Stride of a flattened token index, including sliced block stacks and expanded gradients."""
    stride = 0
    rows = 1
    for size, step in zip(reversed(tensor.shape[:-inner]), reversed(tensor.stride()[:-inner]), strict=True):
        if size > 1:
            if rows > 1 and step != stride * rows:
                return None
            if rows == 1:
                stride = step
            rows *= size
    return stride


def _supports_attention_residual(blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> bool:
    """Whether the streaming fp32 kernel can read the inputs in place and preserve the matmul precision."""
    return (
        partial.is_cuda
        and not torch.is_autocast_enabled("cuda")
        and torch.get_float32_matmul_precision() == "highest"
        and all(
            type(t) in (torch.Tensor, torch.nn.Parameter)
            and t.device == partial.device
            and t.layout == torch.strided
            and not t.is_nested
            and not t.is_neg()
            and t.dtype in _DTYPES
            for t in (blocks, partial, queries)
        )
        and partial.ndim >= 1
        and partial.numel() > 0
        and blocks.ndim == partial.ndim + 1
        and blocks.shape[:-2] == partial.shape[:-1]
        and blocks.shape[-1] == partial.shape[-1]
        and queries.ndim == 2
        and queries.shape[1] == partial.shape[-1]
        and 0 < queries.shape[0] <= _QUERY_LANES
        and blocks.shape[-2] < _BLOCK_LANES
        and partial.shape[-1] <= _MAX_HIDDEN
        and _row_stride(blocks, 2) is not None
        and _row_stride(partial, 1) is not None
    )


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blocks, partial, queries, eps, scale):
        n_prev, hidden = blocks.shape[-2:]
        rows = partial.numel() // hidden
        n_queries = queries.shape[0]
        inv = partial.new_empty((rows, n_prev + 1), dtype=torch.float32)
        scores = inv.new_empty((*inv.shape, n_queries))
        weights = torch.empty_like(scores)
        output = inv.new_empty((*partial.shape[:-1], n_queries, hidden))
        strides = (_row_stride(blocks, 2), *blocks.stride()[-2:], _row_stride(partial, 1), partial.stride(-1))
        _scores_kernel[(rows, n_prev + 1)](
            blocks,
            partial,
            queries,
            inv,
            scores,
            n_prev,
            n_queries,
            eps,
            scale,
            *strides,
            *queries.stride(),
            hidden,
            triton.next_power_of_2(hidden),
        )
        _softmax_kernel[(triton.cdiv(rows, _SOFTMAX_ROWS),)](
            scores,
            weights,
            None,
            None,
            rows,
            n_prev,
            n_queries,
            scale,
            _SOFTMAX_ROWS,
            _BLOCK_LANES,
            _QUERY_LANES,
        )
        query_tile = 1 if n_queries == 1 else _MIX_QUERIES
        _mix_kernel[(rows * triton.cdiv(hidden, _HIDDEN_TILE), triton.cdiv(n_queries, query_tile))](
            blocks,
            partial,
            inv,
            weights,
            output,
            n_prev,
            n_queries,
            *strides,
            hidden,
            _HIDDEN_TILE,
            query_tile,
        )
        ctx.save_for_backward(blocks, partial, queries, inv, scores)
        ctx.strides, ctx.scale = strides, scale
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        blocks, partial, queries, inv, scores = ctx.saved_tensors
        with torch.cuda.device_of(partial):
            n_prev, hidden = blocks.shape[-2:]
            rows = inv.shape[0]
            n_queries = queries.shape[0]
            dy = dy.resolve_neg()
            if _row_stride(dy, 2) is None:
                dy = dy.contiguous()
            grad_strides = (_row_stride(dy, 2), *dy.stride()[-2:])
            grid = (rows, n_prev + 1)
            width = triton.next_power_of_2(hidden)
            dw = torch.empty_like(scores)
            _weight_grad_kernel[grid](
                blocks,
                partial,
                inv,
                dy,
                dw,
                n_prev,
                n_queries,
                *ctx.strides,
                *grad_strides,
                hidden,
                width,
            )
            need_b, need_p, need_q = ctx.needs_input_grad[:3]
            db = blocks.new_empty(blocks.shape) if need_b else None
            dp = partial.new_empty(partial.shape) if need_p else None
            ds = torch.empty_like(scores)
            projection = torch.empty_like(inv)
            # Each tile owns its dw entries and replaces them with the corresponding weights.
            _softmax_kernel[(triton.cdiv(rows, _SOFTMAX_ROWS),)](
                scores,
                dw,
                ds,
                projection,
                rows,
                n_prev,
                n_queries,
                ctx.scale,
                _SOFTMAX_ROWS,
                _BLOCK_LANES,
                _QUERY_LANES,
            )
            if need_b or need_p:
                _state_grad_kernel[(rows * (n_prev + 1) * triton.cdiv(hidden, _HIDDEN_TILE),)](
                    blocks,
                    partial,
                    queries,
                    inv,
                    dw,
                    dy,
                    ds,
                    projection,
                    db if need_b else blocks,
                    dp if need_p else partial,
                    need_b,
                    need_p,
                    n_prev,
                    n_queries,
                    *ctx.strides,
                    *queries.stride(),
                    *grad_strides,
                    hidden,
                    _HIDDEN_TILE,
                )
            dq = None
            if need_q:
                splits = triton.cdiv(rows, _QUERY_GRAD_ROWS)
                pieces = inv.new_empty((splits, n_queries, hidden))
                _query_grad_kernel[(splits, triton.cdiv(hidden, 64), n_queries)](
                    blocks,
                    partial,
                    inv,
                    ds,
                    pieces,
                    rows,
                    n_prev,
                    n_queries,
                    *ctx.strides,
                    hidden,
                    _QUERY_GRAD_ROWS,
                    64,
                )
                dq = pieces.sum(dim=0).to(queries.dtype)
            return db, dp, dq, None, None


def fused_attention_residual(
    block_states: torch.Tensor,
    partial: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
    scale: float | None = None,
    *,
    allow_fallback: bool = False,
) -> torch.Tensor | None:
    """Return the fp32 mix [..., queries, hidden]. Unsupported inputs raise or return None with allow_fallback."""
    if not _supports_attention_residual(block_states, partial, queries):
        if allow_fallback:
            return None
        raise ValueError(
            "The fused attention residual requires dense CUDA fp32/bf16 states with flattenable token axes, "
            f"matching hidden widths up to {_MAX_HIDDEN}, 1 to 8 queries and fewer than {_BLOCK_LANES} finished blocks. "
            "Use the eager residual under autocast or reduced fp32 matmul precision."
        )
    scale = partial.shape[-1] ** -0.5 if scale is None else scale
    with torch.cuda.device_of(partial):
        return _AttentionResidual.apply(block_states, partial, queries, eps, scale)


def warm_attention_residual(device, hidden, block_dtype, partial_dtype, query_dtype):
    """Compile forward and backward for this width and dtype combination on one token."""
    if (
        torch.device(device).type != "cuda"
        or not 0 < hidden <= _MAX_HIDDEN
        or any(dtype not in _DTYPES for dtype in (block_dtype, partial_dtype, query_dtype))
        or torch.get_float32_matmul_precision() != "highest"
    ):
        return
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        blocks = torch.zeros(1, 1, hidden, device=device, dtype=block_dtype, requires_grad=True)
        partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
        queries = torch.zeros(1, hidden, device=device, dtype=query_dtype, requires_grad=True)
        with torch.no_grad():
            fused_attention_residual(blocks, partial, queries.expand(_MIX_QUERIES, -1), 1e-6)
        output = fused_attention_residual(blocks, partial, queries, 1e-6)
        torch.autograd.grad(output, (blocks, partial, queries), torch.ones_like(output))
