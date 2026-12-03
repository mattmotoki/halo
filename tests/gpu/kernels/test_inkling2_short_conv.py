"""Static and dynamic short convolution VJPs, decoder dispatch, warm-up, and step memory."""

import itertools
import math
from unittest.mock import patch

import torch
import triton
from transformers.models.inkling2.modeling_inkling2 import Inkling2DynamicShortConvolution, Inkling2ShortConvolution
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
    Inkling2LoopShortConvolution,
)

from halo.env import env_pinned
from halo.kernels import short_conv
from halo.kernels.short_conv import fused_short_conv
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check


def _reference(x, weight, bias, dynamic, mask, positions):
    """A tap-by-tap fp64 reference, with zeros prepended to each row."""
    x = x.double()
    context = x if mask is None else x * mask.unsqueeze(-1)
    taps = weight.shape[1] if dynamic is None else weight.shape[0]
    total = torch.zeros_like(x) if bias is None else bias.double().expand_as(x)
    for lag in range(taps):
        source = torch.nn.functional.pad(context, (0, 0, lag, 0))[:, : x.size(1)]
        if positions is not None:
            source = source * (positions >= lag).unsqueeze(-1)
        if dynamic is None:
            tap = weight[:, taps - 1 - lag].double()
        else:
            tap = dynamic[..., lag].double().repeat_interleave(x.size(-1) // dynamic.shape[2], dim=2)
            tap = tap + weight[lag].double()
        total = total + tap * source
    return (total + x) / math.sqrt(taps * (2 if dynamic is not None else 1) + 1)


def _check_vjp(out, ref, inputs):
    def close(got, want):
        rtol = 0.008 if got.dtype == torch.bfloat16 else 5e-5
        torch.testing.assert_close(got, want.to(got.dtype), atol=2e-5, rtol=rtol)

    close(out, ref)
    # A strided cotangent checks backward's indexing at every token and channel.
    probe = torch.randn(*out.shape, 2, device=out.device, dtype=out.dtype)[..., 1]
    trainable = tuple(t for t in inputs if t is not None and t.requires_grad)
    for got, want in zip(
        torch.autograd.grad(out, trainable, probe), torch.autograd.grad(ref, trainable, probe), strict=True
    ):
        close(got, want)


def _tap_sweep(dynamic):
    heads, hidden = 3, 39
    for taps in (1, 3, 4, 8):
        batch, length = 2, 65
        index_dtype = torch.int32 if taps in (1, 4) else torch.int64
        positions = torch.arange(length, device="cuda", dtype=index_dtype)[None].repeat(batch, 1)
        positions[0] %= 11
        positions[1] %= 7
        mask = (torch.arange(length, device="cuda") % 4 != 2)[None].expand(batch, -1)
        mask = mask.to({1: torch.bool, 3: torch.int32, 4: torch.int64, 8: torch.float32}[taps])
        if mask.dtype == torch.bool:
            mask = (mask.to(torch.uint8) * 255).view(torch.bool)
        if mask.is_floating_point():
            mask.mul_(0.75)
        x = torch.randn(batch, length, hidden, dtype=torch.bfloat16, device="cuda", requires_grad=taps != 4)
        shape = (taps, hidden) if dynamic else (hidden, taps)
        weight_dtype = torch.bfloat16 if taps in (4, 8) else torch.float32
        w = torch.randn(shape, device="cuda", dtype=weight_dtype, requires_grad=taps != 4)
        d = torch.randn(batch, length, heads, taps, device="cuda", requires_grad=taps != 3) if dynamic else None
        bias = (
            torch.randn(hidden, device="cuda", dtype=weight_dtype, requires_grad=taps != 3)
            if not dynamic and taps != 1
            else None
        )
        actual = short_conv.fused_short_conv(x, w, bias, mask, positions, dynamic_weights=d)
        _check_vjp(actual, _reference(x, w, bias, d, mask, positions), (x, w, bias, d))


def _finite_differences(dynamic):
    hidden, taps, heads = 4, 3, 2
    shapes = [
        (1, 4, hidden),
        (taps, hidden) if dynamic else (hidden, taps),
        (1, 4, heads, taps) if dynamic else (hidden,),
    ]
    params = [torch.randn(shape, device="cuda", requires_grad=True) for shape in shapes]
    positions = torch.tensor([[0, 1, 2, 0]], device="cuda")
    mask = torch.tensor([[True, False, True, True]], device="cuda")
    x, weight, other = params
    bias, d = (None, other) if dynamic else (other, None)
    y = short_conv.fused_short_conv(x, weight, bias, mask, positions, dynamic_weights=d)
    probe = torch.randn_like(y)
    grads = torch.autograd.grad(y, params, probe)
    x, w, other = (v.detach().cpu().double() for v in params)
    mask, positions, probe = mask.cpu(), positions.cpu(), probe.cpu().double()
    bias, d = (None, other) if dynamic else (other, None)

    def objective():
        return (_reference(x, w, bias, d, mask, positions) * probe).sum()

    for value, grad in zip((x, w, other), grads, strict=True):
        estimates = torch.empty_like(value)
        for point, estimate in zip(value.view(-1), estimates.view(-1), strict=True):
            original = point.clone()
            point.copy_(original + 1e-5)
            above = objective()
            point.copy_(original - 1e-5)
            estimate.copy_((above - objective()) / 2e-5)
            point.copy_(original)
        torch.testing.assert_close(grad.double().cpu(), estimates, atol=2e-6, rtol=2e-5)


def _require_fused(*args, **kwargs):
    kwargs["allow_fallback"] = False
    return fused_short_conv(*args, **kwargs)


def _model_parity(cls, dynamic):
    taps, hidden = 4, 128
    module = (cls(hidden, 16, 4, taps, 0, 0) if dynamic else cls(hidden, taps, 0, 0)).cuda()
    if dynamic:
        torch.nn.init.normal_(module.static_weight)
        # Each token's added offset reaches the reference through the projection's forward hook.
        module.weight_proj.register_forward_hook(lambda _m, _args, output: output * 1.125 + 0.25)
    for masked, packed in itertools.product((False, True), repeat=2):
        lengths = (17, 1, 2, 17) if packed else (37,)
        if not dynamic:
            module.conv1d.weight.requires_grad_(masked)
            module.conv1d.bias = torch.nn.Parameter(torch.randn(hidden, device="cuda")) if packed else None
        x = torch.randn(1, sum(lengths), hidden, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        source = torch.randn(1, sum(lengths), 16, device="cuda", requires_grad=dynamic)
        pos = torch.cat([torch.arange(length, device="cuda") for length in lengths])[None]
        mask = (torch.arange(sum(lengths), device="cuda")[None] % 5 != 2) if masked else None
        module.document_positions = pos if packed else None
        with patch.object(short_conv, "fused_short_conv", side_effect=_require_fused) as fused:
            out = module(x, source, conv_mask=mask)
            fused.assert_called_once()
            with env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "0"):
                module.document_positions = None
                ref = torch.cat(
                    [
                        module(chunk, signal, conv_mask=keep)
                        for chunk, signal, keep in zip(
                            x.split(lengths, 1),
                            source.split(lengths, 1),
                            mask.split(lengths, 1) if masked else [None] * len(lengths),
                            strict=True,
                        )
                    ],
                    dim=1,
                )
            fused.assert_called_once()
        _check_vjp(out, ref, (x, source, *module.parameters()))


def _seq_idx():
    lengths = (3, 6)
    x = torch.randn(1, sum(lengths), 128, device="cuda")
    for module in (Inkling2ShortConvolution(128, 3, 0, 0), Inkling2DynamicShortConvolution(128, 128, 4, 3, 0, 0)):
        module.cuda()
        kwargs = {"seq_idx": torch.tensor([[0] * 3 + [1] * 6], dtype=torch.int32, device="cuda")}
        with env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "0"):
            ref = module(x, x, **kwargs)
        torch.testing.assert_close(module(x, x, **kwargs), ref, rtol=0, atol=0)


def _frozen_bf16_static():
    # The native kernel accumulates in fp32 even when FSDP casts the frozen taps to bf16.
    module = Inkling2LoopShortConvolution(128, 3, 0, 0).cuda().bfloat16().requires_grad_(False)
    x = torch.randn(1, 65, 128, device="cuda", requires_grad=True)
    with env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "0"):
        ref = module(x)
    _check_vjp(module(x), ref, (x,))


def _warmup():
    hidden = 192
    static = Inkling2ShortConvolution(hidden, 3, 0, 0)
    dynamic = Inkling2LoopDynamicShortConvolution(hidden, 32, 3, 4, 0, 0)
    modules = torch.nn.ModuleList([static, dynamic])
    with torch.inference_mode():
        warm_registered_kernels(modules)
    modules.cuda()
    compiled = []

    def compile_hook(*, fn, **_):
        if fn.module == short_conv.__name__:
            compiled.append(fn.name)
        return False

    with (
        patch.object(triton.knobs.runtime, "jit_cache_hook", compile_hook),
        patch.object(short_conv, "fused_short_conv", side_effect=_require_fused) as fused,
    ):
        for length, dtype in ((1, torch.float32), (65, torch.bfloat16)):
            x = torch.randn(1, length, hidden, device="cuda", dtype=dtype, requires_grad=True)
            signal = torch.randn(1, length, 32, device="cuda", requires_grad=True)
            pos = torch.arange(length, device="cuda")[None] % 9
            mask = pos.ne(3)
            grad = torch.randn_like(x)
            if length == 1:
                # An unused stride can exceed int32 even in a one-token allocation.
                pos = pos.as_strided(pos.shape, (0, 2**33))
                mask = mask.as_strided(mask.shape, (0, 2**33))
                grad = grad.as_strided(grad.shape, (0, 2**33, 1))
            for module in modules:
                module.document_positions = pos
                out = module(x, signal, conv_mask=mask)
                torch.autograd.grad(out, (x, *module.parameters()), grad)
    assert fused.call_count == 4
    assert not compiled, f"decoder calls compiled {compiled} after model warm-up"


def _benchmark(metrics, dynamic):
    length, hidden = 4096, 1024 if dynamic else 2304
    module = (
        (
            Inkling2LoopDynamicShortConvolution(hidden, 2304, 8, 4, 0, 0)
            if dynamic
            else Inkling2LoopShortConvolution(hidden, 4, 0, 0)
        )
        .cuda()
        .requires_grad_(False)
    )
    x = torch.randn(1, length, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    if dynamic:
        module.weight_proj.bfloat16()
        torch.nn.init.normal_(module.static_weight)
    source = torch.randn(1, length, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=dynamic)
    module.document_positions = torch.arange(length, device="cuda")[None] % 1536
    probe = torch.randn_like(x)

    def step():
        torch.autograd.grad(module(x, source), (x, source) if dynamic else (x,), probe)

    label = "dynamic" if dynamic else "static"
    peaks = []
    for name, switch in (("eager", "0"), ("fused", "1")):
        with env_pinned("HALO_INKLING2_FUSED_RESIDUAL", switch):
            step()
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):
                step()
            end.record()
            end.synchronize()
            peaks.append(torch.cuda.max_memory_allocated() - baseline)
            metrics[f"{label}_{name}_ms"] = start.elapsed_time(end) / 5
            metrics[f"{label}_{name}_peak_MiB"] = peaks[-1] / 2**20
    assert 0 < peaks[1] < peaks[0], f"peak allocated bytes eager={peaks[0]} fused={peaks[1]}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_short_conv", partial_state=False)
@env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "1")
def run(ctx) -> dict:
    torch.manual_seed(47)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    apply_inkling2_patches()
    checks, metrics = {}, {}
    record_check(checks, "warmed_at_model_load", _warmup)
    for dynamic, classes in (
        (False, (Inkling2ShortConvolution, Inkling2LoopShortConvolution)),
        (True, (Inkling2DynamicShortConvolution, Inkling2LoopDynamicShortConvolution)),
    ):
        label = "dynamic" if dynamic else "static"
        record_check(checks, f"{label}_taps_and_gradients", lambda: _tap_sweep(dynamic))
        record_check(checks, f"{label}_fp64_finite_difference", lambda: _finite_differences(dynamic))
        for cls in classes:
            record_check(checks, cls.__name__, lambda: _model_parity(cls, dynamic))
        record_check(checks, f"{label}_memory", lambda: _benchmark(metrics, dynamic))
    record_check(checks, "explicit_segment_ids", _seq_idx)
    record_check(checks, "frozen_bf16_static", _frozen_bf16_static)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
