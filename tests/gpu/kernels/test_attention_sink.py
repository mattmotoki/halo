"""Attention sink output, gradients, and training memory at Inkling 2 head widths."""

from itertools import product

import torch

from halo.env import env_pinned
from halo.kernels.attention_sink import fused_sink_scale_transpose
from tests.common.harness import gpu_test_main, record_check


def _reference(out, lse, sinks):
    length = sinks.size(2)
    logits = torch.cat((lse[:, :, :length, None], sinks), dim=-1)
    return (out[:, :, :length] * logits.softmax(-1)[..., :1]).transpose(1, 2)


def _check_views_and_gradients(dtype):
    batch, heads, length, padded, width = 4, 3, 37, 129, 65
    out = torch.randn(batch, padded, heads, width, dtype=dtype, device="cuda").transpose(1, 2)
    lse = torch.randn(batch, heads, padded, device="cuda")
    sinks = torch.randn(batch, length, heads, dtype=dtype, device="cuda").transpose(1, 2).unsqueeze(-1)
    # The first row has only a sink. The padded tail has no cotangent.
    out[0] = float("inf")
    lse[0] = -float("inf")
    out[:, :, length:] = float("nan")
    lse[:, :, length:] = float("nan")
    probe = torch.randn(batch, length, heads, width, 2, dtype=dtype, device="cuda")[..., 1]
    probe[0] = float("inf")
    for needs in product((False, True), repeat=3):
        inputs = tuple(t.detach().requires_grad_(g) for t, g in zip((out, lse, sinks), needs, strict=True))
        actual = fused_sink_scale_transpose(*inputs)
        expected = _reference(*(t[1:].double() for t in inputs))
        assert actual.is_contiguous() and actual.requires_grad == any(needs)
        assert torch.count_nonzero(actual[0]) == 0
        rtol = 0.008 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(actual[1:], expected.to(dtype), rtol=rtol, atol=2e-6)
        trainable = [t for t in inputs if t.requires_grad]
        if trainable:
            grads = torch.autograd.grad(actual, trainable, probe)
            refs = torch.autograd.grad(expected, trainable, probe[1:].double())
            for grad, ref in zip(grads, refs, strict=True):
                torch.testing.assert_close(grad, ref, rtol=0.008 if grad.dtype == torch.bfloat16 else 2e-5, atol=2e-6)


def _check_finite_differences():
    doubles = tuple(
        torch.randn(shape, dtype=torch.float64, device="cuda", requires_grad=True)
        for shape in ((1, 2, 3, 3), (1, 2, 3), (1, 2, 2, 1))
    )
    assert torch.autograd.gradcheck(fused_sink_scale_transpose, doubles, atol=2e-8, rtol=2e-7)
    inputs = [
        torch.randn(shape, device="cuda", requires_grad=True) for shape in ((2, 2, 5, 7), (2, 2, 5), (2, 2, 3, 1))
    ]
    output = fused_sink_scale_transpose(*inputs)
    probe = torch.randn_like(output)
    grads = torch.autograd.grad(output, inputs, probe)
    points = [t.detach().double() for t in inputs]
    for i, grad in enumerate(grads):
        direction = torch.randn_like(points[i])
        plus, minus = points.copy(), points.copy()
        plus[i] = points[i] + 1e-5 * direction
        minus[i] = points[i] - 1e-5 * direction
        difference = ((_reference(*plus) - _reference(*minus)) * probe).sum() / 2e-5
        torch.testing.assert_close((grad.double() * direction).sum(), difference, atol=2e-6, rtol=2e-5)


def _check_memory_and_time(metrics):
    batch, length, heads, width = 1, 4096, 48, 128
    out = torch.randn(batch, length, heads, width, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    lse = torch.randn(batch, heads, length, device="cuda")
    sinks = torch.randn(batch, length, heads, device="cuda", dtype=torch.bfloat16).transpose(1, 2).unsqueeze(-1)
    inputs = tuple(t.requires_grad_() for t in (out, lse, sinks))
    probe = torch.randn_like(out.transpose(1, 2))

    def eager(out, lse, sinks):
        share = (lse - sinks.squeeze(-1).float()).sigmoid()
        return (out.float() * share.unsqueeze(-1)).to(out.dtype).transpose(1, 2).contiguous()

    with env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "0"):
        torch.testing.assert_close(fused_sink_scale_transpose(*inputs), eager(*inputs), atol=0, rtol=0)
    storage = {t.untyped_storage().data_ptr() for t in inputs}

    def pack(t):
        assert t.untyped_storage().data_ptr() in storage, f"extra saved tensor {t.shape} {t.dtype}"
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        torch.autograd.grad(fused_sink_scale_transpose(*inputs), inputs, probe)
    for label, fn in (("eager", eager), ("fused", fused_sink_scale_transpose)):
        torch.autograd.grad(fn(*inputs), inputs, probe)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            torch.autograd.grad(fn(*inputs), inputs, probe)
        end.record()
        end.synchronize()
        metrics[f"{label}_ms"] = start.elapsed_time(end) / 5
        metrics[f"{label}_peak_MiB"] = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    assert 0 < metrics["fused_peak_MiB"] < metrics["eager_peak_MiB"], metrics


@gpu_test_main(exact_world_size=1, prefix="attention_sink", partial_state=False)
@env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "1")
def run(ctx):
    torch.manual_seed(73)
    checks, metrics = {}, {}
    for dtype in (torch.bfloat16, torch.float32):
        record_check(checks, f"views_and_gradients_{dtype}", lambda: _check_views_and_gradients(dtype))
    record_check(checks, "fp64_finite_differences", _check_finite_differences)
    record_check(checks, "memory_and_time", lambda: _check_memory_and_time(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
