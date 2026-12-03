"""Packed Inkling 2 SwiGLU against both Transformers activations, with gradient, memory and timing checks."""

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from tests.common.harness import gpu_test_main, record_check


def _check_parity(device, caps, config_cls, activation_cls):
    eager = activation_cls(config_cls(mlp_gate_softcap=caps[0], mlp_up_softcap=caps[1]))
    fused = GluCombine.softcapped_swiglu(*caps).packed
    rng = torch.Generator(device=device).manual_seed(42)
    for dtype in (torch.float32, torch.bfloat16):
        value = (torch.randn(17, 2 * 1029, dtype=dtype, device=device, generator=rng) * 5).requires_grad_()
        upstream = torch.randn(1029, 17, device=device, dtype=dtype, generator=rng).T
        expected = eager(*value.chunk(2, dim=-1))
        (expected_grad,) = torch.autograd.grad(expected, value, upstream)
        # Each bf16 value can differ by one rounding step.
        tol = {"rtol": 0.008 if dtype == torch.bfloat16 else 2e-5, "atol": 5e-6}
        saved = []

        def pack(tensor):
            saved.append((tensor.data_ptr(), tensor.shape, tensor.dtype))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = fused(value)
        assert saved == [(value.data_ptr(), value.shape, dtype)], "only the original packed input must be saved"
        torch.testing.assert_close(out, expected, **tol)
        (actual_grad,) = torch.autograd.grad(out, value, upstream)
        assert actual_grad.is_contiguous()
        torch.testing.assert_close(actual_grad, expected_grad, **tol)

        for reentrant in (False, True):
            leaf = value.detach().requires_grad_()
            out = checkpoint(fused, leaf, use_reentrant=reentrant)
            out.backward(upstream)
            torch.testing.assert_close(out, expected, **tol)
            torch.testing.assert_close(leaf.grad, expected_grad, **tol)


def _check_finite_difference(device):
    gate_cap, up_cap = 0.5, 0.3
    value = torch.tensor([[-8.0, -1.25, 0.0, 0.4, 1.3, 6.0, 1.0, 0.1, -0.7, 0.2, -0.3, -1.1]], device=device)
    gate, up = value.double().chunk(2, dim=-1)

    def oracle(g, u):
        return (gate_cap * (g / gate_cap).tanh()) * g.sigmoid() * (up_cap * (u / up_cap).tanh())

    # The output is elementwise, so perturb all gate coordinates at once and then all up coordinates.
    eps = 1e-5
    dgate = (oracle(gate + eps, up) - oracle(gate - eps, up)) / (2 * eps)
    dup = (oracle(gate, up + eps) - oracle(gate, up - eps)) / (2 * eps)
    out = GluCombine.softcapped_swiglu(gate_cap, up_cap).packed(value.requires_grad_())
    (grad,) = torch.autograd.grad(out.sum(), value)
    torch.testing.assert_close(grad.double(), torch.cat((dgate, dup), dim=-1), atol=2e-7, rtol=1e-5)


def _measure(fn, value, upstream):
    def step():
        torch.autograd.grad(fn(value), value, upstream)

    step()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        step()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 10, (torch.cuda.max_memory_allocated() - baseline) / 2**20


@gpu_test_main(exact_world_size=1, prefix="inkling2_swiglu", partial_state=False)
def run(ctx) -> dict:
    assert fused_glu_enabled(), "This test requires HALO_FUSED_GLU=1"
    checks = {}
    for caps in ((4.0, 25.0), (0.5, 0.3), (1.1, 2.3)):
        for config_cls, activation_cls in (
            (Inkling2TextConfig, Inkling2SoftcappedSwiGLU),
            (Inkling2LoopTextConfig, Inkling2LoopSoftcappedSwiGLU),
        ):
            record_check(
                checks,
                f"packed_parity_and_checkpoint[{activation_cls.__name__},{caps}]",
                lambda: _check_parity(ctx.device, caps, config_cls, activation_cls),
            )
    record_check(checks, "fp64_finite_difference", lambda: _check_finite_difference(ctx.device))

    rng = torch.Generator(device=ctx.device).manual_seed(43)
    value = torch.randn(4096, 2 * 2304, dtype=torch.bfloat16, device=ctx.device, generator=rng, requires_grad=True)
    upstream = torch.randn(4096, 2304, dtype=value.dtype, device=value.device, generator=rng)
    eager = Inkling2SoftcappedSwiGLU(Inkling2TextConfig(mlp_gate_softcap=4.0, mlp_up_softcap=25.0))
    eager_ms, eager_mib = _measure(lambda x: eager(*x.chunk(2, dim=-1)), value, upstream)
    packed_ms, packed_mib = _measure(GluCombine.softcapped_swiglu(4.0, 25.0).packed, value, upstream)
    checks["smaller_forward_backward_peak"] = 0 < packed_mib < eager_mib
    return {
        "checks": checks,
        "metrics": {
            "eager_ms": eager_ms,
            "packed_ms": packed_ms,
            "eager_peak_MiB": eager_mib,
            "packed_peak_MiB": packed_mib,
        },
    }


if __name__ == "__main__":
    run()
