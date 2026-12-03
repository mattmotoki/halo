#!/usr/bin/env python
"""Check Inkling 2's packed gradient against the smooth fp64 function before output rounding."""

import pytest
import torch

from halo.kernels.fused_glu import GluCombine


@pytest.mark.parametrize(("a", "b"), [(4.0, 25.0), (0.5, 0.3)])
def test_softcapped_swiglu_gradient_against_fp64_differences(a, b):
    values = torch.tensor([-9.0, -1.2, -0.03, 0, 0.25, 1.5, 12.0], dtype=torch.float64)
    gate, up = torch.meshgrid(values * a, values * b, indexing="ij")
    weight = torch.linspace(-1.5, 2.0, gate.numel(), dtype=gate.dtype).view_as(gate)

    def reference(g, u):
        return a * torch.tanh(g / a) * g.sigmoid() * (b * torch.tanh(u / b))

    t, v, s = (gate / a).tanh(), (up / b).tanh(), gate.sigmoid()
    dgate = weight * b * v * ((1 - t.square()) * s + a * t * s * (1 - s))
    dup = weight * a * t * s * (1 - v.square())
    step = 1e-5
    for derivative, plus, minus in (
        (dgate, reference(gate + step, up), reference(gate - step, up)),
        (dup, reference(gate, up + step), reference(gate, up - step)),
    ):
        torch.testing.assert_close(derivative, weight * (plus - minus) / (2 * step), atol=2e-9, rtol=2e-8)

    packed = torch.cat((gate, up), dim=-1).float().requires_grad_()
    actual = GluCombine.softcapped_swiglu(a, b).packed(packed)
    (gradient,) = torch.autograd.grad(actual, packed, weight.float())
    torch.testing.assert_close(actual, reference(gate, up).float(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(gradient, torch.cat((dgate, dup), dim=-1).float(), rtol=1e-5, atol=2e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
