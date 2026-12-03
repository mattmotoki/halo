"""Attention sink scaling and gradients on the CPU path."""

import pytest
import torch

from halo.kernels.attention_sink import fused_sink_scale_transpose


def test_sink_scale_matches_two_column_softmax_and_finite_differences():
    generator = torch.Generator().manual_seed(23)

    def leaf(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=generator, requires_grad=True)

    out = leaf(2, 4, 3, 2).transpose(1, 2)
    lse = leaf(2, 3, 4)
    sinks = leaf(2, 3, 3).transpose(1, 2).unsqueeze(-1)
    actual = fused_sink_scale_transpose(out, lse, sinks)
    logits = torch.cat((lse[:, :, :3, None], sinks), dim=-1)
    expected = (out[:, :, :3] * logits.softmax(-1)[..., :1]).transpose(1, 2)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected)
    assert torch.autograd.gradcheck(fused_sink_scale_transpose, (out, lse, sinks))


def test_sink_only_and_padded_rows_have_zero_gradients():
    out = torch.tensor([[[[2.0], [float("inf")], [float("nan")]]]], requires_grad=True)
    lse = torch.tensor([[[0.0, -float("inf"), float("nan")]]], requires_grad=True)
    sinks = torch.zeros(1, 1, 2, 1, requires_grad=True)
    actual = fused_sink_scale_transpose(out, lse, sinks)
    torch.testing.assert_close(actual.flatten(), torch.tensor([1.0, 0.0]))
    probe = torch.tensor([1.0, float("inf")]).reshape_as(actual)
    gradients = torch.autograd.grad(actual, (out, lse, sinks), probe)
    for gradient, values in zip(gradients, ([0.5, 0, 0], [0.5, 0, 0], [-0.5, 0]), strict=True):
        torch.testing.assert_close(gradient.flatten(), torch.tensor(values))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
