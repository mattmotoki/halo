"""Document isolation and padding on the CPU short-convolution paths for Mini and Small."""

import math

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2DynamicShortConvolution, Inkling2ShortConvolution
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
    Inkling2LoopShortConvolution,
)

from halo.models.families.inkling2 import apply_inkling2_patches


@pytest.mark.parametrize(
    "cls",
    [
        Inkling2ShortConvolution,
        Inkling2LoopShortConvolution,
        Inkling2DynamicShortConvolution,
        Inkling2LoopDynamicShortConvolution,
    ],
)
@pytest.mark.parametrize("use_seq_idx", [False, True], ids=["positions", "seq_idx"])
def test_masked_packed_convolution_matches_individual_documents(cls, use_seq_idx):
    torch.manual_seed(31)
    apply_inkling2_patches()
    dynamic = cls in (Inkling2DynamicShortConvolution, Inkling2LoopDynamicShortConvolution)
    taps, hidden, lengths = 3, 16, (3, 1, 6)
    if dynamic:
        module = cls(hidden, 4, 2, taps, 0, 0)
        with torch.no_grad():
            module.static_weight.normal_()
    else:
        module = cls(hidden, taps, 0, 0)
    x = torch.randn(1, sum(lengths), hidden, requires_grad=True)
    projected_from = torch.randn(1, sum(lengths), 4, requires_grad=dynamic)
    mask = torch.tensor([[1, 0, 1, 0, 1, 1, 0, 1, 1, 0]], dtype=torch.bool)
    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    kwargs = {"seq_idx": positions.eq(0).int().cumsum(-1).int()} if use_seq_idx else {}
    module.document_positions = None if use_seq_idx else positions
    actual = module(x, projected_from, conv_mask=mask, **kwargs)
    module.document_positions = None
    expected = torch.cat(
        [
            module(tokens, source, conv_mask=keep)
            for tokens, source, keep in zip(
                x.split(lengths, 1), projected_from.split(lengths, 1), mask.split(lengths, 1), strict=True
            )
        ],
        dim=1,
    )
    # The one-token document is masked. Its unmasked residual is its only contribution.
    denominator = math.sqrt((2 if dynamic else 1) * taps + 1)
    torch.testing.assert_close(actual[:, 3], x[:, 3] / denominator)
    torch.testing.assert_close(actual, expected)
    inputs = tuple(t for t in (x, projected_from, *module.parameters()) if t.requires_grad)
    probe = torch.randn_like(actual)
    for got, want in zip(
        torch.autograd.grad(actual, inputs, probe), torch.autograd.grad(expected, inputs, probe), strict=True
    ):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
