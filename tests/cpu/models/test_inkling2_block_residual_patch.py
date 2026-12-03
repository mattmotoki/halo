"""The CPU block residual across query counts, strided state stacks and frozen inputs."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    apply_inkling2_patches,
)

HIDDEN = 64
# Inkling-2-Small's 48 layers in blocks of 6: the final residual reads all eight finished blocks.
BLOCK_COUNTS = (0, 1, 8)


def _scored(forward, module, block_states, partial):
    outputs = torch.stack(forward(module, block_states, partial))
    weights = torch.linspace(-1.0, 1.0, outputs.numel()).reshape_as(outputs)
    active = tuple(x for x in (block_states, partial, module.query) if x.requires_grad)
    return outputs.detach(), *torch.autograd.grad((outputs * weights).sum(), active)


@pytest.mark.parametrize("num_queries", [1, 2, 3, 4])
@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
@pytest.mark.parametrize("block_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("trainable", [(True, True, False), (False, True, True), (True, False, True)])
def test_the_patch_is_the_upstream_residual(num_queries, blocks, block_dtype, trainable):
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    module.query.requires_grad_(trainable[2])
    block_states = torch.randn(7, 2, blocks + 1, HIDDEN, dtype=block_dtype).transpose(0, 1)[:, :, 1:]
    partial = torch.randn(2, 7, HIDDEN, 2)[..., 0]
    block_states.requires_grad_(trainable[0])
    partial.requires_grad_(trainable[1])
    expected = _scored(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, module, block_states, partial)
    actual = _scored(_block_attention_residual_forward, module, block_states, partial)
    assert actual[0].shape == (num_queries, 2, 7, HIDDEN)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0.008 if want.dtype == torch.bfloat16 else 1e-5, atol=1e-6)


def test_apply_installs_the_residual_patch():
    apply_inkling2_patches()
    assert Inkling2BlockAttentionResidual.forward is _block_attention_residual_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
