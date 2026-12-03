"""Mini's eager message gate runs the installed norm and preserves the three projection dtype boundaries."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.env import uses_inkling2_fused_residual
from halo.models.families.inkling2 import apply_inkling2_patches


@pytest.mark.parametrize("trainable", [(True, True), (True, False), (False, True)])
def test_gate_on_strided_states_with_weighted_norm(trainable):
    torch.manual_seed(19)
    apply_inkling2_patches()
    gate = Inkling2LoopMessageGate(SimpleNamespace(hidden_size=32, loop_gate_rank=4, rms_norm_eps=0.02))
    gate.down_proj.bfloat16()
    gate.message_gate_proj.bfloat16()
    gate.norm = torch.nn.RMSNorm(32, eps=0.02)
    torch.nn.init.normal_(gate.norm.weight)
    hidden = torch.randn(2, 3, 32, dtype=torch.bfloat16).requires_grad_(trainable[0])
    message = torch.randn(2, 3, 4, 32)[:, :, 2].requires_grad_(trainable[1])
    calls = []
    with gate.norm.register_forward_hook(lambda _m, _args, out: calls.append(out.shape)):
        actual = gate(hidden, message)
    assert calls == [hidden.shape, hidden.shape]
    x, m = hidden.float(), message.float()
    down = gate.down_proj(torch.cat((gate.norm(x), gate.norm(m)), dim=-1).bfloat16()).float()
    forget = gate.forget_gate_proj(down).tanh()
    gain = gate.message_gate_proj(down.bfloat16()).float().tanh()
    expected = (1 - forget) * x + gain * m
    grad = torch.randn_like(expected)
    inputs = tuple(t for t in (hidden, message, *gate.parameters()) if t.requires_grad)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, want in zip(
        torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad), strict=True
    ):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_residual_switch(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_FUSED_RESIDUAL", raising=False)
    assert uses_inkling2_fused_residual()
    monkeypatch.setenv("HALO_INKLING2_FUSED_RESIDUAL", "0")
    assert not uses_inkling2_fused_residual()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
