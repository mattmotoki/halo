#!/usr/bin/env python
"""Block attention residual timing, memory and parity at Inkling-2-Mini and Small widths."""

from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.env import env_pinned
from halo.kernels import attention_residual
from halo.kernels.attention_residual import fused_attention_residual
from halo.models.families.inkling2 import UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, _block_attention_residual_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def _scored(forward, module, block_states, partial, probe):
    """Outputs, input and query gradients, median milliseconds and peak GiB above inputs."""

    def step():
        outputs = forward(module, block_states, partial)
        return outputs, torch.autograd.grad(outputs, (block_states, partial, module.query), probe)

    step()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    elapsed = []
    for _ in range(3):
        start.record()
        step()
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end))
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    outputs, grads = step()
    return outputs, grads, median(elapsed), peak


def check_matches_upstream_in_no_more_memory(metrics, hidden, tokens, blocks, num_queries):
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).cuda()
    generator = torch.Generator(device="cuda").manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, tokens, blocks, hidden, device="cuda", dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, tokens, hidden, device="cuda", generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, tokens, hidden, device="cuda", generator=generator).unbind(0)
    shape = f"h{hidden}_t{tokens}_k{blocks}_q{num_queries}"
    state_grad = attention_residual._state_grad_kernel

    def require_fused(*args, **kwargs):
        kwargs["allow_fallback"] = False
        return fused_attention_residual(*args, **kwargs)

    launch = state_grad.run

    def record_resources(*args, **kwargs):
        program = launch(*args, **kwargs)
        metrics[f"{shape}_state_grad_registers"] = program.n_regs
        metrics[f"{shape}_state_grad_spills"] = program.n_spills
        return program

    with (
        patch.object(attention_residual, "fused_attention_residual", side_effect=require_fused) as fused,
        patch.object(state_grad, "run", record_resources),
    ):
        outputs = _block_attention_residual_forward(module, block_states, partial)
        torch.autograd.grad(outputs, (block_states, partial, module.query), probe)
        fused.assert_called_once()
    del outputs
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        runs[name] = _scored(forward, module, block_states, partial, probe)
        ms, gib = runs[name][2:]
        label = f"{shape}_{name}"
        metrics[f"{label}_ms"] = ms
        metrics[f"{label}_peak_GiB"] = gib
        log(f"  {label} fwd+bwd: {ms:.2f} ms / {gib:.2f} GiB peak")
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(toolkit[1][2], upstream[1][2], rtol=1e-4, atol=2e-4)
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"
    assert metrics[f"{shape}_state_grad_spills"] == 0, f"the state gradient spills registers at {shape}"


def check_rms_projection():
    # Nearly parallel states, queries and cotangents make the RMS derivative subtract similar values.
    direction = torch.randn(1, 1, 1, 2304, device="cuda").expand(1, 5, 1, -1)
    states = direction + 0.01 * torch.randn(1, 5, 6, 2304, device="cuda")
    states[:, :, 1:] *= -1
    blocks, partial = states[:, :, :-1].requires_grad_(), states[:, :, -1].requires_grad_()
    queries = direction[0, 0].expand(4, -1).contiguous().requires_grad_()
    probe = direction.expand(-1, -1, 4, -1)
    for scale in (0.0, 0.02, 1.0):
        fused = fused_attention_residual(blocks, partial, queries, 1e-6, scale)
        stack = torch.cat((blocks.double(), partial.double().unsqueeze(-2)), -2)
        u = stack * torch.rsqrt(stack.square().mean(-1, keepdim=True) + 1e-6)
        expected = ((u @ queries.double().T * scale).softmax(-2).transpose(-1, -2) @ u).float()
        for actual, exact in zip(
            torch.autograd.grad(fused, (blocks, partial, queries), probe),
            torch.autograd.grad(expected, (blocks, partial, queries), probe),
            strict=True,
        ):
            torch.testing.assert_close(actual, exact, rtol=2e-4, atol=4e-5)


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
@env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "1")
def run(ctx) -> dict:
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(43)
    checks, metrics = {}, {}
    record_check(checks, "rms_projection", check_rms_projection)
    for hidden, tokens, blocks in ((2304, 4096, 4), (4608, 8192, 8)):
        for q in (1, 3, 4):
            record_check(
                checks,
                f"h{hidden}_q{q}",
                lambda: check_matches_upstream_in_no_more_memory(metrics, hidden, tokens, blocks, q),
            )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
