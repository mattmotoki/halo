"""Inkling 2 residual and message-gate gradients, projection adapters, and forward/backward memory at release widths."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
from peft import LoraConfig, inject_adapter_in_model
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopMessageGate,
)

from halo.env import env_pinned
from halo.kernels.attention_residual import fused_attention_residual
from halo.kernels.message_gate import fused_pair_rms_norm_concat, fused_tanh_message_blend
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check


def _norm(x, eps):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _residual(blocks, partial, queries, eps=1e-6, scale=None, dtype=torch.float32):
    states = _norm(torch.cat((blocks, partial.unsqueeze(-2)), dim=-2).to(dtype), eps)
    scale = states.size(-1) ** -0.5 if scale is None else scale
    weights = ((states @ queries.to(dtype).T) * scale).softmax(dim=-2)
    return weights.transpose(-2, -1) @ states


def _pair(hidden, message, eps, out_dtype):
    return torch.cat((_norm(hidden, eps), _norm(message, eps)), dim=-1).to(out_dtype)


def _blend(hidden, message, forget, gain):
    return (1 - forget.tanh()) * hidden + gain.tanh() * message


def _assert_close(actual, expected):
    # Wide fp32 reductions reorder additions. Two adjacent bf16 values differ by at most 1/128 relatively.
    rtol = 0.008 if expected.dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=rtol)


def _check_vjp(actual, expected, inputs, probe=None):
    _assert_close(actual, expected)
    if probe is None:
        # A padded cotangent exercises row strides without a size-one dimension.
        probe = torch.randn(*actual.shape, 2, dtype=actual.dtype, device=actual.device)[..., 1]
    trainable = tuple(x for x in inputs if x.requires_grad)
    actual_grads = torch.autograd.grad(actual, trainable, probe)
    expected_grads = torch.autograd.grad(expected, trainable, probe)
    for grad, ref in zip(actual_grads, expected_grads, strict=True):
        _assert_close(grad, ref)


def _residual_sweep(hidden):
    for blocks in range(9):
        # Mini's previous pass supplies a slice of a larger block stack.
        history = torch.randn(2, 7, blocks + 2, hidden, device="cuda", dtype=torch.bfloat16)[:, :, 1:-1]
        for count in range(1, 5):
            partial = torch.randn(2, 7, hidden, device="cuda")
            queries = torch.randn(count, hidden, device="cuda")
            history.requires_grad_(True)
            partial.requires_grad_(True)
            queries.requires_grad_((blocks + count) % 2 == 0)
            inputs = (history, partial, queries)
            _check_vjp(fused_attention_residual(*inputs, 1e-6), _residual(*inputs), inputs)


def _residual_grad_subsets():
    for active in ((0,), (1,), (2,), (0, 2), (1, 2)):
        # The tail crosses a query-gradient reduction tile. The partial state and queries use bf16 here.
        inputs = (
            torch.randn(1, 259, 3, 119, device="cuda"),
            torch.randn(1, 259, 119, device="cuda", dtype=torch.bfloat16),
            torch.randn(2, 119, device="cuda", dtype=torch.bfloat16),
        )
        for index in active:
            inputs[index].requires_grad_()
        probe = torch.randn(1, 259, 2, 119, device="cuda")
        actual = fused_attention_residual(*inputs, 0.02, scale=0.03)
        _check_vjp(actual, _residual(*inputs, eps=0.02, scale=0.03), inputs, probe)
        if active == (2,):
            first, second = (
                torch.autograd.grad(fused_attention_residual(*inputs, 0.02, scale=0.03), inputs[2], probe)[0]
                for _ in range(2)
            )
            assert torch.equal(first, second), "query gradients must repeat for identical inputs"


def _saved_residual_storage():
    blocks = torch.randn(1, 17, 8, 128, device="cuda", requires_grad=True)
    partial = torch.randn(1, 17, 128, device="cuda", requires_grad=True)
    queries = torch.randn(3, 128, device="cuda", requires_grad=True)
    inputs = {x.untyped_storage().data_ptr() for x in (blocks, partial, queries)}
    extra = []

    def pack(tensor):
        if tensor.untyped_storage().data_ptr() not in inputs:
            extra.append(tensor.numel() * tensor.element_size())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        fused_attention_residual(blocks, partial, queries, 1e-6).sum().backward()
    # At most one fp32 inverse RMS per state and one logit per query and state.
    assert sum(extra) <= 4 * 17 * 9 * (1 + 3), f"saved {sum(extra)} bytes beside the inputs"


def _gate_subsets():
    for dtype in (torch.float32, torch.bfloat16):
        values = tuple(
            # Hidden state and message can be views from a different query slot at each token.
            torch.randn(2, 7, 4, 137, device="cuda", dtype=dt)[:, :, slot]
            for slot, dt in enumerate((dtype, torch.float32, torch.bfloat16, dtype))
        )
        for needs in ((0,), (1,), (2,), (3,), (0, 1, 2, 3)):
            inputs = tuple(value.detach().requires_grad_(i in needs) for i, value in enumerate(values))
            _check_vjp(fused_tanh_message_blend(*inputs), _blend(*(x.float() for x in inputs)), inputs)
            if needs[0] < 2:
                hidden, message = inputs[:2]
                _check_vjp(
                    fused_pair_rms_norm_concat(hidden, message, 0.03, dtype),
                    _pair(hidden.float(), message.float(), 0.03, dtype),
                    (hidden, message),
                )


def _finite_difference(fn, oracle, inputs):
    out = fn(*inputs)
    probe = torch.randn_like(out)
    gradients = torch.autograd.grad(out, inputs, probe)
    point = [x.detach().double() for x in inputs]
    for x, gradient in zip(point, gradients, strict=True):
        estimates = []
        for coordinate in x.view(-1):
            original = coordinate.clone()
            coordinate.copy_(original + 1e-5)
            above = (oracle(*point) * probe).sum()
            coordinate.copy_(original - 1e-5)
            below = (oracle(*point) * probe).sum()
            coordinate.copy_(original)
            estimates.append((above - below) / 2e-5)
        fd = torch.stack(estimates).view_as(x)
        torch.testing.assert_close(gradient.double(), fd, atol=2e-6, rtol=2e-5)


def _check_finite_differences():
    def leaf(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    _finite_difference(
        lambda *x: fused_attention_residual(*x, 0.17, scale=0.41),
        lambda *x: _residual(*x, eps=0.17, scale=0.41, dtype=torch.float64),
        (leaf(2, 2, 7), leaf(2, 7), leaf(3, 7)),
    )
    _finite_difference(
        lambda *x: fused_pair_rms_norm_concat(*x, 0.17, torch.float32),
        lambda *x: _pair(*x, 0.17, torch.float64),
        (leaf(2, 7), leaf(2, 7)),
    )
    _finite_difference(fused_tanh_message_blend, _blend, tuple(leaf(2, 7) for _ in range(4)))


def _model_residuals():
    config = SimpleNamespace(hidden_size=128, loop_layer_index_start=1, loop_layer_index_end=3)
    for module in (
        Inkling2BlockAttentionResidual(config, num_queries=1),
        Inkling2LoopBlockAttentionResidual(config, num_queries=3),
        Inkling2LoopMessageAttentionResidual(config),
    ):
        module.cuda()
        torch.nn.init.normal_(module.query)
        message = isinstance(module, Inkling2LoopMessageAttentionResidual)
        blocks = torch.randn(2, 13, 8, 128, dtype=torch.bfloat16, device="cuda")[:, :, 2:6].requires_grad_()
        partial = torch.randn(2, 13, 128, device="cuda", requires_grad=True)
        for autocast in (False, True):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                queries = module.query[1] if message else module.query.view(-1, 128)
                expected = _residual(blocks, partial, queries, eps=module.norm.eps)
                with env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "0"):
                    off = module(blocks, partial, 1) if message else torch.stack(module(blocks, partial), dim=-2)
                    torch.testing.assert_close(off, expected, atol=0, rtol=0)
                if autocast:
                    out = module(blocks, partial, 1) if message else module(blocks, partial)
                else:
                    with patch.object(torch, "cat", side_effect=AssertionError("residual materialized a stack")):
                        out = module(blocks, partial, 1) if message else module(blocks, partial)
                actual = out if message else torch.stack(out, dim=-2)
            _check_vjp(actual, expected, (blocks, partial, module.query))


def _norm_forward_hook():
    block = Inkling2LoopBlockAttentionResidual(SimpleNamespace(hidden_size=128)).cuda()
    partial = torch.ones(1, 3, 128, device="cuda")
    history = partial.new_empty((1, 3, 0, 128))

    def replace_norm(module, _args, out):
        if module is block.norm:
            return torch.full_like(out, 7)
        return None

    with torch.nn.modules.module.register_module_forward_hook(replace_norm):
        (actual,) = block(history, partial)
    torch.testing.assert_close(actual, torch.full_like(partial, 7), rtol=0, atol=0)


def _warmup_covers_decoder_calls():
    # A width used only here prevents an earlier parity check from priming any of these signatures.
    width = 193
    config = SimpleNamespace(
        hidden_size=width, loop_layer_index_start=1, loop_layer_index_end=3, loop_gate_rank=16, rms_norm_eps=1e-6
    )
    block = Inkling2LoopBlockAttentionResidual(config).requires_grad_(False)
    message = Inkling2LoopMessageAttentionResidual(config)
    gate = Inkling2LoopMessageGate(config).requires_grad_(False)
    gate.down_proj.bfloat16()
    model = torch.nn.ModuleList([block, message, gate])
    owners = {fused_attention_residual.__module__, fused_pair_rms_norm_concat.__module__}
    compiled = []

    def hook(*, fn, **_):
        if fn.module in owners:
            compiled.append((fn.module, fn.name))
        return False

    original = triton.knobs.runtime.jit_cache_hook
    triton.knobs.runtime.jit_cache_hook = hook
    try:
        with torch.inference_mode():
            warm_registered_kernels(model)
        assert {module for module, _ in compiled} == owners, f"warm-up compiled {compiled}"
        compiled.clear()
        model.cuda()
        with patch.object(torch, "cat", side_effect=AssertionError("warm-up probe dispatched to eager")):
            empty = torch.empty(1, 7, 0, width, device="cuda", dtype=torch.bfloat16)
            partial = torch.randn(1, 7, width, device="cuda", requires_grad=True)
            (out,) = block(empty, partial)
            torch.autograd.grad(out.sum(), partial)

            for tokens, previous in ((17, 1), (35, 8)):
                if previous == 8:
                    # FSDP2 can read a bf16 query from masters that warmed in fp32.
                    message.bfloat16()
                history = torch.randn(1, tokens, previous + 2, width, device="cuda", dtype=torch.bfloat16)
                history = history[:, :, 1:-1].requires_grad_()
                partial = torch.randn(1, tokens, width, device="cuda")
                out = message(history, partial, 1)
                probe = torch.ones((), device="cuda").expand_as(out)
                if previous > 1:
                    probe = torch.randn(*out.shape, 2, device="cuda")[..., 1]
                torch.autograd.grad(out, (history, message.query), probe)

            hidden = torch.randn(1, 17, 4, width, device="cuda", dtype=torch.bfloat16)[:, :, 1]
            signal = torch.randn(1, 17, 4, width, device="cuda")[:, :, 2].requires_grad_()
            for amp in (False, True):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out = gate(hidden, signal)
                torch.autograd.grad(out, signal, torch.randn(*out.shape, 2, device="cuda")[..., 1])
    finally:
        triton.knobs.runtime.jit_cache_hook = original
    assert not compiled, f"decoder calls compiled new variants after model load: {compiled}"


def _eager_gate(module, hidden, message):
    hidden, message = hidden.float(), message.float()
    pair = _pair(hidden, message, module.norm.eps, module.down_proj.weight.dtype)
    down = module.down_proj(pair).float()
    forget = module.forget_gate_proj(down.to(module.forget_gate_proj.weight.dtype)).float()
    gain = module.message_gate_proj(down.to(module.message_gate_proj.weight.dtype)).float()
    return _blend(hidden, message, forget, gain)


def _model_gate():
    config = SimpleNamespace(hidden_size=128, loop_gate_rank=16, rms_norm_eps=0.015)
    for dtype, gate_dtype in (
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ):
        gate = Inkling2LoopMessageGate(config).to(device="cuda", dtype=dtype)
        gate.forget_gate_proj.to(gate_dtype)
        gate.message_gate_proj.to(gate_dtype)
        adapters = LoraConfig(r=4, lora_alpha=4, target_modules=["down_proj", "forget_gate_proj", "message_gate_proj"])
        inject_adapter_in_model(adapters, gate)
        for name, param in gate.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(param, std=0.02)
        hidden = torch.randn(2, 9, 128, device="cuda", dtype=dtype, requires_grad=True)
        message = torch.randn(2, 9, 4, 128, device="cuda")[:, :, 2].requires_grad_()
        for autocast in (False, True):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                expected = _eager_gate(gate, hidden, message)
                with env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "0"):
                    torch.testing.assert_close(gate(hidden, message), expected, atol=0, rtol=0)
                with patch.object(torch, "cat", side_effect=AssertionError("message gate materialized a pair")):
                    actual = gate(hidden, message)
            _check_vjp(actual, expected, (hidden, message, *gate.parameters()))


def _measure(fn, inputs, probe):
    trainable = tuple(x for x in inputs if x.requires_grad)

    def step():
        torch.autograd.grad(fn(*inputs), trainable, probe)

    step()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(5):
        step()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 5, (torch.cuda.max_memory_allocated() - base) / 2**20


def _benchmark(metrics, label, eager, fused, inputs, probe):
    for name, fn in (("eager", eager), ("fused", fused)):
        ms, mib = _measure(fn, inputs, probe)
        metrics[f"{label}_{name}_ms"] = ms
        metrics[f"{label}_{name}_peak_MiB"] = mib
    assert 0 < metrics[f"{label}_fused_peak_MiB"] < metrics[f"{label}_eager_peak_MiB"]


def _residual_benchmark(metrics, label, tokens, hidden, blocks):
    inputs = (
        torch.randn(1, tokens, blocks, hidden, dtype=torch.bfloat16, device="cuda", requires_grad=True),
        torch.randn(1, tokens, hidden, device="cuda", requires_grad=True),
        torch.randn(3, hidden, device="cuda"),
    )
    probe = torch.randn(1, tokens, 3, hidden, device="cuda")
    _benchmark(metrics, label, _residual, lambda *x: fused_attention_residual(*x, 1e-6), inputs, probe)


def _gate_benchmark(metrics):
    config = SimpleNamespace(hidden_size=2304, loop_gate_rank=64, rms_norm_eps=1e-6)
    gate = Inkling2LoopMessageGate(config).to(device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    inputs = tuple(torch.randn(1, 4096, 2304, device="cuda", requires_grad=True) for _ in range(2))
    _benchmark(metrics, "mini_gate", lambda *x: _eager_gate(gate, *x), gate, inputs, torch.randn_like(inputs[0]))


@gpu_test_main(exact_world_size=1, prefix="inkling2_residual_gate", partial_state=False)
@env_pinned("HALO_INKLING2_FUSED_RESIDUAL", "1")
def run(ctx) -> dict:
    torch.manual_seed(43)
    torch.set_float32_matmul_precision("highest")
    apply_inkling2_patches()
    checks, metrics = {}, {}
    for hidden in (2304, 4608):
        record_check(checks, f"residual_parity_{hidden}", lambda: _residual_sweep(hidden))
    record_check(checks, "residual_grad_subsets", _residual_grad_subsets)
    record_check(checks, "residual_saved_storage", _saved_residual_storage)
    record_check(checks, "gate_grad_subsets", _gate_subsets)
    record_check(checks, "fp64_finite_differences", _check_finite_differences)
    record_check(checks, "block_and_message_residuals", _model_residuals)
    record_check(checks, "gate_projection_adapters", _model_gate)
    record_check(checks, "norm_forward_hook", _norm_forward_hook)
    record_check(checks, "decoder_kernels_warmed_at_load", _warmup_covers_decoder_calls)
    record_check(checks, "mini_residual_memory", lambda: _residual_benchmark(metrics, "mini_residual", 4096, 2304, 4))
    record_check(
        checks, "small_residual_memory", lambda: _residual_benchmark(metrics, "small_residual", 8192, 4608, 8)
    )
    record_check(checks, "mini_gate_memory", lambda: _gate_benchmark(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
