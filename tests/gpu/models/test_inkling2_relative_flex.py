#!/usr/bin/env python
"""Check Inkling 2 FlexAttention outputs, gradients, warmup, time and peak CUDA memory."""

import time
from unittest.mock import patch

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import triton

from halo.models.attention import inkling2_relative_flex as flex_kernel
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text", batch: int = 4) -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (batch, length), device=DEV, generator=generator)
    attention_mask = (torch.arange(length, device=DEV) >= (1 + 3 * torch.arange(batch, device=DEV))[:, None]).long()
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(1, query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    out, _ = inkling2_modeling.eager_attention_forward(
        _Layer(), query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    out, _ = inkling2_relative_flex_attention(
        _Layer(), query, key, value, None, scaling=query.shape[-1] ** -0.5, position_bias=relative, sinks=sinks
    )
    return out


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_batched_vs_rows() -> None:
    """Compare one batched sliding call with four single-row calls, including a row that reaches only the sink."""
    batch, length, heads, kv_heads, dim, extent = 4, 1024, 12, 2, 64, 128
    gen = torch.Generator(device=DEV).manual_seed(11)

    def projected(nheads, width):
        return (
            torch.randn(batch, length, nheads, width, generator=gen, device=DEV, dtype=torch.bfloat16)
            .transpose(1, 2)
            .requires_grad_()
        )

    inputs = (
        projected(heads, dim),
        projected(kv_heads, dim),
        projected(kv_heads, dim),
        projected(heads, extent),
        projected(heads, 1),
    )
    dy = torch.randn(batch, length, heads, dim, generator=gen, device=DEV, dtype=torch.bfloat16)
    row = torch.arange(batch, device=DEV)[:, None]
    index = torch.arange(length, device=DEV)
    positions = index % (257 + 37 * row)
    valid = (index >= 5 * row) & (row != batch - 1)
    row_masks = list(zip(positions.split(1), valid.split(1), strict=True))

    def attend(tensors, pos, mask):
        q, k, v, bias, sinks = tensors
        return inkling2_relative_flex_attention(
            None,
            q,
            k,
            v,
            mask,
            dim**-0.5,
            sliding_window=extent,
            position_bias=bias,
            sinks=sinks,
            position_ids=pos,
        )[0]

    def step(batched):
        if batched:
            out = attend(inputs, positions, valid)
        else:
            out = torch.cat(
                [attend([t[i : i + 1] for t in inputs], pos, mask) for i, (pos, mask) in enumerate(row_masks)]
            )
        return out.detach(), *torch.autograd.grad(out, inputs, dy)

    with patch.object(flex_kernel, "_compiled_flex", wraps=flex_kernel._compiled_flex) as compiled:
        actual = step(True)
    compiled.assert_called_once()
    for arg, source in zip(compiled.call_args.args, inputs[:3], strict=True):
        assert arg.data_ptr() == source.data_ptr() and arg.stride() == source.stride()
    expected = step(False)
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, rtol=1.6e-2, atol=2e-3)
        assert got[-1].count_nonzero() == 0, "a sink-only row has zero output and input gradients"
    del actual, expected
    valid = torch.ones_like(valid)
    row_masks = list(zip(positions.split(1), valid.split(1), strict=True))
    for name, batched in (("row loop", False), ("batched", True)):
        ms, gib = _time_and_peak(lambda: step(batched))
        log(f"  B=4, S=1024, sliding fwd+bwd ({name}): {ms:.2f} ms / {gib:.3f} GiB peak")


def check_warmed_batches() -> None:
    """Run the tiny Small model with varying batch and sequence lengths after warming its attention."""
    model = _model().bfloat16()
    _use(model, INKLING2_RELATIVE_FLEX)
    torch.compiler.reset()
    with torch.inference_mode():
        warm_registered_kernels(model)
    counters = torch._dynamo.utils.counters["stats"]
    warmed = counters["unique_graphs"]

    def check_cache(*, fn, **_):
        assert fn.module != "halo.kernels.attention_sink", f"{fn.name} compiled after warmup"
        return False

    with (
        torch.compiler.set_stance("fail_on_recompile"),
        patch.object(triton.knobs.runtime, "jit_cache_hook", check_cache),
    ):
        for batch, length in ((1, 71), (2, 256), (4, 300), (8, 199), (16, 131), (32, 129)):
            model.zero_grad(set_to_none=True)
            for mode in (torch.no_grad, torch.inference_mode, torch.enable_grad):
                with mode():
                    ids = torch.randint(3, model.config.vocab_size, (batch, length), device=DEV)
                    mask = torch.ones(length, batch, dtype=torch.long, device=DEV).T
                    mask[-1, :9] = 0
                    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                    if torch.is_grad_enabled():
                        logits.float().square().mean().backward()
    assert counters["unique_graphs"] == warmed, "the model compiled another graph after attention warmup"


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def flex():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", flex)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        f"  8,192 tokens fwd+bwd: eager {times['eager'][0]:.1f} ms / {times['eager'][1]:.1f} GiB peak, "
        f"flex {times['flex'][0]:.1f} ms / {times['flex'][1]:.1f} GiB peak"
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 kernel call takes ``_KERNEL_OPTIONS``, which the fp32 tiny model does not reach."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    for label, attention in (("eager", _eager_attention), ("flex", _flex_attention)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, flex {errors['flex'][name]:.2e}")
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    flex_error, eager_error = (sum(errors[label][name] for name in gradients) for label in ("flex", "eager"))
    assert flex_error <= eager_error, (
        f"flex gradients are further from fp64 than eager's: summed relative error {flex_error:.2e} against "
        f"{eager_error:.2e}"
    )


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "warmed_batches", check_warmed_batches)
    torch.compiler.reset()
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES, batch=1))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "batched_vs_rows", check_batched_vs_rows)
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    return {"checks": checks}


if __name__ == "__main__":
    run()
