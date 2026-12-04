# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `none`
- Team lead: `@mattmotoki`
- Branch of the public fork that holds the final code: `opt-inkling-glu`

## What changed and why

Inkling-2-Mini's looped-MoE text stack spent most of its SFT step time and activation memory in five unfused eager PyTorch patterns: soft-capped SwiGLU activations, cross-depth attention residuals, inter-loop message gates, depthwise short convolutions, and per-sequence FlexAttention with intermediate sink/transpose materializations. We implemented four dedicated Triton forward+backward kernels (`halo/kernels/fused_glu.py`, `halo/kernels/attention_residual.py`, `halo/kernels/message_gate.py`, `halo/kernels/short_conv.py`) and a batched FlexAttention path with zero-copy QKV layout and fused Triton sink-scale-transpose (`halo/kernels/attention_sink.py`, `halo/models/attention/inkling2_relative_flex.py`), wired cleanly in `halo/models/families/inkling2.py`. Using IEEE `1.0 / tl.sqrt(...)` instead of approximate `tl.rsqrt` in the RMSNorm passes preserves exact looped-MoE router decisions, keeping step-1 gradient norms identical to base across every point.

## Result

Measured on 1× NVIDIA H200 (141 GiB), `thinkingmachines/Inkling-2-Mini` (`inkling2-mini-sft-lora-1gpu`), 25 steps, 1 warm-up + 3 interleaved repeats per side, seed 42, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`:

- **Headline (geometric mean over 9 feasible points):** `2,439.1` → **`3,880.6` tokens/s/GPU** (**`1.591×` / `+59.1%`**, all 9 points outside noise, all 7 checks pass on every repeat, peak VRAM down up to **`-18.3 GiB`**).
- `seq 1k, batch 1`: `1,163.9` → `1,308.4` tok/s/GPU (`1.124×`), VRAM `53.6` → `52.7` GiB
- `seq 1k, batch 16`: `2,695.9` → `5,942.8` tok/s/GPU (`2.204×`), VRAM `119.2` → `104.5` GiB (`-14.7` GiB)
- `seq 2k, batch 1`: `2,205.8` → `2,609.7` tok/s/GPU (`1.183×`), VRAM `58.0` → `56.2` GiB
- `seq 2k, batch 8`: `2,858.8` → `5,432.2` tok/s/GPU (`1.900×`), VRAM `119.2` → `104.5` GiB (`-14.7` GiB)
- `seq 4k, batch 1`: `2,673.9` → `4,276.6` tok/s/GPU (`1.599×`), VRAM `66.7` → `63.1` GiB
- `seq 4k, batch 5`: `2,891.7` → `5,146.1` tok/s/GPU (`1.780×`), VRAM `136.6` → `118.3` GiB (`-18.3` GiB)
- `seq 8k, batch 1`: `2,732.7` → `4,411.1` tok/s/GPU (`1.614×`), VRAM `84.2` → `76.9` GiB
- `seq 8k, batch 2`: `2,804.6` → `4,630.1` tok/s/GPU (`1.651×`), VRAM `119.2` → `104.5` GiB (`-14.7` GiB)
- `seq 16k, batch 1`: `2,605.3` → `4,028.0` tok/s/GPU (`1.546×`), VRAM `119.2` → `104.5` GiB (`-14.7` GiB)
- `seq 32k, batch 1`: OOM on both base and head.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x16
```

Requires 1 GPU (measured on 1× NVIDIA H200 141 GiB inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`); one `measure` point takes ~4 minutes (full 12-point 3-repeat `compare.py run` takes ~2h55m).

## What it builds on

Nothing beyond Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and PyTorch / Triton / FlexAttention bundled in the public Halo image.

## Limits

Measured on 1× H200 for `inkling2-mini-sft-lora-1gpu` (LoRA r16 with frozen bf16 experts). `seq 32k, batch 1` still exceeds 141 GiB on both base and head. Multi-GPU Inkling-2-Small/Large EP/FSDP2 rows were not benchmarked.

## Acknowledgment

- Rules read and accepted by: <!-- @mattmotoki, YYYY-MM-DD -->
