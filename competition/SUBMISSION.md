# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: `@mattmotoki`
- Branch of the public fork that holds the final code: `opt-inkling-glu`

## What changed and why

Inkling-2-Mini's looped-MoE text stack spent most of its SFT step time and activation memory in five unfused eager PyTorch patterns: soft-capped SwiGLU activations, cross-depth attention residuals, inter-loop message gates, depthwise short convolutions, and per-sequence FlexAttention with intermediate sink/transpose materializations. We implemented four dedicated Triton forward+backward kernels (`halo/kernels/fused_glu.py`, `halo/kernels/attention_residual.py`, `halo/kernels/message_gate.py`, `halo/kernels/short_conv.py`) and a batched FlexAttention path with zero-copy QKV layout and fused Triton sink-scale-transpose (`halo/kernels/attention_sink.py`, `halo/models/attention/inkling2_relative_flex.py`), wired cleanly in `halo/models/families/inkling2.py`. Switching the RMSNorm passes in `attention_residual.py` and `message_gate.py` from `tl.rsqrt` to `1.0 / tl.sqrt(...)` resolved a seq 1k, batch 1 loss-band failure so that all seven reference checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) pass across all nine feasible shapes (3 repeats/side, step-1 gradient medians ranged from `-3.27%` to `+2.27%` [rounded] of base). Modal 1× H200 containers ran iterative Wave 1–4 profiling and kernel ablations prior to the final official 12-point HF H200 verification.

## Result

Measured on 1× NVIDIA H200 (`143,771 MiB` / `~140.4 GiB`), `thinkingmachines/Inkling-2-Mini` (`inkling2-mini-sft-lora-1gpu`), 25 steps, 1 warm-up + 3 interleaved repeats per side, seed 42, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`:

- **Headline (geometric mean over 9 feasible points):** `2,439.1` → **`3,880.6` tokens/s/GPU** (**`1.591×` / `+59.1%`**, up to **`2.204×`** at `1024x16`, all 7 reference checks pass across all 9 feasible points, peak VRAM down up to **`18.37 GiB`**).
- `seq 1k, batch 1`: `1,163.9` → `1,308.4` tok/s/GPU, VRAM `53.6` → `52.7` GiB
- `seq 1k, batch 16`: `2,695.9` → `5,942.8` tok/s/GPU (`2.204×`), VRAM `119.2` → `104.5` GiB
- `seq 2k, batch 1`: `2,205.8` → `2,609.7` tok/s/GPU, VRAM `58.0` → `56.2` GiB
- `seq 2k, batch 8`: `2,858.8` → `5,432.2` tok/s/GPU, VRAM `119.2` → `104.5` GiB
- `seq 4k, batch 1`: `2,673.9` → `4,276.6` tok/s/GPU, VRAM `66.7` → `63.1` GiB
- `seq 4k, batch 5`: `2,891.7` → `5,146.1` tok/s/GPU, VRAM `136.64` → `118.27` GiB (`-18.37` GiB)
- `seq 8k, batch 1`: `2,732.7` → `4,411.1` tok/s/GPU, VRAM `84.2` → `76.9` GiB
- `seq 8k, batch 2`: `2,804.6` → `4,630.1` tok/s/GPU, VRAM `119.2` → `104.5` GiB
- `seq 16k, batch 1`: `2,605.3` → `4,028.0` tok/s/GPU, VRAM `119.2` → `104.5` GiB
- `seq 32k, batch 1`: OOM on both base and head.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x16
```

Requires 1 GPU (measured on 1× NVIDIA H200 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`). Cold single-point `compare.py measure --point 1024x16` from a fresh HF cache and scratch directory took `247.5 s` (~`4.1` min; `run.minutes: 5`, yielding `5,901.0` tok/s/GPU and `104.47` GiB peak VRAM); the full 12-point 3-repeat `compare.py run` took `10,489 s` (~`2h 55m`).

## What it builds on

Nothing beyond Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and PyTorch / Triton / FlexAttention bundled in the public Halo image.

## Limits

Measured on 1× H200 (`143,771 MiB` / `~140.4 GiB`) for `inkling2-mini-sft-lora-1gpu` (LoRA r16 with frozen dequantized bf16 experts). `seq 32k, batch 1` ran out of memory on both base and head on this H200. All five custom Triton autograd paths (`attention_residual.py`, `message_gate.py`, `short_conv.py`, `attention_sink.py`, and `fused_glu.py`) support first-order differentiation only (no double backward). Multi-GPU Inkling-2-Small/Large EP/FSDP2 rows were not benchmarked.

## Acknowledgment

- Rules read and accepted by: <!-- @mattmotoki, YYYY-MM-DD -->
