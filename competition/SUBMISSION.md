# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: `modal`
- Team lead: `@mattmotoki`
- Branch of the public fork that holds the final code: `opt-cpu-bake`

## What changed and why

Halo's offline raw-text dataset preparation (`scripts/before_training/prepare_dataset.py`) spent most of its wall-clock time in Hugging Face Datasets' per-worker Arrow serialization, Python-side batch loops, and non-overlapped packing. We added a fused CPU raw-text preparation path (`halo/data/preprocessed/raw_text.py`, `tokenization.py`, `text_packing.py`, `preparation.py`) that uses a Linux `fork` worker pool with copy-on-write tokenizer sharing, a dynamic work-stealing batch queue, in-process Rust Rayon tokenization overlapped with bitmap-accelerated Best-Fit Decreasing (BFD) packing, and direct piped Arrow IPC shard writing. Output batches are bit-exact with base (`batch_digests ok` on every 256-row block) while staying within the pinned 16-CPU budget (`0.68` CPU-s/core-s, identical to base).

## Result

Measured on Modal 16-CPU containers (`CPUs 0-15`, cold launches, 1 warm-up + 3 interleaved repeats per side, `HuggingFaceFW/fineweb-edu` `sample-10BT` 100k rows, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`):

- **Primary manifest row (`qwen3-4b-data-processing-cpu16`):** `3,476.9` → **`7,238.5` rows/s** (**`2.082×` / `+108.2%`**, all 4 checks OK: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Universal cross-family verification (all 9/9 official 16-CPU rows PASS, `2.14×` geomean):**
  - `qwen3-4b-tokenization-cpu16`: `3,723,341.3` → `7,738,689.5` text-tokens/s (`2.078×`)
  - `gpt-oss-20b-data-processing-cpu16`: `4,072.7` → `8,293.2` rows/s (`2.036×`)
  - `inkling2-small-data-processing-cpu16`: `3,885.0` → `8,184.6` rows/s (`2.107×`)
  - `gemma4-26b-a4b-data-processing-cpu16`: `2,198.5` → `5,430.1` rows/s (`2.470×`)
  - `mistral-small-4-data-processing-cpu16`: `2,818.6` → `5,419.2` rows/s (`1.923×`)
  - `nemotron-3.5-lightning-data-processing-cpu16`: `2,776.4` → `6,390.6` rows/s (`2.302×`)
  - `muse-glimmer-30b-data-processing-cpu16`: `2,844.3` → `5,988.4` rows/s (`2.105×`)
  - `muse-spark-open-data-processing-cpu16`: `2,950.9` → `6,276.3` rows/s (`2.127×`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

CPU-only (16 pinned CPUs, no GPU required; measured on Modal 16-CPU containers inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`); one `measure` launch takes ~2 minutes (~5–6 minutes for a full 3-repeat `compare.py run`).

## What it builds on

Nothing beyond Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and PyArrow / Hugging Face `tokenizers` bundled in the public Halo image.

## Limits

Applies to offline raw-text tokenization and packed dataset preparation (`prepare_dataset.py`) on Linux multi-core CPUs using `fork`; non-Linux hosts fall back cleanly to the standard path. Does not modify GPU training step kernels or multimodal preprocessing.

## Acknowledgment

- Rules read and accepted by: <!-- @mattmotoki, YYYY-MM-DD -->
