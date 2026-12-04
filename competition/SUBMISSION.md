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

Halo's offline raw-text dataset preparation (`scripts/before_training/prepare_dataset.py`) spent most of its wall-clock time in Hugging Face Datasets' per-worker Arrow serialization, Python-side batch loops, and non-overlapped packing. We implemented two complementary CPU execution paths (`halo/data/preprocessed/raw_text.py`, `tokenization.py`, `text_packing.py`, `preparation.py`):

1. **Multi-worker Linux `fork` pool (`num_proc > 1`):** Copy-on-write tokenizer and Arrow input sharing across forked workers, a dynamic work-stealing batch queue, bitmap-accelerated Best-Fit Decreasing (BFD) packing, and direct piped Arrow IPC shard writing without redundant Python serialization round-trips.
2. **In-process Rayon fallback (`num_proc == 1` or non-Linux):** Batched Rust Rayon tokenization overlapped with bitmap BFD packing in-process.

Output batches are bit-exact with base (`batch_digests ok` on every 256-row block) while staying within the pinned 16-CPU budget (`0.71/0.72` CPU-s/core-s by both process tree and cgroup on the H200 host).

## Result

**Primary verification (`competition/artifacts/qwen3-4b-data-processing-cpu16-result.json`)** — measured on an HF H200 host (`Intel Xeon Platinum 8488C`, `CPUs 0–15`, cold launches, 1 warm-up + 3 interleaved repeats per side, `HuggingFaceFW/fineweb-edu` `sample-10BT` 100k rows, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`):

- **`qwen3-4b-data-processing-cpu16`:** `3,303.4` → **`6,752.2` rows/s** (**`2.044×` / `+104.4%`**, all 4 checks OK: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`; launch median `46.2 s → 30.8 s`, cgroup CPU share `0.71/0.72`).
- **Cold single-point `compare.py measure` (empty HF cache & scratch):** `71.56 s` (`1.19 min`), `6,854.5 rows/s`, `batch_digests_sha256: 67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee`.

**Cross-family verification on Modal 16-CPU containers (`competition/artifacts/modal_opt_cpu_wave3*.txt`)** — 9 of 16 total CPU reference rows in `rows.yaml` (all **8 of 8** `data-processing` rows across all 8 Halo model families: **`2.138×` / `2.14×` geomean**, plus **1 of 8** `tokenization` rows: `2.078×`; **`2.132×` / `2.13×` geomean across all 9 measured rows**):

- `qwen3-4b-data-processing-cpu16`: `3,476.9` → `7,238.5` rows/s (`2.082×`)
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

Runs on 16 pinned CPUs (no GPU required; verified inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an HF H200 host with Intel Xeon Platinum 8488C CPUs and on Modal 16-CPU containers). Cold single-point `measure` from an empty HF cache and scratch directory takes `71.6 s` (~`1.2` min; `run.minutes: 2`).

## What it builds on

Nothing beyond Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and PyArrow / Hugging Face `tokenizers` bundled in the public Halo image.

## Limits

Applies to offline raw-text tokenization and packed dataset preparation (`prepare_dataset.py`) on Linux multi-core CPUs. The `fork` worker path relies on Linux copy-on-write and retains the parent process's resident memory footprint across workers until shard completion; non-Linux and single-process runs fall back cleanly to the in-process Rayon path. Does not modify GPU training step kernels or multimodal preprocessing.

## Acknowledgment

- Rules read and accepted by: <!-- @mattmotoki, YYYY-MM-DD -->
