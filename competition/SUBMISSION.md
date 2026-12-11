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

Halo's offline raw-text dataset preparation (`scripts/before_training/prepare_dataset.py`) spent most of its wall-clock time in Hugging Face Datasets' per-worker Arrow serialization, Python-side batch loops, and non-overlapped packing. We implemented three CPU execution modes (`halo/data/preprocessed/raw_text.py`, `tokenization.py`, `text_packing.py`, `preparation.py`):

1. **Multi-worker Linux `fork` pool (`num_proc > 1` with `fork`):** Copy-on-write tokenizer and input sharing across forked workers, a dynamic work-stealing batch queue, bitmap-accelerated Best-Fit Decreasing (BFD) packing, and Arrow IPC buffers streamed over pipes back to the parent process, which retains the decoded batches in RAM, concatenates them into an `InMemoryTable`, and saves the dataset to disk.
2. **Multi-worker non-Linux / non-fork fallback (`num_proc > 1`):** In-process Rust Rayon batched tokenization overlapped with bitmap BFD packing.
3. **Single-worker mode (`num_proc == 1`):** Serial batch tokenization with tokenizer parallelism disabled, followed by bitmap BFD packing.

Output batches are bit-exact with base (`batch_digests ok` on every repeat) while staying within the pinned 16-CPU budget (`0.72/0.74` CPU-s/core-s by both process tree and cgroup on the H200 host). An `os.register_at_fork` post-Rayon guard ensures any caller process that forks after Rayon initialization automatically stays serial instead of deadlocking (verified by a post-Rayon `os.fork()` regression case inside `test_fork_batch_workers_keep_row_order_and_join_even_after_a_crash` across 4 targeted CPU data-pipeline test modules).

## Result

**Primary verification (`competition/artifacts/qwen3-4b-data-processing-cpu16-result.json`, `qwen3-4b-data-processing-cpu16-cold-receipt.txt`)** — measured on an HF H200 host (`Intel Xeon Platinum 8581C`, `CPUs 0–15`, cold launches, 1 warm-up + 3 interleaved repeats per side, `HuggingFaceFW/fineweb-edu` `sample-10BT`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`):

- **`qwen3-4b-data-processing-cpu16`:** `3,494.1` → **`6,843.2` rows/s** (**`1.959×` / `+95.9%`**, all 4 checks OK: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`; launch median `43.4 s → 29.7 s`, cgroup CPU share `0.72/0.74`).
- **Cold single-point `compare.py measure` (empty HF cache & scratch):** `101.3 s` total wall (`29.3 s` launch, `7,045.2 rows/s`), `batch_digests_sha256: 67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee`; `52 passed, 28 subtests passed` in `52.85 s` inside `halo:hopper-1.3.0`.

**Cross-family verification on Modal 16-CPU containers (`competition/artifacts/modal_opt_cpu_wave3*.txt`)** — 9 of 16 total CPU reference rows in `rows.yaml` (captured on Wave 3 prior to the no-op-on-normal-runs caller-fork guard), all passing all 4 checks (`batch_digests ok`):

- All **8 of 8** `data-processing` rows across all 8 Halo model families: **`1.923×` to `2.470×`**, **`2.138×` (`2.14×`) geomean** (`qwen3-4b-data-processing-cpu16`: `3,476.9` → `7,238.5` rows/s, `2.082×`).
- **1 of 8** `tokenization` rows (`qwen3-4b-tokenization-cpu16`): **`2.078×`**.
- **All 9 measured CPU rows combined:** **`2.132×` (`2.13×`) geomean** (per-family breakdowns in `competition/artifacts/modal_opt_cpu_wave3*.txt`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Runs on 16 pinned CPUs (no GPU required; verified inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an HF H200 host with Intel Xeon Platinum 8581C CPUs and on Modal 16-CPU containers). Cold single-point `measure` from an empty HF cache and scratch directory takes `101.3 s` (`run.minutes: 2`).

## What it builds on

Nothing beyond Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and PyArrow / Hugging Face `tokenizers` bundled in the public Halo image.

## Limits

Applies to offline raw-text tokenization and packed dataset preparation (`prepare_dataset.py`) on multi-core CPUs. The `fork` worker path relies on Linux copy-on-write for the input table, and the parent process holds all decoded Arrow output batches in RAM before concatenating them into an `InMemoryTable` and saving to disk, so peak parent RAM scales with the complete output dataset size. Multi-worker non-Linux/non-fork runs fall back to overlapped in-process Rayon tokenization and BFD packing; single-worker (`num_proc == 1`) runs serially with tokenizer parallelism disabled. Does not modify GPU training step kernels or multimodal preprocessing.

## Acknowledgment

- Rules read and accepted by: <!-- @mattmotoki, YYYY-MM-DD -->
