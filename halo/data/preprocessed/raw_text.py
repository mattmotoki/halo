"""Offline raw-text tokenization and BFD packing in ordered Arrow batches."""

import functools
import multiprocessing as mp
import os
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from multiprocessing.connection import Connection, wait
from multiprocessing.sharedctypes import Synchronized
from threading import Lock

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Value
from datasets.fingerprint import Hasher
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, resolve_map_num_proc
from halo.data.pipeline.text_rows import finalize_text_input_ids
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.text_packing import pack_text_bfd
from halo.env import env_pinned
from halo.runtime.ranks import get_global_world_size

_encoding_lock = Lock()
_rayon_used_pid: int | None = None
_forked_child = False


def _reset_after_fork_in_child() -> None:
    global _encoding_lock, _forked_child
    _encoding_lock = Lock()
    _forked_child = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork_in_child)


def _supports_fork() -> bool:
    # Native Arrow pools have fork handlers. The child keeps Rust tokenizer parallelism disabled.
    return (
        sys.platform == "linux"
        and "fork" in mp.get_all_start_methods()
        and _rayon_used_pid is None
        and not _forked_child
        and not mp.current_process().daemon
        and threading.current_thread() is threading.main_thread()
        and threading.active_count() == 1
    )


def supports_batched_text_tokenization(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether the tokenizer shares the fast backend's scalar and batch encoding path."""
    tokenizer_type = type(tokenizer)
    return (
        tokenizer_type.__module__.startswith("transformers.")
        and issubclass(tokenizer_type, PreTrainedTokenizerFast)
        and not hasattr(tokenizer, "_switch_to_input_mode")
        and all(
            getattr(getattr(tokenizer, method, None), "__func__", None) is getattr(PreTrainedTokenizerFast, method)
            for method in (
                "__call__",
                "_encode_plus",
                "_convert_encoding",
                "_get_padding_truncation_strategies",
                "set_truncation_and_padding",
            )
        )
    )


def supports_raw_text_batches(dataset: Dataset, tokenizer: PreTrainedTokenizer, config: PreprocessingConfig) -> bool:
    """Whether Arrow text and the default output features represent the scalar map."""
    text = dataset.features.get(config.text_field)
    return (
        config.mode == "text"
        and config.tokenizer_backend == "hf"
        and get_global_world_size() == 1
        and len(dataset) > 0
        and dataset.format["type"] is None
        and dataset.format["columns"] == dataset.column_names
        and isinstance(text, Value)
        and text.dtype in ("string", "large_string")
        # The scalar map can preserve source features for columns that it replaces.
        and not {"input_ids", "attention_mask"}.intersection(dataset.column_names)
        and supports_batched_text_tokenization(tokenizer)
        and max(tokenizer.backend_tokenizer.get_vocab().values(), default=0) < 2**31
    )


def _accepted_text(dataset: Dataset, field: str) -> Dataset:
    text = dataset.select_columns(field)
    valid = pc.not_equal(text.data.column(0), "")
    # Gather the bitmap in logical row order before selecting the surviving text.
    if text._indices is not None:
        valid = pc.take(valid, text._indices.column(0))
    accepted = pc.indices_nonzero(valid)
    return text if len(accepted) == len(text) else text.select(accepted.cast(pa.int64()).to_numpy())


def _tokenize_texts(
    texts: list[str],
    tokenizer: PreTrainedTokenizer,
    eos_id: int | None,
    max_length: int | None,
    *,
    long_sequences: list[int] | None = None,
) -> list[list[int]]:
    rows = []
    for encoding in tokenizer.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False):
        ids = encoding.ids
        if long_sequences is None:
            tokenizer._eventual_warn_about_too_long_sequence(ids, None, True)
        elif not long_sequences and len(ids) > tokenizer.model_max_length:
            long_sequences.append(len(ids))
        ids = finalize_text_input_ids(ids, eos_id, max_length)
        if ids:
            rows.append(ids)
    return rows


def _tokenized_table(rows: list[list[int]]) -> pa.Table:
    return pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})


def _with_attention_mask(table: pa.Table) -> pa.Table:
    masks = [
        pa.ListArray.from_arrays(ids.offsets, pa.array(np.ones(len(ids.values), dtype=np.int8)))
        for ids in table.column("input_ids").chunks
    ]
    return table.append_column("attention_mask", pa.chunked_array(masks, type=pa.list_(pa.int8())))


def _run_text_worker(
    sender: Connection,
    readers: tuple[Connection, ...],
    next_batch: Synchronized,
    text: Dataset,
    encode: Callable[..., list[list[int]]],
    build_table: Callable[[list[list[int]]], pa.Table],
) -> None:
    # Arrow resets its native pools at fork. The worker's Arrow kernels and uncompressed IPC run in series.
    for reader in readers:
        reader.close()
    column = text.data.column(0)
    indices = None if text._indices is None else text._indices.column(0)
    with sender:
        try:
            while True:
                with next_batch.get_lock():
                    batch = next_batch.value
                    next_batch.value += 1
                start = batch * PACK_BATCH_ROWS
                if start >= len(text):
                    return
                if indices is None:
                    texts = column.slice(start, PACK_BATCH_ROWS)
                else:
                    # Gather from the existing chunks so a batch never copies the physical text column.
                    positions = indices.slice(start, PACK_BATCH_ROWS).to_numpy()
                    texts = text.data.fast_gather(positions).column(0)
                long_sequences = []
                table = build_table(encode(texts.to_pylist(), long_sequences=long_sequences))
                with pa.BufferOutputStream() as sink:
                    with pa.ipc.new_stream(sink, table.schema) as writer:
                        # An empty RecordBatch keeps its chunk in the output fingerprint.
                        if table.num_rows:
                            writer.write_table(table)
                        else:
                            empty = [column.combine_chunks() for column in table.columns]
                            writer.write_batch(pa.RecordBatch.from_arrays(empty, schema=table.schema))
                    sender.send((batch, next(iter(long_sequences), None)))
                    sender.send_bytes(sink.getvalue())
        except Exception as exc:
            sender.send(exc)


def _build_forked_text_tables(
    text: Dataset,
    encode: Callable[..., list[list[int]]],
    build_table: Callable[[list[list[int]]], pa.Table],
    workers: int,
    num_batches: int,
) -> tuple[list[pa.Table], int | None]:
    context = mp.get_context("fork")
    next_batch = context.Value("q", 0)
    args = (next_batch, text, encode, build_table)
    active = {}
    tables = {}
    warnings = {}
    with ExitStack() as pipes, env_pinned("TOKENIZERS_PARALLELISM", "false"):
        try:
            for _ in range(min(workers, num_batches)):
                reader, sender = context.Pipe(duplex=False)
                pipes.enter_context(reader)
                with sender:
                    # Process args are inherited through fork. Only results cross the pipes.
                    process = context.Process(target=_run_text_worker, args=(sender, (*active, reader), *args))
                    active[reader] = process
                    process.start()
            while active:
                for reader in wait(active):
                    try:
                        result = reader.recv()
                    except EOFError:
                        process = active[reader]
                        process.join()
                        if process.exitcode != 0:
                            raise RuntimeError(
                                f"Raw-text worker {process.pid} exited with code {process.exitcode}"
                            ) from None
                        del active[reader]
                        process.close()
                        continue
                    if isinstance(result, Exception):
                        raise result
                    batch, warning = result
                    tables[batch] = pa.ipc.open_stream(reader.recv_bytes()).read_all()
                    if warning is not None:
                        warnings[batch] = warning
        finally:
            for process in active.values():
                if process.pid is not None and process.is_alive():
                    process.kill()
            for process in active.values():
                if process.pid is not None:
                    process.join()
                process.close()
    return [tables[batch] for batch in range(num_batches)], warnings[min(warnings)] if warnings else None


def _build_text_tables(
    batches: Iterator[list[str]],
    encode: Callable[[list[str]], list[list[int]]],
    build_table: Callable[[list[list[int]]], pa.Table],
    workers: int,
) -> list[pa.Table]:
    if workers <= 1:
        return [build_table(encode(batch)) for batch in batches]
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(encode, next(batches))
        tables = []
        for batch in batches:
            rows = pending.result()
            pending = executor.submit(encode, batch)
            tables.append(build_table(rows))
        tables.append(build_table(pending.result()))
    return tables


def _table_fingerprint(table: pa.Table) -> str:
    # Dataset's default fingerprint combines Arrow chunks and can overflow 32-bit list offsets.
    parts = [table.schema.serialize()]
    for column in table.columns:
        for chunk in column.chunks:
            for buffer in chunk.buffers():
                if buffer is not None:
                    parts.extend((buffer.size.to_bytes(8, "little"), buffer))
    return Hasher.hash_bytes(parts)


def build_raw_text_dataset(
    dataset: Dataset, tokenizer: PreTrainedTokenizer, config: PreprocessingConfig, *, pack: bool
) -> tuple[Dataset, int]:
    """Build in-memory Arrow chunks and return the number of accepted documents."""
    global _rayon_used_pid
    text = _accepted_text(dataset, config.text_field)
    num_batches = (len(text) + PACK_BATCH_ROWS - 1) // PACK_BATCH_ROWS
    eos_id = tokenizer.eos_token_id if config.append_eos else None
    max_length = None if config.pack_sequences else config.max_length
    encode = functools.partial(_tokenize_texts, tokenizer=tokenizer, eos_id=eos_id, max_length=max_length)
    build_table = functools.partial(pack_text_bfd, seq_length=config.max_length) if pack else _tokenized_table
    workers = resolve_map_num_proc(config.num_proc)
    if num_batches:
        with _encoding_lock:
            backend = tokenizer.backend_tokenizer
            backend.no_padding()
            backend.no_truncation()
            backend.encode_special_tokens = tokenizer.split_special_tokens
            warn = tokenizer._eventual_warn_about_too_long_sequence
            if (
                workers > 1
                and num_batches > 1
                and _supports_fork()
                and getattr(warn, "__func__", None) is PreTrainedTokenizerFast._eventual_warn_about_too_long_sequence
            ):
                tables, warning = _build_forked_text_tables(text, encode, build_table, workers, num_batches)
                if warning is not None:
                    # The Transformers warning reads only the length and updates the parent's tokenizer once.
                    warn(range(warning), None, True)
            else:
                batches = (
                    batch.column(0).to_pylist() for batch in text.with_format("arrow").iter(batch_size=PACK_BATCH_ROWS)
                )
                pid = os.getpid()
                forked_child = _forked_child or (_rayon_used_pid is not None and _rayon_used_pid != pid)
                caller_disabled = os.environ.get("TOKENIZERS_PARALLELISM", "").strip().lower() in (
                    "0",
                    "false",
                    "no",
                    "off",
                )
                use_rayon = workers > 1 and not forked_child and not caller_disabled
                if use_rayon:
                    _rayon_used_pid = pid
                # Rayon reads its global pool size only on first use; any forked child must stay serial.
                rayon_threads = os.environ.get("RAYON_NUM_THREADS", str(workers))
                with (
                    env_pinned("TOKENIZERS_PARALLELISM", "true" if use_rayon else "false"),
                    env_pinned("RAYON_NUM_THREADS", rayon_threads),
                ):
                    tables = _build_text_tables(batches, encode, build_table, workers if use_rayon else 1)
        table = pa.concat_tables(tables)
        if not pack:
            table = _with_attention_mask(table)
    else:
        table = pa.table({})
    info = None if pack else dataset.info.copy()
    if info is not None:
        info.features = None
    result = Dataset(
        InMemoryTable(table), info=info, split=None if pack else dataset.split, fingerprint=_table_fingerprint(table)
    )
    return result, len(text) if pack else len(result)
