"""In-process batches for offline raw-text tokenization and BFD packing."""

import functools
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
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
    texts: list[str], tokenizer: PreTrainedTokenizer, eos_id: int | None, max_length: int | None
) -> list[list[int]]:
    rows = []
    for encoding in tokenizer.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False):
        ids = encoding.ids
        tokenizer._eventual_warn_about_too_long_sequence(ids, None, True)
        ids = finalize_text_input_ids(ids, eos_id, max_length)
        if ids:
            rows.append(ids)
    return rows


def _tokenized_table(rows: list[list[int]]) -> pa.Table:
    ids = pa.array(rows, type=pa.list_(pa.int32()))
    ones = pa.array(np.ones(len(ids.values), dtype=np.int8))
    return pa.table({"input_ids": ids, "attention_mask": pa.ListArray.from_arrays(ids.offsets, ones)})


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
    text = _accepted_text(dataset, config.text_field)
    batches = (batch.column(0).to_pylist() for batch in text.with_format("arrow").iter(batch_size=PACK_BATCH_ROWS))
    eos_id = tokenizer.eos_token_id if config.append_eos else None
    max_length = None if config.pack_sequences else config.max_length
    encode = functools.partial(_tokenize_texts, tokenizer=tokenizer, eos_id=eos_id, max_length=max_length)
    build_table = functools.partial(pack_text_bfd, seq_length=config.max_length) if pack else _tokenized_table
    workers = resolve_map_num_proc(config.num_proc)
    if len(text):
        with _encoding_lock, env_pinned("TOKENIZERS_PARALLELISM", "true" if workers > 1 else "false"):
            # Rayon reads its global pool size only on first use.
            rayon_threads = os.environ.get("RAYON_NUM_THREADS", str(workers))
            with env_pinned("RAYON_NUM_THREADS", rayon_threads):
                backend = tokenizer.backend_tokenizer
                backend.no_padding()
                backend.no_truncation()
                backend.encode_special_tokens = tokenizer.split_special_tokens
                tables = _build_text_tables(batches, encode, build_table, workers)
        table = pa.concat_tables(tables)
    else:
        table = pa.table({})
    info = None if pack else dataset.info.copy()
    if info is not None:
        info.features = None
    result = Dataset(
        InMemoryTable(table), info=info, split=None if pack else dataset.split, fingerprint=_table_fingerprint(table)
    )
    return result, len(text) if pack else len(result)
