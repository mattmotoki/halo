"""Packed raw-text artifacts match the scalar tokenize, filter and pack path."""

import json
import logging
import os
from pathlib import Path
from threading import Event, Thread

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from datasets import Dataset, load_from_disk
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, PreTrainedTokenizerFast

from halo.data.collators.packing import DataCollatorWithPacking
from halo.data.preprocessed import preparation, raw_text, tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation
from scripts.benchmarks.reference.preparation import PACKED_COLUMNS, digest_rows

_WORDS = tuple(f"w{i}" for i in range(16))
_MAX_LENGTH = 16


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model"
    vocab = {word: i for i, word in enumerate(("<unk>", "<pad>", "<eos>", "doc", *_WORDS))}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>"
    )
    tokenizer.save_pretrained(path)
    GPT2Config(
        vocab_size=len(tokenizer),
        bos_token_id=None,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    ).save_pretrained(path)
    return path, tokenizer


def _write_source(path: Path, texts: list[str | None]) -> None:
    pq.write_table(pa.table({"id": range(len(texts)), "body": pa.array(texts, type=pa.string())}), path)


def _run_bake(
    source: Path, output: Path, config: PreprocessingConfig, monkeypatch, test_size: float | None = None
) -> None:
    cache = output.with_name(f"{output.name}-cache")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", cache)
    run_dataset_preparation(
        PrepareDatasetArguments(input=str(source), output=str(output), test_size=test_size), config
    )


def _bake_metadata(path: Path) -> dict:
    metadata = json.loads((path / "metadata.json").read_text())
    assert metadata.pop("created_at")
    return metadata


def _use_scalar_pipeline(monkeypatch) -> None:
    monkeypatch.setattr(preparation, "supports_fused_text_packing", lambda *_: False)
    monkeypatch.setattr(tokenization, "supports_raw_text_batches", lambda *_: False)


def _reject_map(*args, **kwargs):
    pytest.fail("The fused bake must bypass the unpacked tokenization stage, Dataset.map and Dataset.filter")


@pytest.mark.parametrize(
    ("num_proc", "test_size"), [(1, None), (2, None), (2, 0.25)], ids=["one-worker", "two-workers", "indexed-splits"]
)
def test_fused_bake_matches_scalar_artifact(tmp_path, monkeypatch, caplog, checkpoint, num_proc, test_size):
    model, tokenizer = checkpoint
    source = tmp_path / "raw.parquet"
    # Distinct document IDs inside each length tie make a changed batch boundary observable.
    documents = [
        " ".join([_WORDS[index >> shift & 15] for shift in (8, 4, 0)] + ["doc"] * (index % 23))
        for index in range(2403)
    ]
    documents[1999:2002] = [" \t ", "w1 <eos>", "é 酷 🚀 w2"]
    # More than one batch of rejects also shifts all later raw batches off the surviving-document boundaries.
    rejects = [None, ""] * 503
    _write_source(source, [*rejects, *documents[:999], "", *documents[999:]])
    config = PreprocessingConfig(
        model_name_or_path=str(model),
        mode="text",
        text_field="body",
        max_length=_MAX_LENGTH,
        pack_sequences=True,
        num_proc=num_proc,
    )

    stock, fused = tmp_path / "stock", tmp_path / "fused"
    caplog.set_level(logging.INFO, logger="halo.data.pipeline.rejected_rows")
    with monkeypatch.context() as scalar:
        _use_scalar_pipeline(scalar)
        _run_bake(source, stock, config, scalar, test_size)
    stock_rejections = [message for message in caplog.messages if message.startswith("Filtered out")]
    caplog.clear()
    tokenize_texts, pack_text = raw_text._tokenize_texts, raw_text.pack_text_bfd
    next_batch_started = Event()
    encoded = 0

    def record_encode(batch, *args, **kwargs):
        nonlocal encoded
        encoded += 1
        if encoded == 2:
            next_batch_started.set()
        return tokenize_texts(batch, *args, **kwargs)

    def verify_overlap(*args, **kwargs):
        if num_proc > 1:
            assert next_batch_started.wait(10)
        return pack_text(*args, **kwargs)

    with monkeypatch.context() as optimized:
        optimized.setenv("TOKENIZERS_PARALLELISM", "true")
        optimized.setattr(preparation, "tokenize_dataset", _reject_map)
        optimized.setattr(Dataset, "map", _reject_map)
        optimized.setattr(Dataset, "filter", _reject_map)
        optimized.setattr(raw_text, "_tokenize_texts", record_encode)
        optimized.setattr(raw_text, "pack_text_bfd", verify_overlap)
        stop = Event()
        background = Thread(target=stop.wait)
        background.start()
        try:
            _run_bake(source, fused, config, optimized, test_size)
        finally:
            stop.set()
            background.join()
        assert os.environ["TOKENIZERS_PARALLELISM"] == "true"

    assert [message for message in caplog.messages if message.startswith("Filtered out")] == stock_rejections
    if test_size is None:
        assert stock_rejections == [
            "Filtered out 1007/3410 examples (29.5%) rejected during tokenization of 'train' (rows over max_length=16)"
        ]
    else:
        assert len(stock_rejections) == 2

    expected_splits, actual_splits = load_from_disk(stock), load_from_disk(fused)
    assert set(actual_splits) == set(expected_splits) == ({"train", "test"} if test_size else {"train"})
    for split, expected in expected_splits.items():
        actual = actual_splits[split]
        assert actual.column_names == expected.column_names == list(PACKED_COLUMNS)
        assert actual.features == expected.features
        assert actual.data.schema.equals(expected.data.schema, check_metadata=True)
        assert actual[:] == expected[:]
        digest = digest_rows(actual, PACKED_COLUMNS)
        assert digest == digest_rows(expected, PACKED_COLUMNS)
        assert len(digest["batch_digests"]["0"]) > 1
    assert _bake_metadata(fused) == _bake_metadata(stock)

    # Check both the flattened varlen batch and the padded rows used by pipeline parallelism.
    expected, actual = expected_splits["train"], actual_splits["train"]
    row_indices = [0, len(expected) - 2, len(expected) - 1]
    assert any(len(expected[i]["seq_lengths"]) > 1 for i in row_indices)
    for flatten in (True, False):
        collator = DataCollatorWithPacking(tokenizer, return_seq_idx=True, emit_varlen_always=flatten)
        collator.flatten_to_single_row = flatten
        stock_batch = collator([expected[i] for i in row_indices])
        fused_batch = collator([actual[i] for i in row_indices])
        torch.testing.assert_close(fused_batch, stock_batch, rtol=0, atol=0)


def test_fused_bake_all_rejected_reports_the_stock_error(tmp_path, monkeypatch, checkpoint):
    model, _ = checkpoint
    source = tmp_path / "empty.parquet"
    _write_source(source, [None, ""] * 510)
    config = PreprocessingConfig(
        model_name_or_path=str(model),
        mode="text",
        text_field="body",
        max_length=_MAX_LENGTH,
        pack_sequences=True,
        num_proc=2,
    )
    stock, fused = tmp_path / "stock", tmp_path / "fused"
    with monkeypatch.context() as scalar:
        _use_scalar_pipeline(scalar)
        with pytest.raises(ValueError, match="Every example in the 'train' split was dropped") as stock_error:
            _run_bake(source, stock, config, scalar)
    with monkeypatch.context() as optimized:
        optimized.setattr(preparation, "tokenize_dataset", _reject_map)
        with pytest.raises(ValueError, match="1020 → 0") as fused_error:
            _run_bake(source, fused, config, optimized)

    assert str(fused_error.value) == str(stock_error.value)
    assert not stock.exists()
    assert not fused.exists()


def test_bake_without_eos_checks_rejections_after_encoding(tmp_path, monkeypatch, caplog, checkpoint):
    model, tokenizer = checkpoint
    source, output = tmp_path / "raw.parquet", tmp_path / "packed"
    _write_source(source, ["", None, " \t ", "w1 w2", "w3"])
    config = PreprocessingConfig(
        model_name_or_path=str(model),
        mode="text",
        text_field="body",
        max_length=_MAX_LENGTH,
        pack_sequences=True,
        num_proc=1,
        append_eos=False,
    )

    def reject_fusion(*args, **kwargs):
        pytest.fail("A nonempty string can tokenize to zero IDs when EOS is disabled")

    monkeypatch.setattr(preparation, "tokenize_and_pack_text_dataset", reject_fusion)
    _run_bake(source, output, config, monkeypatch)

    assert any(message.startswith("Filtered out 3/5 examples") for message in caplog.messages)
    assert load_from_disk(output)["train"][:] == {
        "input_ids": [tokenizer.convert_tokens_to_ids(["w1", "w2", "w3"])],
        "seq_lengths": [[2, 1]],
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
