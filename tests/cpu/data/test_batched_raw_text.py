#!/usr/bin/env python
"""Offline fast-tokenizer batches preserve the scalar raw-text contract."""

import os

import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import (
    build_text_batch_processor,
    supports_batched_text_tokenization,
    tokenize_dataset,
)

_VOCAB = {
    token: index for index, token in enumerate(("<unk>", "<eos>", "<extra>", "<bos>", "a", "b", "café", "東京", "🚀"))
}


class _ScalarTokenizer:
    eos_token_id = 1
    is_fast = False

    def __call__(self, text, **kwargs):
        assert isinstance(text, str)
        return {"input_ids": [_VOCAB[word] for word in text.split()]}


class _ScalarOnlyFastTokenizer(PreTrainedTokenizerFast):
    def __call__(self, text, **kwargs):
        assert isinstance(text, str)
        return super().__call__(text, **kwargs)


def _fast_tokenizer(*, has_eos=True, tokenizer_class=PreTrainedTokenizerFast):
    backend = Tokenizer(WordLevel(_VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.add_special_tokens(["<eos>", "<extra>", "<bos>"])
    backend.post_processor = TemplateProcessing(
        single="<bos> $A <eos>", special_tokens=[("<bos>", _VOCAB["<bos>"]), ("<eos>", _VOCAB["<eos>"])]
    )
    tokenizer = tokenizer_class(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>" if has_eos else None)
    tokenizer.backend_tokenizer.enable_padding(pad_id=0, pad_token="<unk>", length=8)
    tokenizer.backend_tokenizer.enable_truncation(max_length=1)
    return tokenizer


def _config(**kwargs):
    return PreprocessingConfig(model_name_or_path="test/raw-text", mode="text", max_length=3, **kwargs)


def _scalar_rows(tokenizer, config, texts):
    tokenize_row = build_text_row_processor(
        tokenizer, config.max_length, config.text_field, config.append_eos, truncate=not config.pack_sequences
    )
    return [tokenize_row({config.text_field: text}) for text in texts]


@pytest.fixture(autouse=True)
def _fresh_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))


@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize(("append_eos", "has_eos"), [(True, True), (False, True), (True, False)])
def test_batched_rows_match_scalar_rows(pack_sequences, append_eos, has_eos):
    config = _config(pack_sequences=pack_sequences, append_eos=append_eos)
    tokenizer = _fast_tokenizer(has_eos=has_eos)
    assert supports_batched_text_tokenization(tokenizer)
    texts = ["", None, 7, " \t\n", "café 東京 🚀", "a<extra>b", "a <eos>", "a b a b a b"]

    expect = _scalar_rows(_fast_tokenizer(has_eos=has_eos), config, texts)
    tokenize_batch = build_text_batch_processor(tokenizer, config)
    actual = tokenize_batch({"text": texts})
    assert actual == {column: [row[column] for row in expect] for column in ("input_ids", "attention_mask")}
    assert actual["input_ids"][:3] == [[0], [0], [0]]
    assert actual["attention_mask"][:3] == [[0], [0], [0]]
    eos = [_VOCAB["<eos>"]] if append_eos and has_eos else []
    assert actual["input_ids"][3] == eos
    assert actual["input_ids"][5] == (
        [_VOCAB["a"], _VOCAB["<extra>"], _VOCAB["b"]][: 2 if eos and not pack_sequences else 3] + eos
    )
    assert actual["input_ids"][6] == [_VOCAB["a"], _VOCAB["<eos>"]] + eos
    assert len(actual["input_ids"][-1]) == (6 + int(append_eos and has_eos) if pack_sequences else config.max_length)


def test_batched_rows_respect_the_tokenizers_split_special_tokens_setting():
    tokenizer = _fast_tokenizer()
    tokenizer.split_special_tokens = True
    config = _config()
    tokenize_batch = build_text_batch_processor(tokenizer, config)

    assert tokenize_batch({"text": ["a<extra>b"]}) == {
        "input_ids": [[_VOCAB["<unk>"], _VOCAB["<eos>"]]],
        "attention_mask": [[1, 1]],
    }


def test_batched_map_cache_tracks_split_special_tokens():
    tokenizer = _fast_tokenizer()
    config = _config(num_proc=1)
    dataset = Dataset.from_dict({"text": ["a<extra>b"]})
    first = tokenize_dataset(dataset, tokenizer, config)
    tokenizer.split_special_tokens = True
    second = tokenize_dataset(dataset, tokenizer, config)
    assert first[0]["input_ids"] == [_VOCAB["a"], _VOCAB["<extra>"], _VOCAB["<eos>"]]
    assert second[0]["input_ids"] == [_VOCAB["<unk>"], _VOCAB["<eos>"]]


def test_batched_map_preserves_worker_count_and_drops_any_all_rejected_shard(monkeypatch):
    config = _config(text_field="body", num_proc=3, append_eos=False)
    texts = [""] * 9 + [None, "café 東京 🚀", "a <eos>", "a b a b", "  ", "a<extra>b", "b", "a", "東京"]
    dataset = Dataset.from_dict({"body": texts, "labels": list(range(len(texts)))})
    expected = [row for row in _scalar_rows(_fast_tokenizer(), config, texts) if is_valid_example(row)]
    actual_map = Dataset.map
    batched_workers = []

    def record_map(self, function=None, **kwargs):
        if not kwargs.get("batched") or kwargs.get("desc") != "tokenizing train":
            return actual_map(self, function, **kwargs)
        batched_workers.append(kwargs["num_proc"])

        def check_worker(batch):
            assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
            return function(batch)

        return actual_map(self, check_worker, **kwargs)

    monkeypatch.setattr(Dataset, "map", record_map)
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    result = tokenize_dataset(dataset, _fast_tokenizer(), config)

    assert list(result) == expected
    assert set(result.column_names) == {"input_ids", "attention_mask"}
    assert batched_workers == [3]
    assert os.environ["TOKENIZERS_PARALLELISM"] == "true"


@pytest.mark.parametrize(
    "tokenizer_factory", [_ScalarTokenizer, lambda: _fast_tokenizer(tokenizer_class=_ScalarOnlyFastTokenizer)]
)
def test_offline_map_uses_scalar_call_for_tokenizers_without_batch_guarantee(tokenizer_factory):
    config = _config(num_proc=1)
    tokenizer = tokenizer_factory()
    assert not supports_batched_text_tokenization(tokenizer)
    texts = ["", "a", "a b a b"]

    result = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)

    assert list(result) == [row for row in _scalar_rows(tokenizer, config, texts) if is_valid_example(row)]


@pytest.mark.parametrize("columns", [{"text": ["", None, ""]}, {"unrelated": ["a", "b", "a"]}])
def test_batched_map_reports_entirely_rejected_splits(columns):
    dataset = Dataset.from_dict(columns)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped during tokenization"):
        tokenize_dataset(dataset, _fast_tokenizer(), _config(num_proc=1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
