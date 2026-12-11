#!/usr/bin/env python
"""Offline fast-tokenizer batches preserve the scalar raw-text contract."""

import os
import signal
import subprocess
import sys
from multiprocessing import active_children
from threading import Event, Thread, current_thread, main_thread
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, Features, Json, List, Value
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import raw_text
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset
from halo.data.preprocessed.raw_text import supports_batched_text_tokenization
from halo.data.preprocessed.tokenization import tokenize_and_pack_text_dataset, tokenize_dataset
from scripts.benchmarks.reference.preparation import PACKED_COLUMNS, digest_rows
from tests.common.repo import REPO_ROOT

_VOCAB = {
    token: index for index, token in enumerate(("<unk>", "<eos>", "<extra>", "<bos>", "a", "b", "café", "東京", "🚀"))
}
_COLUMNS = ("input_ids", "attention_mask")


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
    config = _config(pack_sequences=pack_sequences, append_eos=append_eos, num_proc=1)
    tokenizer = _fast_tokenizer(has_eos=has_eos)
    assert supports_batched_text_tokenization(tokenizer)
    texts = ["", None, " \t\n", "café 東京 🚀", "a<extra>b", "a <eos>", "a b a b a b"]

    expected = _scalar_rows(_fast_tokenizer(has_eos=has_eos), config, texts)
    result = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)
    assert list(result) == [row for row in expected if is_valid_example(row)]
    eos = [_VOCAB["<eos>"]] if append_eos and has_eos else []
    assert result[-3]["input_ids"] == (
        [_VOCAB["a"], _VOCAB["<extra>"], _VOCAB["b"]][: 2 if eos and not pack_sequences else 3] + eos
    )
    assert result[-2]["input_ids"] == [_VOCAB["a"], _VOCAB["<eos>"]] + eos
    assert len(result[-1]["input_ids"]) == (6 + len(eos) if pack_sequences else config.max_length)


@pytest.mark.parametrize("source_has_input_ids", [False, True])
def test_tokenization_respects_the_tokenizers_split_special_tokens_setting(source_has_input_ids):
    tokenizer = _fast_tokenizer()
    config = _config(num_proc=1)
    source, features = {"text": ["a<extra>b"]}, Features({"text": Value("string")})
    if source_has_input_ids:
        source["input_ids"] = [[0]]
        features["input_ids"] = List(Value("int64"))
    dataset = Dataset.from_dict(source, features=features)
    first = tokenize_dataset(dataset, tokenizer, config)
    tokenizer.split_special_tokens = True
    second = tokenize_dataset(dataset, tokenizer, config)
    assert first[0]["input_ids"] == [_VOCAB["a"], _VOCAB["<extra>"], _VOCAB["<eos>"]]
    assert second[0]["input_ids"] == [_VOCAB["<unk>"], _VOCAB["<eos>"]]
    assert first._fingerprint != second._fingerprint


@pytest.mark.parametrize("num_proc", [1, 3])
@pytest.mark.parametrize("pack_sequences", [False, True])
def test_batched_tokenization_preserves_indexed_rows(monkeypatch, num_proc, pack_sequences):
    config = _config(text_field="body", num_proc=num_proc, append_eos=False, pack_sequences=pack_sequences)
    texts = ["", None, "café 東京 🚀", "a <eos>", "a b a b", " \t ", "a<extra>b", "b"]
    logical_order = [4, 2, 7, 0, 2, 6, 5, 1, 3] * 250
    dataset = Dataset.from_dict({"body": texts, "labels": list(range(len(texts)))}).select(logical_order)
    expected = _scalar_rows(_fast_tokenizer(), config, [texts[i] for i in logical_order])
    expected = Dataset.from_list([row for row in expected if is_valid_example(row)])
    tokenize_texts = raw_text._tokenize_texts
    threads = set()
    rayon_threads = "2" if pack_sequences else None
    parallelism = "false" if num_proc > 1 else "true"

    def record_encode(batch, *args, **kwargs):
        assert all(batch)
        assert os.environ["TOKENIZERS_PARALLELISM"] == ("false" if num_proc == 1 else "true")
        if num_proc > 1:
            assert os.environ["RAYON_NUM_THREADS"] == (rayon_threads or str(num_proc))
        threads.add(current_thread())
        return tokenize_texts(batch, *args, **kwargs)

    def reject_map(*args, **kwargs):
        pytest.fail("Raw text batches must bypass Dataset.map and Dataset.filter")

    monkeypatch.setattr(raw_text, "_tokenize_texts", record_encode)
    monkeypatch.setattr(Dataset, "map", reject_map)
    monkeypatch.setattr(Dataset, "filter", reject_map)
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", parallelism)
    if rayon_threads is None:
        monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("RAYON_NUM_THREADS", rayon_threads)
    stop = Event()
    background = Thread(target=stop.wait)
    background.start()
    try:
        result = tokenize_dataset(dataset, _fast_tokenizer(), config)
        assert not active_children()
    finally:
        stop.set()
        background.join()

    assert result.column_names == list(_COLUMNS)
    assert result.data.schema.types == [pa.list_(pa.int32()), pa.list_(pa.int8())]
    assert digest_rows(result, _COLUMNS) == digest_rows(expected, _COLUMNS)
    assert len(threads) == 1
    if num_proc == 1:
        assert threads == {main_thread()}
    else:
        assert all(thread is not main_thread() and not thread.is_alive() for thread in threads)
    assert os.environ["TOKENIZERS_PARALLELISM"] == parallelism
    assert os.environ.get("RAYON_NUM_THREADS") == rayon_threads


def _verify_fork_batch_processes(source, output):
    texts = ["", None, "a b a b", "café 東京 🚀", "b a", "a"]
    logical_order = [2, 2, 0] * 600 + [5, 1, 4, 3] * 800
    pq.write_table(pa.table({"text": texts}), source)
    dataset = load_input_dataset(PrepareDatasetArguments(input=source, output=output))["train"].select(logical_order)
    parent_pid = os.getpid()
    tokenize_texts = raw_text._tokenize_texts

    def require_child(batch, *args, **kwargs):
        assert os.getpid() != parent_pid
        assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
        return tokenize_texts(batch, *args, **kwargs)

    serial_digests = {}
    for pack in (True, False):
        tokenize = tokenize_and_pack_text_dataset if pack else tokenize_dataset
        columns = PACKED_COLUMNS if pack else _COLUMNS
        serial_tokenizer, fork_tokenizer = _fast_tokenizer(), _fast_tokenizer()
        serial_tokenizer.model_max_length = fork_tokenizer.model_max_length = 2
        expected = tokenize(dataset, serial_tokenizer, _config(pack_sequences=pack, num_proc=1), "train")
        with patch.object(raw_text, "_tokenize_texts", require_child):
            actual = tokenize(dataset, fork_tokenizer, _config(pack_sequences=pack, num_proc=8), "train")
        serial_digests[pack] = digest_rows(expected, columns)
        assert digest_rows(actual, columns) == serial_digests[pack]
        assert fork_tokenizer.deprecation_warnings == serial_tokenizer.deprecation_warnings
        assert not active_children()
        assert os.environ["TOKENIZERS_PARALLELISM"] == "true"

    empty_batch = Dataset.from_dict({"text": [" \t "] * PACK_BATCH_ROWS + ["b", "a"]})
    expected = tokenize_dataset(empty_batch, _fast_tokenizer(), _config(num_proc=1, append_eos=False))
    with patch.object(raw_text, "_tokenize_texts", require_child):
        actual = tokenize_dataset(empty_batch, _fast_tokenizer(), _config(num_proc=8, append_eos=False))
    assert actual[:] == expected[:]
    assert actual._fingerprint == expected._fingerprint
    assert not active_children()

    def crash_child(*args, **kwargs):
        assert os.getpid() != parent_pid
        os._exit(7)

    with patch.object(raw_text, "_tokenize_texts", crash_child):
        with pytest.raises(RuntimeError, match=r"Raw-text worker \d+ exited with code 7"):
            tokenize_dataset(dataset, _fast_tokenizer(), _config(num_proc=8))
    assert not active_children()
    assert os.environ["TOKENIZERS_PARALLELISM"] == "true"

    stop = Event()
    background = Thread(target=stop.wait)
    background.start()
    try:
        with patch.object(
            raw_text, "_build_forked_text_tables", side_effect=AssertionError("fork with a live thread")
        ):
            fallback = tokenize_dataset(dataset, _fast_tokenizer(), _config(num_proc=8))
        assert digest_rows(fallback, _COLUMNS) == serial_digests[False]
        assert not active_children()
    finally:
        stop.set()
        background.join()

    # A caller-forked child created after in-process Rayon ran in the parent must stay serial and never hang.
    small = Dataset.from_dict({"text": ["alpha beta", "gamma delta"] * 5})
    expected_small = tokenize_dataset(small, _fast_tokenizer(), _config(num_proc=1))
    child_pid = os.fork()
    if child_pid == 0:
        signal.alarm(10)
        try:
            child_result = tokenize_dataset(small, _fast_tokenizer(), _config(num_proc=2))
            os._exit(0 if child_result[:] == expected_small[:] else 2)
        except BaseException:
            os._exit(3)
    _, status = os.waitpid(child_pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0


@pytest.mark.skipif(sys.platform != "linux", reason="fork batch workers run on Linux")
def test_fork_batch_workers_keep_row_order_and_join_even_after_a_crash(tmp_path):
    environment = {
        **os.environ,
        "TOKENIZERS_PARALLELISM": "true",
        "TRANSFORMERS_VERBOSITY": "warning",
        "HF_DATASETS_CACHE": str(tmp_path / "cache"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from tests.cpu.data.test_batched_raw_text import _verify_fork_batch_processes\n"
            "_verify_fork_batch_processes(*sys.argv[1:])",
            str(tmp_path / "source.parquet"),
            str(tmp_path / "output"),
        ],
        env=environment,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    expected_warning = "Token indices sequence length is longer than the specified maximum sequence length"
    assert result.stderr.count(expected_warning) == 4, result.stderr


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


def test_offline_map_rejects_non_string_values_in_mixed_text():
    config = _config(num_proc=1)
    texts = [7, "a", None, {"a": "b"}, "", "b a"]
    dataset = Dataset.from_dict({"text": texts}, features=Features({"text": Json()}))
    result = tokenize_dataset(dataset, _fast_tokenizer(), config)
    expected = _scalar_rows(_fast_tokenizer(), config, texts)
    assert list(result) == [row for row in expected if is_valid_example(row)]


@pytest.mark.parametrize("columns", [{"text": ["", None, " "]}, {"unrelated": ["a", "b", "a"]}, {"text": [7, 8, 9]}])
def test_batched_tokenization_reports_entirely_rejected_splits(columns):
    dataset = Dataset.from_dict(columns)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped during tokenization"):
        tokenize_dataset(dataset, _fast_tokenizer(), _config(num_proc=1, append_eos=False))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
