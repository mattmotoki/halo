"""Compare the raw-text bitmap packer with TRL's segment-tree packer."""

import random

import pyarrow as pa
import pytest
from trl.data_utils import _pack_bfd

from halo.data.preprocessed.text_packing import pack_text_bfd


def _stock_pack(rows, seq_length):
    table = pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))})
    return _pack_bfd(table, seq_length, on_seq_length_overflow="truncate")


@pytest.mark.parametrize("seq_length", [1, 2, 5, 8, 17, 31, 64, 97, 256, 4096])
def test_bitmap_matches_trl_with_ties_overflow_and_exact_fits(seq_length):
    rng = random.Random(seq_length)
    half = max(1, seq_length // 2)
    large = max(1, seq_length * 3 // 5)
    small = max(1, seq_length // 5)
    cases = [
        [seq_length, seq_length + 1, 0, 2 * seq_length],
        [max(1, seq_length - i) for i in range(4)] * 4,
        [large] * 12 + [small] * 24,
        [half] * 30,
        [large] * 31 + [max(1, seq_length - large)] * 31,
    ]
    cases.extend([rng.randrange(2 * seq_length + 1) for _ in range(rng.randrange(2, 161))] + [1] for _ in range(75))
    for lengths in cases:
        # Distinct IDs reveal changes to ties and the output order of bins.
        rows = [[index] * length for index, length in enumerate(lengths)]
        expected = _stock_pack(rows, seq_length)
        actual = pack_text_bfd(rows, seq_length)
        assert actual.equals(expected, check_metadata=True)
        assert [len(row) for row in rows] == lengths


@pytest.mark.parametrize("rows", [[], [[], []]])
def test_bitmap_matches_trl_when_every_document_is_empty(rows):
    with pytest.raises(pa.ArrowNotImplementedError) as expected:
        _stock_pack(rows, 8)
    with pytest.raises(type(expected.value)) as actual:
        pack_text_bfd(rows, 8)
    assert str(actual.value) == str(expected.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
