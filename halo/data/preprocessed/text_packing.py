"""Best-fit decreasing packing for batches of raw-text token IDs."""

from collections import defaultdict, deque

import pyarrow as pa
from trl.data_utils import _pack_bfd

_IDS_TYPE = pa.list_(pa.int32())


def pack_text_bfd(input_ids: list[list[int]], seq_length: int) -> pa.Table:
    """Pack one batch in TRL's order, clipping each document to ``seq_length``."""
    packed_ids, seq_lengths = [], []
    bins_by_space = defaultdict(deque)
    # The sentinel at seq_length selects a new bin when no open bin fits.
    capacities = 1 << seq_length
    documents = sorted(input_ids, key=lambda row: min(len(row), seq_length), reverse=True)
    for row in documents:
        length = min(len(row), seq_length)
        if not length:
            continue
        fits = capacities >> length
        space = length + (fits & -fits).bit_length() - 1
        if space == seq_length:
            bin_id = len(packed_ids)
            packed_ids.append(row[:length])
            seq_lengths.append([length])
        else:
            bucket = bins_by_space[space]
            bin_id = bucket.popleft()
            if not bucket:
                capacities ^= 1 << space
            packed_ids[bin_id].extend(row)
            seq_lengths[bin_id].append(length)
        remaining = space - length
        if remaining:
            bins_by_space[remaining].append(bin_id)
            capacities |= 1 << remaining
    if not packed_ids:
        # Keep TRL's error for a batch with no tokens.
        return _pack_bfd(pa.table({"input_ids": pa.array(input_ids, type=_IDS_TYPE)}), seq_length)
    return pa.table(
        {"input_ids": pa.array(packed_ids, type=_IDS_TYPE), "seq_lengths": pa.array(seq_lengths, type=_IDS_TYPE)}
    )
