"""Exact segment-id arithmetic.

Segment ids reach 2**60. NumPy promotes uint64 with int64 to float64, which
merges neighbouring ids above 2**53, and ``astype`` to a narrower type wraps an
id onto another one. These helpers do neither.
"""

import numpy as np


def cast_ids(ids, dtype):
    """``ids`` as ``dtype``; ids that ``dtype`` cannot hold are dropped, not wrapped."""
    ids = np.asarray(ids).reshape(-1)
    have, want = np.iinfo(ids.dtype), np.iinfo(dtype)
    # Compare within ids.dtype; mixed 64-bit comparisons go through float64 in NumPy 1.
    if have.min < want.min:
        ids = ids[ids >= ids.dtype.type(want.min)]
    if have.max > want.max:
        ids = ids[ids <= ids.dtype.type(want.max)]
    return ids.astype(dtype, copy=False)


def lookup_ids(values, sorted_ids):
    """Membership of ``values`` in ``sorted_ids`` (sorted, same dtype)."""
    if sorted_ids.size == 0:
        return np.zeros(values.shape, dtype=bool)
    pos = np.minimum(np.searchsorted(sorted_ids, values), sorted_ids.size - 1)
    return sorted_ids[pos] == values


def isin_ids(values, ids):
    """``np.isin`` for integer ids of any two dtypes, without float64 promotion."""
    values = np.asarray(values)
    return lookup_ids(values, np.unique(cast_ids(ids, values.dtype)))


def common_id_dtype(dtypes):
    """Integer dtype that holds non-negative ids of all ``dtypes``."""
    dtype = np.result_type(*dtypes)
    return np.dtype(np.uint64) if dtype.kind == "f" else dtype


def offset_ids(ids, offset):
    """``ids + offset`` for non-zero ids; background 0 stays 0. Widens to 64 bits."""
    ids = np.asarray(ids)
    offset = int(offset)
    if offset == 0:
        return ids
    if offset < 0:
        out = ids.astype(np.int64)
        out[out != 0] += offset
        return out
    out = ids.astype(np.uint64)
    out[out != 0] += np.uint64(offset)
    return out
