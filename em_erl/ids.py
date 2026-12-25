"""Exact segment-id arithmetic.

Segment ids reach 2**60. NumPy promotes uint64 with int64 to float64, which
merges neighbouring ids above 2**53, and ``astype`` to a narrower type wraps an
id onto another one. These helpers do neither.
"""

import numpy as np

MAX_ID = 2**64 - 1


def as_ids(ids):
    """``ids`` as an integer array of the same shape, without passing through float64.

    Pass the caller's raw argument: ``np.asarray([1, 2**63 + 1])`` already rounds.
    Empty input of any dtype is an empty id array; booleans become uint8.
    """
    arr = np.asarray(ids)
    if arr.size == 0:
        return arr if arr.dtype.kind in "iu" else np.zeros(arr.shape, dtype=np.uint64)
    if arr.dtype.kind == "b":
        return arr.astype(np.uint8)
    if arr.dtype.kind in "iu":
        return arr
    # A list mixing small and >= 2**63 ids arrives here as float64 or object.
    items = arr if arr.dtype.kind == "O" else np.asarray(ids, dtype=object)
    if not all(isinstance(i, (int, np.integer, np.bool_)) for i in items.reshape(-1)):
        raise TypeError(f"segment ids must be integers, got {arr.dtype}")
    exact = [int(i) for i in items.reshape(-1)]
    dtype = np.int64 if min(exact) < 0 else np.uint64
    return np.array(exact, dtype=dtype).reshape(items.shape)


def _id_dtype(dtype):
    dtype = np.dtype(dtype)
    return np.dtype(np.uint8) if dtype.kind == "b" else dtype


def cast_ids(ids, dtype):
    """``ids`` as ``dtype``; ids that ``dtype`` cannot hold are dropped, not wrapped."""
    ids, dtype = as_ids(ids).reshape(-1), _id_dtype(dtype)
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
    values = as_ids(values)
    return lookup_ids(values, np.unique(cast_ids(ids, values.dtype)))


def common_id_dtype(dtypes):
    """Integer dtype that holds non-negative ids of all ``dtypes``."""
    dtype = np.result_type(*[_id_dtype(d) for d in dtypes])
    return np.dtype(np.uint64) if dtype.kind == "f" else dtype


def offset_ids(ids, offset):
    """``ids + offset`` as uint64 for non-zero ids; background 0 stays 0.

    Raises ``ValueError`` if a shifted id is not in ``1 .. 2**64 - 1``.
    """
    ids = as_ids(ids)
    offset = int(offset)
    if offset == 0:
        return ids
    used = ids != 0
    out = ids.astype(np.uint64)
    if not np.any(used):
        return out
    lo, hi = int(ids[used].min()), int(ids.max())
    for value in (lo, hi):
        if value < 0 or not 0 < value + offset <= MAX_ID:
            raise ValueError(f"segment id {value} with offset {offset} is not a valid id")
    if offset > 0:
        out[used] += np.uint64(offset)
    else:
        out[used] -= np.uint64(-offset)
    return out
