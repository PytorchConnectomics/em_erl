"""False merges detected by distance from the ground-truth skeletons.

A predicted segment that follows a GT neurite stays within about one neurite
radius of that neurite's skeleton. Voxels of the segment that lie farther than
``distance`` (physical units, e.g. nm) from every GT skeleton belong to some
object the GT does not annotate. This catches false merges with unannotated
neurites, which sparse skeleton GT cannot see on its own.

The voxels counted per segment feed ``compute_erl_score(far_segment_counts=...)``
and are judged exactly like no-merge mask voxels: a segment with more than
``merge_threshold`` far voxels is a false merge, and every GT skeleton that
overlaps it by at least ``merge_threshold`` nodes loses the edges on it.

Distances are exact (point-to-densified-skeleton, Euclidean in physical units):
a coarse block test settles blocks that are wholly near or wholly far, and the
remaining voxels are queried one by one.
"""

from __future__ import annotations

import numpy as np

from .io import read_h5, write_h5


def densify_skeleton_points(graph, spacing, coord_resolution=None):
    """Return GT skeleton points (zyx, physical units) with edges sampled densely.

    :param graph: ``ERLGraph``.
    :param spacing: maximum gap between consecutive points along an edge, in
        physical units. Distances computed from these points overestimate the
        distance to the skeleton polyline by at most ``spacing / 2``.
    :param coord_resolution: zyx scale converting ``graph.node_coords_zyx`` to
        physical units. ``None`` when the coordinates are already physical
        (graphs saved by ``skel_to_graph.py`` with a resolution).
    """
    spacing = float(spacing)
    if spacing <= 0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    coords = np.asarray(graph.node_coords_zyx, dtype=np.float64)
    if coord_resolution is not None:
        coords = coords * np.asarray(coord_resolution, dtype=np.float64).reshape(1, 3)
    if graph.num_edges == 0:
        return coords

    u = np.asarray(graph.edge_u, dtype=np.int64)
    v = np.asarray(graph.edge_v, dtype=np.int64)
    delta = coords[v] - coords[u]
    steps = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1) / spacing)).astype(np.int64)
    interior = steps - 1
    total = int(interior.sum())
    if total == 0:
        return coords

    edge = np.repeat(np.arange(len(u), dtype=np.int64), interior)
    start = np.repeat(np.cumsum(interior) - interior, interior)
    k = np.arange(total, dtype=np.int64) - start + 1
    t = (k / steps[edge])[:, None]
    extra = coords[u[edge]] + t * delta[edge]
    return np.vstack([coords, extra])


class SkeletonDistance:
    """Nearest-skeleton distance queries in physical units."""

    def __init__(self, points_zyx):
        from scipy.spatial import cKDTree

        points = np.asarray(points_zyx, dtype=np.float64).reshape(-1, 3)
        self.num_points = len(points)
        self._tree = cKDTree(points) if self.num_points > 0 else None

    def within(self, coords_zyx, distance):
        """Boolean mask: point is within ``distance`` (inclusive) of the skeleton."""
        coords = np.asarray(coords_zyx, dtype=np.float64).reshape(-1, 3)
        if self._tree is None or len(coords) == 0:
            return np.zeros(len(coords), dtype=bool)
        if distance < 0:
            return np.zeros(len(coords), dtype=bool)
        # distance_upper_bound is exclusive; pad it so `d == distance` is found.
        bound = np.nextafter(float(distance), np.inf)
        d, _ = self._tree.query(coords, k=1, distance_upper_bound=bound, workers=-1)
        return d <= distance


def default_block_size(resolution, distance):
    """Block edge (voxels) for the coarse test: about an eighth of ``distance``."""
    res = np.asarray(resolution, dtype=np.float64)
    return np.maximum(1, np.floor(float(distance) / (8.0 * res))).astype(np.int64)


def far_segment_counts(
    seg,
    resolution,
    distance,
    skeleton,
    candidate_ids=None,
    offset_zyx=(0, 0, 0),
    seg_oset=0,
    block_size=None,
):
    """Count, per segment, voxels farther than ``distance`` from every GT skeleton.

    :param seg: 3D zyx segmentation block (numpy array).
    :param resolution: zyx voxel size in the physical units of ``distance``.
    :param distance: far threshold in physical units (e.g. 3000 for 3 um in nm).
    :param skeleton: ``SkeletonDistance`` built from GT skeleton points.
    :param candidate_ids: if given, only these segment ids are counted (the ids
        the GT skeleton nodes map to; other segments cannot affect the score).
        Ids are compared after ``seg_oset`` is applied.
    :param offset_zyx: voxel offset of ``seg`` in the full volume.
    :param seg_oset: scalar added to non-zero segment ids, as in the LUT tiles.
    :param block_size: zyx voxels per coarse block; default ``default_block_size``.
    :return: ``(ids, counts)`` sorted by id; segment 0 is never counted.
    """
    seg = np.asarray(seg)
    if seg.ndim != 3:
        raise ValueError(f"Expected 3D segmentation, got shape {seg.shape}")
    res = np.asarray(resolution, dtype=np.float64).reshape(3)
    distance = float(distance)
    if distance <= 0:
        raise ValueError(f"distance must be positive, got {distance}")

    keep = seg != 0
    if candidate_ids is not None:
        candidate_ids = np.asarray(candidate_ids)
        candidate_ids = candidate_ids[candidate_ids != 0]
        if seg_oset:
            candidate_ids = candidate_ids.astype(np.int64, copy=False) - int(seg_oset)
            candidate_ids = candidate_ids[candidate_ids > 0]
        # dtype must match seg: mixed uint64/int64 in np.isin goes through float64.
        keep &= np.isin(seg, candidate_ids.astype(seg.dtype, copy=False))
    flat = np.flatnonzero(keep)
    empty = (np.zeros(0, dtype=seg.dtype), np.zeros(0, dtype=np.int64))
    if len(flat) == 0:
        return empty
    ids = seg.reshape(-1)[flat]

    offset = np.asarray(offset_zyx, dtype=np.int64).reshape(3)
    if skeleton.num_points == 0:
        far = np.ones(len(flat), dtype=bool)
    else:
        block = (
            default_block_size(res, distance)
            if block_size is None
            else np.asarray(block_size, dtype=np.int64).reshape(3)
        )
        shape = np.asarray(seg.shape, dtype=np.int64)
        grid = -(-shape // block)
        # Classify every block of the grid once by its center.
        bz, by, bx = np.meshgrid(*[np.arange(n) for n in grid], indexing="ij")
        blk_zyx = np.stack([bz.ravel(), by.ravel(), bx.ravel()], axis=1)
        centers = ((blk_zyx * block + (block - 1) / 2.0) + offset) * res
        half_diag = 0.5 * float(np.linalg.norm((block - 1) * res))
        near_all = skeleton.within(centers, distance - half_diag)
        maybe = skeleton.within(centers, distance + half_diag)
        # near_all: every voxel in the block is within distance.
        # ~maybe: every voxel in the block is beyond distance.
        vz, vy, vx = np.unravel_index(flat, seg.shape)
        blk = ((vz // block[0]) * grid[1] + vy // block[1]) * grid[2] + vx // block[2]
        far = ~maybe[blk]
        ambiguous = np.flatnonzero((maybe & ~near_all)[blk])
        del blk
        if ambiguous.size > 0:
            coords = np.stack([vz[ambiguous], vy[ambiguous], vx[ambiguous]], axis=1)
            coords = (coords + offset) * res
            far[ambiguous] = ~skeleton.within(coords, distance)

    far_ids = ids[far]
    if far_ids.size == 0:
        return empty
    uniq, counts = np.unique(far_ids, return_counts=True)
    if seg_oset:
        uniq = uniq + np.asarray(seg_oset, dtype=uniq.dtype)
    return uniq, counts.astype(np.int64)


def accumulate_segment_counts(parts):
    """Sum ``(ids, counts)`` pairs from several blocks into one sorted pair."""
    parts = [(np.asarray(i), np.asarray(c)) for i, c in parts if len(i) > 0]
    if not parts:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64)
    dtype = np.result_type(*[i.dtype for i, _ in parts])
    if dtype == np.float64:
        # uint64 + int64 would promote to float64 and lose large ids.
        dtype = np.uint64
    ids = np.concatenate([i.astype(dtype, copy=False) for i, _ in parts])
    counts = np.concatenate([c.astype(np.int64, copy=False) for _, c in parts])
    uniq, inverse = np.unique(ids, return_inverse=True)
    total = np.bincount(inverse.reshape(-1), weights=counts, minlength=len(uniq))
    return uniq, np.rint(total).astype(np.int64)


def far_segment_counts_volume(
    segment,
    resolution,
    distance,
    skeleton,
    candidate_ids=None,
    chunk_num=1,
    zrange=None,
    segment_dataset=None,
    block_size=None,
):
    """``far_segment_counts`` over a whole volume, read in ``chunk_num`` z slabs.

    ``segment`` is an array or a path ``open_volume_source`` accepts.
    ``zrange`` is an optional half-open voxel z range to restrict the count.
    """
    from .sampling import iter_z_chunks, open_volume_source

    parts = []
    with open_volume_source(segment, dataset=segment_dataset) as source:
        total_z = int(source.shape[0])
        for z0, z1 in iter_z_chunks(total_z, max(1, int(chunk_num))):
            if zrange is not None:
                z0, z1 = max(z0, int(zrange[0])), min(z1, int(zrange[1]))
                if z1 <= z0:
                    continue
            slab = source.read_slab(z0, z1)
            parts.append(
                far_segment_counts(
                    slab,
                    resolution,
                    distance,
                    skeleton,
                    candidate_ids=candidate_ids,
                    offset_zyx=(z0, 0, 0),
                    block_size=block_size,
                )
            )
    return accumulate_segment_counts(parts)


def write_segment_counts(path, ids, counts):
    write_h5(path, [np.asarray(ids), np.asarray(counts, dtype=np.int64)], ["ids", "counts"])


def read_segment_counts(path):
    ids, counts = read_h5(path, ["ids", "counts"])
    return np.asarray(ids), np.asarray(counts, dtype=np.int64)
