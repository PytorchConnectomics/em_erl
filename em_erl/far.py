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

Cell bodies: a soma is wider than the distance cut, so its voxels would count as
far from its own skeleton. ``SomaMask`` takes a (possibly coarser) cell-body or
nucleus instance mask; the instances the GT skeleton nodes fall in become part
of the GT target. A voxel is near when it lies inside one of those instances or
within ``distance`` of the skeleton or of an instance surface, so the cytoplasm
around a nucleus mask is covered too. Instances no GT node touches stay far, so
a merge into an unannotated cell body still counts.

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


def skeleton_voxel_samples(graph, coord_resolution=None):
    """GT skeleton points in segmentation voxels, edges sampled at most 1 voxel apart.

    Long edges matter: a GT skeleton often spans a soma with one edge and has no
    node inside it, so cell bodies are found from these samples, not the nodes.

    :param coord_resolution: zyx voxel size when ``graph`` coordinates are
        physical (``None`` when they are already voxels).
    """
    inv = None
    if coord_resolution is not None:
        inv = 1.0 / np.asarray(coord_resolution, dtype=np.float64)
    points = densify_skeleton_points(graph, spacing=1.0, coord_resolution=inv)
    return np.floor(points).astype(np.int64)


class SkeletonDistance:
    """Nearest-skeleton distance queries in physical units."""

    def __init__(self, points_zyx, workers=-1):
        from scipy.spatial import cKDTree

        # cKDTree query threads; set 1 when running one process per core.
        self.workers = workers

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
        d, _ = self._tree.query(coords, k=1, distance_upper_bound=bound, workers=self.workers)
        return d <= distance


class SomaMask:
    """Cell-body instance mask used as part of the GT target.

    :param volume: zyx instance (or binary) mask: an array or an HDF5/Zarr path.
    :param scale: zyx segmentation voxels per mask voxel (e.g. ``(4, 8, 8)`` for
        an 80 nm mask over a 20x9x9 nm segmentation); mask voxel ``m`` covers
        segmentation voxels ``m * scale`` to ``m * scale + scale - 1``.
    :param ids: instance ids to use; ``None`` until ``select_from_nodes`` is called.
    """

    def __init__(self, volume, scale=(1, 1, 1), ids=None, dataset=None):
        self.volume = volume
        self.dataset = dataset
        self.scale = np.asarray(scale, dtype=np.int64).reshape(3)
        if np.any(self.scale <= 0):
            raise ValueError(f"scale entries must be positive, got {scale}")
        self.ids = None if ids is None else np.unique(np.asarray(ids)).astype(np.int64)
        self.hits = None
        self._source = None

    def _open(self):
        if self._source is None:
            from .sampling import open_volume_source

            self._source = open_volume_source(self.volume, dataset=self.dataset)
        return self._source

    @property
    def shape(self):
        return tuple(int(x) for x in self._open().shape)

    def close(self):
        if self._source is not None:
            self._source.close()
            self._source = None

    def select_from_nodes(self, node_zyx, min_hits=1, slab=64):
        """Use the instances holding at least ``min_hits`` of ``node_zyx`` (seg voxels).

        Pass ``skeleton_voxel_samples(graph)`` rather than the bare nodes, so a soma
        crossed by one long edge is found.
        """
        node = np.asarray(node_zyx, dtype=np.int64).reshape(-1, 3)
        coarse = node // self.scale
        shape = np.asarray(self.shape)
        inside = np.all((coarse >= 0) & (coarse < shape), axis=1)
        coarse = coarse[inside]
        labels = np.zeros(len(coarse), dtype=np.int64)
        if len(coarse) > 0:
            source = self._open()
            order = np.argsort(coarse[:, 0], kind="stable")
            zs = coarse[order, 0]
            for z0 in range(int(zs[0]), int(zs[-1]) + 1, slab):
                lo = int(np.searchsorted(zs, z0))
                hi = int(np.searchsorted(zs, z0 + slab))
                if hi <= lo:
                    continue
                sel = order[lo:hi]
                block = source.read_slab(z0, min(z0 + slab, int(shape[0])))
                labels[sel] = block[coarse[sel, 0] - z0, coarse[sel, 1], coarse[sel, 2]]
        ids, hits = np.unique(labels[labels != 0], return_counts=True)
        keep = hits >= int(min_hits)
        self.ids, self.hits = ids[keep], hits[keep]
        return self.ids, self.hits

    def _require_ids(self):
        if self.ids is None:
            raise ValueError("SomaMask has no ids; pass ids or call select_from_nodes")

    def surface_points(self, resolution, slab=64):
        """Physical zyx centers of the selected instances' surface voxels.

        A surface voxel is a selected voxel with a 6-neighbor outside the selection.
        """
        self._require_ids()
        res = np.asarray(resolution, dtype=np.float64).reshape(1, 3)
        if self.ids.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        source = self._open()
        total_z = int(source.shape[0])
        points = []
        for z0 in range(0, total_z, slab):
            z1 = min(total_z, z0 + slab)
            lo, hi = max(0, z0 - 1), min(total_z, z1 + 1)
            sel = np.isin(source.read_slab(lo, hi), self.ids)
            if not np.any(sel):
                continue
            pad = np.pad(sel, 1, constant_values=False)
            core = pad[1:-1, 1:-1, 1:-1]
            interior = (
                core
                & pad[:-2, 1:-1, 1:-1] & pad[2:, 1:-1, 1:-1]
                & pad[1:-1, :-2, 1:-1] & pad[1:-1, 2:, 1:-1]
                & pad[1:-1, 1:-1, :-2] & pad[1:-1, 1:-1, 2:]
            )
            surface = core & ~interior
            surface = surface[z0 - lo : z0 - lo + (z1 - z0)]
            idx = np.argwhere(surface)
            if len(idx) > 0:
                idx[:, 0] += z0
                points.append(idx)
        if not points:
            return np.zeros((0, 3), dtype=np.float64)
        idx = np.vstack(points)
        return (idx * self.scale + (self.scale - 1) / 2.0) * res

    def inside(self, vox_zyx):
        """Boolean: segmentation voxel (global zyx) lies in a selected instance."""
        self._require_ids()
        vox = np.asarray(vox_zyx, dtype=np.int64).reshape(-1, 3)
        out = np.zeros(len(vox), dtype=bool)
        if len(vox) == 0 or self.ids.size == 0:
            return out
        coarse = vox // self.scale
        shape = np.asarray(self.shape)
        valid = np.all((coarse >= 0) & (coarse < shape), axis=1)
        if not np.any(valid):
            return out
        c = coarse[valid]
        lo = c.min(axis=0)
        hi = c.max(axis=0) + 1
        block = self._open().read_slab(int(lo[0]), int(hi[0]))[
            :, lo[1] : hi[1], lo[2] : hi[2]
        ]
        sel = np.isin(block, self.ids)
        c = c - lo
        out[valid] = sel[c[:, 0], c[:, 1], c[:, 2]]
        return out


def build_gt_target(graph, resolution, coord_resolution=None, soma=None, spacing=None):
    """``SkeletonDistance`` over GT skeleton points plus selected soma surfaces.

    :param resolution: zyx segmentation voxel size (physical units).
    :param coord_resolution: as in ``densify_skeleton_points``.
    :param soma: optional ``SomaMask`` with ids selected.
    """
    spacing = float(min(resolution)) if spacing is None else float(spacing)
    points = densify_skeleton_points(graph, spacing=spacing, coord_resolution=coord_resolution)
    if soma is not None:
        points = np.vstack([points, soma.surface_points(resolution)])
    return SkeletonDistance(points)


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
    soma=None,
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
    :param soma: optional ``SomaMask``; voxels inside its selected instances are
        never far. Its surfaces must already be in ``skeleton`` (``build_gt_target``).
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

    if soma is not None and np.any(far):
        far_idx = np.flatnonzero(far)
        vox = np.stack(np.unravel_index(flat[far_idx], seg.shape), axis=1) + offset
        far[far_idx[soma.inside(vox)]] = False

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
    soma=None,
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
                    soma=soma,
                )
            )
    return accumulate_segment_counts(parts)


def write_segment_counts(path, ids, counts):
    write_h5(path, [np.asarray(ids), np.asarray(counts, dtype=np.int64)], ["ids", "counts"])


def read_segment_counts(path):
    ids, counts = read_h5(path, ["ids", "counts"])
    return np.asarray(ids), np.asarray(counts, dtype=np.int64)
