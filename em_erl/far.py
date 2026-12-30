"""False merges detected by distance from the ground-truth skeletons.

A predicted segment that follows a GT neurite stays within about one neurite
radius of that neurite's skeleton. Voxels of the segment that lie farther than
``distance`` (physical units, e.g. nm) from that skeleton belong to some other
object. This catches false merges with unannotated neurites, which sparse skeleton
GT cannot see on its own.

Distance is measured per (skeleton, segment) pair, to that skeleton alone
(``SkeletonTargets``, ``skeleton_far_counts``). Distance to the nearest of all GT
skeletons would hide every merge that runs near a different one. The counts feed
``compute_erl_score(far_segment_counts=...)``: a skeleton loses its edges on a
segment with more than ``far_merge_threshold`` voxels far from it (default
``merge_threshold``; ``far_volume_threshold`` gives it for a volume), if it overlaps the
segment by at least ``merge_threshold`` nodes.

Cell bodies: a soma is wider than the distance cut, so its voxels would count as
far from its own skeleton. ``SomaMask`` takes a (possibly coarser) cell-body or
nucleus instance mask; the instances the GT skeleton nodes fall in become part
of the GT target. A voxel is near when it lies inside one of those instances or
within ``distance`` of the skeleton or of an instance surface, so the cytoplasm
around a nucleus mask is covered too, up to ``distance`` from the nucleus. An
instance belongs only to the skeletons that touch it, so a merge into any other
cell body still counts.

Distances are Euclidean, in physical units, to points sampled along the skeleton
edges (``target_spacing``). Blocks that are wholly near or wholly far are settled
by one query at their center; blocks on the boundary are split once and only the
voxels of candidate segments left there are queried one by one. The counts are
those of a query at every voxel.
"""

from __future__ import annotations

import copy
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .ids import MAX_ID, as_ids, cast_ids, common_id_dtype, isin_ids, lookup_ids, offset_ids
from .erl import floor_voxel
from .io import read_h5, read_h5_key, write_h5

_NEAR, _FAR, _MIXED = 0, 1, 2
_SOMA_COARSER = 2.5  # soma spacing / skeleton spacing


def far_volume_threshold(volume, resolution):
    """Voxel count equal to ``volume``, in the cubed unit of ``resolution`` (nm -> nm^3).

    A segment is a far merge with more voxels than this. A whole number of voxels comes
    back exact, so rounding cannot flag a segment of exactly ``volume``.
    """
    volume = float(volume)
    if not (np.isfinite(volume) and volume >= 0):
        raise ValueError(f"far merge volume must be finite and >= 0, got {volume}")
    count = volume / float(np.prod(np.asarray(resolution, dtype=np.float64)))
    whole = round(count)
    return float(whole) if np.isclose(count, whole, rtol=1e-12, atol=1e-9) else count


def target_spacing(resolution, distance=None):
    """Gap between target samples: ``distance / 50``, or a voxel without ``distance``.

    ``SkeletonDistance.reach`` makes up for the gap, which moves the cut outward by
    less than ``distance / 20000`` (0.15 nm at 3 um).
    """
    return float(min(resolution)) if distance is None else float(distance) / 50.0


def soma_spacing(spacing):
    """Gap between soma surface samples for skeleton samples ``spacing`` apart.

    Coarser, as large somas would dominate the query time: with ``target_spacing`` the
    cut moves outward by less than ``distance / 3000`` (1 nm at 3 um).
    """
    return _SOMA_COARSER * float(spacing)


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
    return _physical_samples(graph, spacing, coord_resolution)[0]


def _physical_samples(graph, spacing, coord_resolution=None):
    """``densify_skeleton_points`` and the skeleton index of each point."""
    spacing = float(spacing)
    if spacing <= 0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    coords = np.asarray(graph.node_coords_zyx, dtype=np.float64)
    if coord_resolution is not None:
        coords = coords * np.asarray(coord_resolution, dtype=np.float64).reshape(1, 3)
    return _sample_edges(coords, graph, spacing)


def _sample_edges(coords, graph, spacing):
    """``coords`` plus points at most ``spacing`` apart along every edge, and the
    skeleton index of each."""
    skeleton = np.asarray(graph.node_skeleton_index, dtype=np.int64)
    u = np.asarray(graph.edge_u, dtype=np.int64)
    v = np.asarray(graph.edge_v, dtype=np.int64)
    delta = coords[v] - coords[u]
    steps = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1) / spacing)).astype(np.int64)
    interior = steps - 1
    total = int(interior.sum())
    if total == 0:
        return coords, skeleton

    edge = np.repeat(np.arange(len(u), dtype=np.int64), interior)
    start = np.repeat(np.cumsum(interior) - interior, interior)
    k = np.arange(total, dtype=np.int64) - start + 1
    t = (k / steps[edge])[:, None]
    extra = coords[u[edge]] + t * delta[edge]
    return np.vstack([coords, extra]), np.concatenate([skeleton, skeleton[u[edge]]])


def skeleton_voxel_samples(graph, coord_resolution=None):
    """GT skeleton points in segmentation voxels, edges sampled at most 1 voxel apart.

    Long edges matter: a GT skeleton often spans a soma with one edge and has no
    node inside it, so cell bodies are found from these samples, not the nodes.

    :param coord_resolution: zyx voxel size when ``graph`` coordinates are
        physical (``None`` when they are already voxels).
    """
    return _voxel_samples(graph, coord_resolution)[0]


def _voxel_samples(graph, coord_resolution=None):
    """``skeleton_voxel_samples`` and the skeleton index of each point."""
    # Start from voxel indices: float32 physical coordinates make a one-voxel edge
    # slightly longer than a voxel, which would add samples.
    nodes = graph.get_nodes_position(coord_resolution).astype(np.float64)
    points, skeleton = _sample_edges(nodes, graph, 1.0)
    return floor_voxel(points), skeleton


class SkeletonDistance:
    """Nearest-skeleton distance queries in physical units.

    :param spacing: largest gap between the points along an edge or a soma face;
        0 when the points themselves are the target.
    """

    def __init__(self, points_zyx, workers=-1, spacing=0.0):
        from scipy.spatial import cKDTree

        # cKDTree query threads; set 1 when running one process per core.
        self.workers = workers
        self.spacing = float(spacing)

        points = np.asarray(points_zyx, dtype=np.float64).reshape(-1, 3)
        self.num_points = len(points)
        self._tree = cKDTree(points) if self.num_points > 0 else None

    def reach(self, distance):
        """Largest distance to a sample for a point within ``distance`` of the target.

        The closest target point is at most ``spacing / 2`` from a sample, sideways.
        The last factor absorbs float64 rounding at an exact cutoff.
        """
        return float(np.hypot(distance, self.spacing / 2.0)) * (1.0 + 1e-9)

    def within(self, coords_zyx, distance, workers=None):
        """Boolean mask: point is within ``distance`` (inclusive) of a sample."""
        coords = np.asarray(coords_zyx, dtype=np.float64).reshape(-1, 3)
        if self._tree is None or len(coords) == 0:
            return np.zeros(len(coords), dtype=bool)
        if distance < 0:
            return np.zeros(len(coords), dtype=bool)
        workers = self.workers if workers is None else workers
        # distance_upper_bound is exclusive; pad it so `d == distance` is found.
        bound = np.nextafter(float(distance), np.inf)
        d, _ = self._tree.query(coords, k=1, distance_upper_bound=bound, workers=workers)
        return d <= distance


class SomaMask:
    """Cell-body instance mask used as part of the GT target.

    :param volume: zyx instance mask: an array or an HDF5/Zarr path. It must label
        each cell body separately; in a binary mask one annotated soma would
        select every cell body.
    :param scale: zyx segmentation voxels per mask voxel (e.g. ``(4, 8, 8)`` for
        an 80 nm mask over a 20x9x9 nm segmentation); mask voxel ``m`` covers
        segmentation voxels ``m * scale`` to ``m * scale + scale - 1``.
    :param ids: instance ids to use; ``None`` until ``select_from_nodes`` is called.
    """

    def __init__(self, volume, scale=(1, 1, 1), ids=None, dataset=None):
        self.volume = volume
        self.dataset = dataset
        self.scale = np.asarray(scale).astype(np.int64).reshape(3)
        if np.any(self.scale != np.asarray(scale, dtype=np.float64).reshape(3)):
            raise ValueError(f"scale entries must be whole voxels, got {scale}")
        if np.any(self.scale <= 0):
            raise ValueError(f"scale entries must be positive, got {scale}")
        self.ids = None if ids is None else np.unique(as_ids(ids))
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

    def with_ids(self, ids):
        """The same mask, sharing its open file, with other instances selected."""
        self._open()
        other = copy.copy(self)
        other.ids, other.hits = np.unique(as_ids(ids)), None
        return other

    def labels_at(self, node_zyx, slab=64):
        """Instance id at each segmentation voxel; 0 outside the mask volume."""
        node = np.asarray(node_zyx, dtype=np.int64).reshape(-1, 3)
        coarse = node // self.scale
        shape = np.asarray(self.shape)
        inside = np.flatnonzero(np.all((coarse >= 0) & (coarse < shape), axis=1))
        coarse = coarse[inside]
        source = self._open()
        labels = np.zeros(len(node), dtype=source.dtype)
        if len(coarse) > 0:
            order = np.argsort(coarse[:, 0], kind="stable")
            zs = coarse[order, 0]
            for z0 in range(int(zs[0]), int(zs[-1]) + 1, slab):
                lo = int(np.searchsorted(zs, z0))
                hi = int(np.searchsorted(zs, z0 + slab))
                if hi <= lo:
                    continue
                sel = order[lo:hi]
                block = source.read_slab(z0, min(z0 + slab, int(shape[0])))
                labels[inside[sel]] = block[coarse[sel, 0] - z0, coarse[sel, 1], coarse[sel, 2]]
        return labels

    def select_from_nodes(self, node_zyx, min_hits=1, slab=64):
        """Use the instances holding at least ``min_hits`` of ``node_zyx`` (seg voxels).

        Pass ``skeleton_voxel_samples(graph)`` rather than the bare nodes, so a soma
        crossed by one long edge is found.
        """
        labels = self.labels_at(node_zyx, slab)
        ids, hits = np.unique(labels[labels != 0], return_counts=True)
        keep = hits >= int(min_hits)
        self.ids, self.hits = ids[keep], hits[keep]
        return self.ids, self.hits

    def _require_ids(self):
        if self.ids is None:
            raise ValueError("SomaMask has no ids; pass ids or call select_from_nodes")

    def surface_points(self, resolution, spacing=None, slab=64, return_ids=False):
        """Physical zyx points on the surface of each selected instance; with
        ``return_ids``, also the instance of every point.

        On every exposed face of a mask voxel (6-neighbor outside its instance), a
        grid over the outermost layer of segmentation voxels, edges and corners
        included. The covered voxel closest to an outside point is then at most
        ``spacing / 2`` from a grid point, sideways, as ``SkeletonDistance.reach``
        needs. The default ``spacing`` gives every voxel of the face. Where two mask
        voxels continue the same flat face, only one side of the seam is kept.
        """
        self._require_ids()
        res = np.asarray(resolution, dtype=np.float64).reshape(3)
        spacing = target_spacing(res) if spacing is None else float(spacing)
        step = np.maximum(1, np.floor(spacing / np.sqrt(2.0) / res)).astype(np.int64)
        last = self.scale - 1
        ticks = [
            np.unique(np.rint(np.linspace(0, n, -(-n // max(1, s - 1)) + 1)).astype(np.int64))
            for n, s in zip(last, step)
        ]
        grid = np.stack(np.meshgrid(*ticks, indexing="ij"), axis=-1).reshape(-1, 3)
        # Dropping one side of a seam leaves a gap of at most ``step`` across it.
        seam_axis = (step > 1) & (last > 0)
        # on_face[p]: grid point p lies on the faces (-z, -y, -x, +z, +y, +x)
        on_face = np.concatenate([grid == 0, grid == last], axis=1)
        grid, on_face = grid[on_face.any(axis=1)], on_face[on_face.any(axis=1)]

        points = [np.zeros((0, 3), dtype=np.int64)]
        point_ids = [np.zeros(0, dtype=self.ids.dtype)]
        source = self._open()
        total_z = int(source.shape[0])
        for z0 in range(0, total_z if self.ids.size > 0 else 0, slab):
            z1 = min(total_z, z0 + slab)
            lo, hi = max(0, z0 - 1), min(total_z, z1 + 1)
            block = source.read_slab(lo, hi)
            sel = isin_ids(block, self.ids)
            if not np.any(sel):
                continue
            block = np.where(sel, block, block.dtype.type(0))
            pad = np.pad(block, 1)
            shift = [slice(None, -2), slice(1, -1), slice(2, None)]
            inner = sel.copy()
            for axis in range(3):
                for side in (0, 2):
                    window = [shift[1]] * 3
                    window[axis] = shift[side]
                    inner &= pad[tuple(window)] == block
            idx = np.argwhere((sel & ~inner)[z0 - lo : z1 - lo])
            at = idx + [z0 - lo + 1, 1, 1]
            own = pad[tuple(at.T)]
            idx[:, 0] += z0
            exposed = np.stack(
                [
                    pad[tuple((at + side * np.eye(3, dtype=np.int64)[axis]).T)] != own
                    for side in (-1, 1)
                    for axis in range(3)
                ],
                axis=1,
            )
            # flat[v, axis, f]: the next mask voxel along axis continues face f of v
            unit = np.eye(3, dtype=np.int64)
            normal = np.concatenate([-unit, unit])
            flat = np.zeros((len(idx), 3, 6), dtype=bool)
            for axis in np.flatnonzero(seam_axis):
                beside = pad[tuple((at + unit[axis]).T)] == own
                for f in range(6):
                    if f % 3 != axis:
                        over = pad[tuple((at + unit[axis] + normal[f]).T)]
                        flat[:, axis, f] = beside & (over != own)
            idx *= self.scale
            for point, faces in zip(grid, on_face):
                keep = exposed & faces
                for axis in np.flatnonzero((point == last) & seam_axis):
                    keep &= ~flat[:, axis]
                keep = keep.any(axis=1)
                points.append(idx[keep] + point)
                point_ids.append(own[keep].astype(self.ids.dtype, copy=False))
        points = np.vstack(points) * res
        return (points, np.concatenate(point_ids)) if return_ids else points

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
        sel = self.selected_block(lo, c.max(axis=0) + 1)
        c = c - lo
        out[valid] = sel[c[:, 0], c[:, 1], c[:, 2]]
        return out

    def selected_block(self, lo, hi):
        """Boolean mask-voxel block ``[lo, hi)``: in a selected instance.

        Positions outside the mask volume are False.
        """
        self._require_ids()
        lo = np.asarray(lo, dtype=np.int64)
        hi = np.asarray(hi, dtype=np.int64)
        out = np.zeros(hi - lo, dtype=bool)
        a = np.maximum(lo, 0)
        b = np.minimum(hi, np.asarray(self.shape))
        if self.ids.size == 0 or np.any(b <= a):
            return out
        dst = tuple(slice(int(i), int(j)) for i, j in zip(a - lo, b - lo))
        out[dst] = isin_ids(self._open().read_block(a, b), self.ids)
        return out


def build_gt_target(
    graph, resolution, coord_resolution=None, soma=None, spacing=None, distance=None, workers=-1
):
    """``SkeletonDistance`` over GT skeleton points plus selected soma surfaces.

    :param resolution: zyx segmentation voxel size (physical units).
    :param coord_resolution: as in ``densify_skeleton_points``.
    :param soma: optional ``SomaMask`` with ids selected.
    :param distance: far threshold the target will be used with; sets the
        default ``spacing`` (``target_spacing``) of skeleton and soma points.
    """
    spacing = target_spacing(resolution, distance) if spacing is None else float(spacing)
    points = densify_skeleton_points(graph, spacing=spacing, coord_resolution=coord_resolution)
    if soma is not None:
        spacing = soma_spacing(spacing)
        points = np.vstack([points, soma.surface_points(resolution, spacing=spacing)])
    return SkeletonDistance(points, workers=workers, spacing=spacing)


def skeleton_target_arrays(
    graph,
    resolution,
    distance,
    coord_resolution=None,
    soma=None,
    soma_min_hits=100,
    soma_zrange=None,
):
    """Arrays ``SkeletonTargets`` is built from; the slow part, independent of the LUT.

    :param coord_resolution: as in ``densify_skeleton_points``.
    :param soma: optional ``SomaMask``; its ids are set to every instance in use.
    :param soma_min_hits: a skeleton owns an instance that holds at least this many
        of its ``skeleton_voxel_samples``.
    :param soma_zrange: half-open voxel z range of the samples to use.
    """
    spacing = target_spacing(resolution, distance)
    points, point_skeleton = _physical_samples(graph, spacing, coord_resolution)
    empty = np.zeros(0, dtype=np.int64)
    out = dict(points=points, point_skeleton=point_skeleton, spacing=spacing)
    out.update(soma_skeleton=empty, soma_ids=empty, soma_hits=empty)
    out.update(surface=np.zeros((0, 3)), surface_ids=empty)
    if soma is None:
        return out
    vox, skeleton = _voxel_samples(graph, resolution if coord_resolution is None else None)
    labels = soma.labels_at(vox)
    if soma_zrange is not None:
        labels[(vox[:, 0] < soma_zrange[0]) | (vox[:, 0] >= soma_zrange[1])] = 0
    owners, ids, hits = [empty], [labels[:0]], [empty]
    for k in range(graph.num_skeletons):
        on = labels[skeleton == k]
        found, num = np.unique(on[on != 0], return_counts=True)
        keep = num >= int(soma_min_hits)
        owners.append(np.full(int(keep.sum()), k))
        ids.append(found[keep])
        hits.append(num[keep])
    out.update(soma_skeleton=np.concatenate(owners), soma_ids=np.concatenate(ids))
    out.update(soma_hits=np.concatenate(hits), spacing=soma_spacing(spacing))
    soma.ids, soma.hits = np.unique(out["soma_ids"]), None
    out["surface"], out["surface_ids"] = soma.surface_points(
        resolution, spacing=soma_spacing(spacing), return_ids=True
    )
    return out


class SkeletonTargets:
    """One far target per GT skeleton: itself plus the cell bodies it passes through.

    :param arrays: ``skeleton_target_arrays`` (or an npz file holding them).
    :param node_skeleton, node_segment_lut: skeleton index and segment id of every GT
        node. They give the segments to count for each skeleton.
    :param soma: the ``SomaMask`` the arrays were built with.
    """

    def __init__(self, arrays, node_skeleton, node_segment_lut, soma=None, workers=-1):
        self.workers = workers
        self.items = []  # (skeleton index, segment ids, SkeletonDistance, SomaMask)
        node_skeleton, lut = np.asarray(node_skeleton), as_ids(node_segment_lut)
        points, point_skeleton = arrays["points"], arrays["point_skeleton"]
        surface, surface_ids = arrays["surface"], arrays["surface_ids"]
        soma_skeleton, soma_ids = arrays["soma_skeleton"], arrays["soma_ids"]
        for k in np.unique(node_skeleton[lut != 0]).tolist():
            bodies = soma_ids[soma_skeleton == k]
            target = np.vstack(
                [points[point_skeleton == k], surface[isin_ids(surface_ids, bodies)]]
            )
            segments = np.unique(lut[(node_skeleton == k) & (lut != 0)])
            distance = SkeletonDistance(target, workers=workers, spacing=arrays["spacing"])
            own = soma.with_ids(bodies) if soma is not None and len(bodies) > 0 else None
            self.items.append((k, segments, distance, own))


def default_block_size(resolution, distance):
    """Block edge (voxels) for the coarse test: about an eighth of ``distance``."""
    res = np.asarray(resolution, dtype=np.float64)
    return np.maximum(1, np.floor(float(distance) / (8.0 * res))).astype(np.int64)


def _num_threads(workers):
    if workers is not None and workers > 0:
        return int(workers)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _runs(values):
    """Starts and lengths of the runs of equal values in a 1D array."""
    starts = np.concatenate([[0], np.flatnonzero(values[1:] != values[:-1]) + 1])
    return starts, np.diff(np.append(starts, len(values)))


def _expand_runs(starts, lengths):
    """Concatenated ``arange(start, start + length)`` for every run."""
    first = np.cumsum(lengths) - lengths
    return np.arange(int(lengths.sum()), dtype=np.int64) + np.repeat(starts - first, lengths)


class _FarCounter:
    """Far-voxel counts of one segmentation block (see ``far_segment_counts``)."""

    def __init__(self, seg, resolution, distance, skeleton, candidates, offset, block, soma):
        self.seg = seg
        self.res = resolution
        self.distance = distance
        self.skeleton = skeleton
        self.candidates = candidates
        self.offset = offset
        self.block = np.minimum(block, seg.shape)
        # Boundary blocks are split into about 4 per axis before voxel queries.
        self.sub_block = np.maximum(1, self.block // 4)
        self.grid = -(-np.asarray(seg.shape) // self.block)
        self._load_soma(soma)

    def _load_soma(self, soma):
        self.soma = None
        if soma is None:
            return
        lo = self.offset // soma.scale
        hi = (self.offset + self.seg.shape - 1) // soma.scale + 1
        selected = soma.selected_block(lo, hi)
        if np.any(selected):
            self.soma, self.soma_lo, self.soma_scale = selected, lo, soma.scale

    def _settle(self, blocks, size):
        """State of blocks (grid zyx rows) from one distance query at each center."""
        centers = (blocks * size + (size - 1) / 2.0 + self.offset) * self.res
        # The margin absorbs rounding; it only sends more blocks to the exact test.
        half_diag = 0.5 * float(np.linalg.norm((size - 1) * self.res)) + 1e-6 * self.distance
        state = np.full(len(blocks), _FAR, dtype=np.uint8)
        maybe = np.flatnonzero(self.skeleton.within(centers, self.distance + half_diag, workers=1))
        near = self.skeleton.within(centers[maybe], self.distance - half_diag, workers=1)
        state[maybe] = np.where(near, _NEAR, _MIXED)
        return state

    def _used_blocks(self, layer):
        """Boolean yx block grid: the block holds a voxel to count."""
        _, ny, nx = layer.shape
        gy, gx = int(self.grid[1]), int(self.grid[2])
        edges = np.zeros(gy * (gx + 1), dtype=np.int64)
        for plane in layer:
            flat = plane.reshape(-1)
            starts, lengths = _runs(flat)
            keep = self._counted(flat[starts])
            if not np.any(keep):
                continue
            first, last = starts[keep], starts[keep] + lengths[keep] - 1
            # Split runs at row ends, then mark the x blocks from lo to hi in each row.
            num = last // nx - first // nx + 1
            row = _expand_runs(first // nx, num)
            head = np.cumsum(num) - num
            lo = np.zeros(len(row), dtype=np.int64)
            hi = np.full(len(row), nx - 1, dtype=np.int64)
            lo[head], hi[head + num - 1] = first % nx, last % nx
            at = row // self.block[1] * (gx + 1)
            edges += np.bincount(at + lo // self.block[2], minlength=len(edges))
            edges -= np.bincount(at + hi // self.block[2] + 1, minlength=len(edges))
        return np.cumsum(edges.reshape(gy, gx + 1), axis=1)[:, :-1] > 0

    def _counted(self, ids):
        keep = ids != 0
        if self.candidates is not None:
            keep &= lookup_ids(ids, self.candidates)
        return keep

    def _layer_state(self, gz, used):
        """State per yx block; blocks without a voxel to count are left as near."""
        out = np.full(used.shape, _NEAR, dtype=np.uint8)
        gy, gx = np.nonzero(used)
        blocks = np.stack([np.full(len(gy), gz), gy, gx], axis=1)
        state = self._settle(blocks, self.block)
        if self.soma is not None:
            # A far block holding cell-body voxels needs the voxel test.
            far = np.flatnonzero(state == _FAR)
            if len(far) > 0:
                lo = blocks[far] * self.block + self.offset
                hi = np.minimum(lo + self.block, self.offset + self.seg.shape) - 1
                lo = lo // self.soma_scale - self.soma_lo
                hi = hi // self.soma_scale - self.soma_lo + 1
                # Blocks of a layer share the z range, so a 2D summed-area table will do.
                flat = self.soma[lo[0, 0] : hi[0, 0]].any(axis=0)
                if np.any(flat):
                    table = np.zeros(np.add(flat.shape, 1), dtype=np.int64)
                    table[1:, 1:] = flat.cumsum(axis=0).cumsum(axis=1)
                    (_, y0, x0), (_, y1, x1) = lo.T, hi.T
                    body = table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]
                    state[far[body > 0]] = _MIXED
        out[gy, gx] = state
        return out

    def _far_voxels(self, vox):
        """Boolean per voxel (rows of block-local zyx)."""
        far = np.zeros(len(vox), dtype=bool)
        todo = np.arange(len(vox))
        if self.soma is not None:
            c = (vox + self.offset) // self.soma_scale - self.soma_lo
            todo = np.flatnonzero(~self.soma[c[:, 0], c[:, 1], c[:, 2]])
            if len(todo) == 0:
                return far
            vox = vox[todo]
        if np.any(self.sub_block > 1):
            sub = vox // self.sub_block
            lo = sub.min(axis=0)
            dims = sub.max(axis=0) - lo + 1
            key = np.ravel_multi_index(tuple((sub - lo).T), dims)
            used = np.zeros(int(np.prod(dims)), dtype=bool)
            used[key] = True
            keys = np.flatnonzero(used)
            state = np.zeros(len(used), dtype=np.uint8)
            blocks = np.stack(np.unravel_index(keys, dims), axis=1) + lo
            state[keys] = self._settle(blocks, self.sub_block)
            state = state[key]
            far[todo[state == _FAR]] = True
            mixed = state == _MIXED
            todo, vox = todo[mixed], vox[mixed]
        if len(todo) > 0:
            coords = (vox + self.offset) * self.res
            far[todo] = ~self.skeleton.within(coords, self.distance, workers=1)
        return far

    def _count_box(self, state, z0, y0, x0, box):
        """``(ids, counts)`` of one box whose blocks share a state."""
        flat = box.reshape(-1)
        starts, lengths = _runs(flat)
        ids = flat[starts]
        keep = self._counted(ids)
        ids, starts, lengths = ids[keep], starts[keep], lengths[keep]
        if state == _MIXED and len(ids) > 0:
            index = _expand_runs(starts, lengths)
            vox = np.stack(np.unravel_index(index, box.shape), axis=1)
            vox += np.array([z0, y0, x0])
            far = self._far_voxels(vox)
            lengths = np.add.reduceat(far.astype(np.int64), np.cumsum(lengths) - lengths)
            ids, lengths = ids[lengths > 0], lengths[lengths > 0]
        return ids, lengths

    def count_layer(self, gz):
        """Counts of one block-thick z layer."""
        z0 = int(gz * self.block[0])
        layer = self.seg[z0 : z0 + int(self.block[0])]
        used = self._used_blocks(layer)
        if not np.any(used):
            return accumulate_segment_counts([])
        state = self._layer_state(gz, used)
        parts = []
        for gy in np.flatnonzero(np.any(state != _NEAR, axis=1)):
            y0 = int(gy * self.block[1])
            for gx, num in zip(*_runs(state[gy])):
                if state[gy, gx] == _NEAR:
                    continue
                x0, x1 = int(gx * self.block[2]), int((gx + num) * self.block[2])
                box = layer[:, y0 : y0 + int(self.block[1]), x0:x1]
                parts.append(self._count_box(state[gy, gx], z0, y0, x0, box))
        return accumulate_segment_counts(parts)


def _ids_in_seg(ids, seg_oset, dtype):
    """The ids as ``seg`` stores them, before ``seg_oset``; those it cannot hold are dropped."""
    ids = as_ids(ids).reshape(-1)
    ids = ids[ids != 0]
    if seg_oset:
        # Undo the offset in uint64; ids at or below it cannot come from seg.
        ids = cast_ids(ids, np.uint64)
        shift = np.uint64(abs(seg_oset))
        if seg_oset > 0:
            ids = ids[ids > shift] - shift
        else:
            ids = ids[ids <= np.uint64(MAX_ID) - shift] + shift
    return np.unique(cast_ids(ids, dtype))


def skeleton_far_counts(
    seg, resolution, distance, targets, offset_zyx=(0, 0, 0), seg_oset=0, workers=None
):
    """Count, per (skeleton, segment) pair, voxels farther than ``distance`` from that
    skeleton. Only segments holding a node of the skeleton are counted for it.

    :param targets: ``SkeletonTargets``. Other parameters as in ``far_segment_counts``.
    :return: ``(ids, counts, skeletons)``, sorted by skeleton index, then id.
    """
    seg = np.asarray(seg)
    if seg.dtype.kind == "b":
        seg = seg.astype(np.uint8)
    flat = seg.reshape(-1)
    present = np.unique(flat[_runs(flat)[0]]) if seg.size > 0 else flat
    parts = []
    for k, segments, skeleton, soma in targets.items:
        # Few skeletons have a segment in any one chunk; skip the others cheaply.
        if not np.any(isin_ids(_ids_in_seg(segments, int(seg_oset), seg.dtype), present)):
            continue
        ids, counts = far_segment_counts(
            seg,
            resolution,
            distance,
            skeleton,
            candidate_ids=segments,
            offset_zyx=offset_zyx,
            seg_oset=seg_oset,
            soma=soma,
            workers=targets.workers if workers is None else workers,
        )
        parts.append((ids, counts, np.full(len(ids), k, dtype=np.int64)))
    return accumulate_skeleton_counts(parts)


def accumulate_skeleton_counts(parts):
    """Sum ``(ids, counts, skeletons)`` triples from several blocks into one sorted triple."""
    parts = [[np.asarray(x) for x in part] for part in parts if len(part[0]) > 0]
    if not parts:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    out = []
    for k in np.unique(np.concatenate([s for _, _, s in parts])):
        ids, counts = accumulate_segment_counts([(i[s == k], c[s == k]) for i, c, s in parts])
        out.append((ids, counts, np.full(len(ids), k, dtype=np.int64)))
    dtype = common_id_dtype([i.dtype for i, _, _ in out])
    ids, counts, skeletons = zip(*out)
    ids = np.concatenate([i.astype(dtype, copy=False) for i in ids])
    return ids, np.concatenate(counts), np.concatenate(skeletons)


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
    workers=None,
):
    """Count, per segment, voxels farther than ``distance`` from every GT skeleton.

    The cut is ``skeleton.reach(distance)``, so a voxel within ``distance`` is never far.

    :param seg: 3D zyx segmentation block (numpy array).
    :param resolution: zyx voxel size in the physical units of ``distance``.
    :param distance: far threshold in physical units (e.g. 3000 for 3 um in nm).
    :param skeleton: ``SkeletonDistance`` built from GT skeleton points.
    :param candidate_ids: if given, only these segment ids are counted (the ids
        the GT skeleton nodes map to; other segments cannot affect the score).
        Ids are compared after ``seg_oset`` is applied.
    :param offset_zyx: voxel offset of ``seg`` in the full volume.
    :param seg_oset: scalar added to non-zero segment ids, as in the LUT tiles.
        ``ValueError`` if a counted id would leave ``1 .. 2**64 - 1``.
    :param block_size: zyx voxels per coarse block; default ``default_block_size``.
        Changes the speed, not the counts.
    :param soma: optional ``SomaMask``; voxels inside its selected instances are
        never far. Its surfaces must already be in ``skeleton`` (``build_gt_target``).
    :param workers: threads; default ``skeleton.workers``, -1 for every core.
    :return: ``(ids, counts)`` sorted by id; segment 0 is never counted.
    """
    seg = np.asarray(seg)
    if seg.dtype.kind == "b":
        seg = seg.astype(np.uint8)
    if seg.ndim != 3:
        raise ValueError(f"Expected 3D segmentation, got shape {seg.shape}")
    res = np.asarray(resolution, dtype=np.float64).reshape(3)
    distance = float(distance)
    if distance <= 0:
        raise ValueError(f"distance must be positive, got {distance}")

    seg_oset = int(seg_oset)
    if abs(seg_oset) > MAX_ID:
        raise ValueError(f"seg_oset {seg_oset} is larger than any segment id")

    candidates = None
    if candidate_ids is not None:
        candidates = _ids_in_seg(candidate_ids, seg_oset, seg.dtype)
    if seg.size == 0 or (candidates is not None and candidates.size == 0):
        return np.zeros(0, dtype=seg.dtype), np.zeros(0, dtype=np.int64)

    block = default_block_size(res, distance) if block_size is None else block_size
    block = np.asarray(block, dtype=np.int64).reshape(3)
    if np.any(block <= 0):
        raise ValueError(f"block_size entries must be positive, got {block_size}")
    offset = np.asarray(offset_zyx, dtype=np.int64).reshape(3)
    counter = _FarCounter(seg, res, skeleton.reach(distance), skeleton, candidates, offset, block, soma)

    layers = range(int(counter.grid[0]))
    threads = min(_num_threads(skeleton.workers if workers is None else workers), len(layers))
    if threads > 1:
        # NumPy and cKDTree release the GIL, so threads share seg without copies.
        with ThreadPoolExecutor(max_workers=threads) as pool:
            parts = list(pool.map(counter.count_layer, layers))
    else:
        parts = [counter.count_layer(gz) for gz in layers]
    ids, counts = accumulate_segment_counts(parts)
    if len(ids) == 0:
        return np.zeros(0, dtype=seg.dtype), counts
    return offset_ids(ids, seg_oset), counts


def accumulate_segment_counts(parts):
    """Sum ``(ids, counts)`` pairs from several blocks into one sorted pair."""
    parts = [(np.asarray(i), np.asarray(c)) for i, c in parts if len(i) > 0]
    if not parts:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int64)
    dtype = common_id_dtype([i.dtype for i, _ in parts])
    ids = np.concatenate([i.astype(dtype, copy=False) for i, _ in parts])
    counts = np.concatenate([c.astype(np.int64, copy=False) for _, c in parts])
    uniq, inverse = np.unique(ids, return_inverse=True)
    total = np.zeros(len(uniq), dtype=np.int64)
    np.add.at(total, inverse.reshape(-1), counts)
    return uniq, total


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
    workers=None,
):
    """``far_segment_counts`` over a whole volume, read in ``chunk_num`` z slabs.

    ``segment`` is an array or a path ``open_volume_source`` accepts.
    ``zrange`` is an optional half-open voxel z range to restrict the count.
    """
    return accumulate_segment_counts(
        far_segment_counts(
            slab,
            resolution,
            distance,
            skeleton,
            candidate_ids=candidate_ids,
            offset_zyx=(z0, 0, 0),
            block_size=block_size,
            soma=soma,
            workers=workers,
        )
        for z0, slab in _z_slabs(segment, chunk_num, zrange, segment_dataset)
    )


def skeleton_far_counts_volume(
    segment, resolution, distance, targets, chunk_num=1, zrange=None, segment_dataset=None
):
    """``skeleton_far_counts`` over a whole volume; see ``far_segment_counts_volume``."""
    return accumulate_skeleton_counts(
        skeleton_far_counts(slab, resolution, distance, targets, offset_zyx=(z0, 0, 0))
        for z0, slab in _z_slabs(segment, chunk_num, zrange, segment_dataset)
    )


def _z_slabs(segment, chunk_num, zrange, dataset):
    """Yield ``(z0, slab)`` for the part of each z chunk inside ``zrange``."""
    from .sampling import iter_z_chunks, open_volume_source

    with open_volume_source(segment, dataset=dataset) as source:
        for z0, z1 in iter_z_chunks(int(source.shape[0]), max(1, int(chunk_num))):
            if zrange is not None:
                z0, z1 = max(z0, int(zrange[0])), min(z1, int(zrange[1]))
                if z1 <= z0:
                    continue
            yield z0, source.read_slab(z0, z1)


def write_segment_counts(path, ids, counts, key=""):
    """Write counts; ``key`` names the inputs they were computed from."""
    write_h5(
        path,
        [np.asarray(ids), np.asarray(counts, dtype=np.int64)],
        ["ids", "counts"],
        key=key,
    )


def read_segment_counts(path, key=None):
    """``(ids, counts)``; with ``key``, ``StaleFileError`` if the file has another one."""
    ids, counts = read_h5(path, ["ids", "counts"], key=key)
    return np.asarray(ids), np.asarray(counts, dtype=np.int64)


def write_skeleton_counts(path, ids, counts, skeletons, key=""):
    """``write_segment_counts`` for the triple of ``skeleton_far_counts``."""
    arrays = [np.asarray(ids), np.asarray(counts, np.int64), np.asarray(skeletons, np.int64)]
    write_h5(path, arrays, ["ids", "counts", "skeletons"], key=key)


def read_skeleton_counts(path, key=None):
    """``(ids, counts, skeletons)``; ``key`` as in ``read_segment_counts``."""
    return tuple(np.asarray(x) for x in read_h5(path, ["ids", "counts", "skeletons"], key=key))


def read_segment_counts_key(path):
    """``key`` given to ``write_segment_counts``; "" without one or if unreadable."""
    return read_h5_key(path)
