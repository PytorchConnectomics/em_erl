import os
from pathlib import Path

import numpy as np
from .erl import SkeletonScore, ERLScore, skel_to_erlgraph
from .io import (
    load_skeletons,
    mkdir,
    open_seg_cloudvolume,
    read_vol,
    write_h5,
    write_pkl,
)
from .sampling import sample_cloudvolume_lut, sample_segment_lut

# step 1: compute node_id-segment lookup table from predicted segmemtation and node positions
# step 2: compute the ERL from the lookup table and the gt graph
# graph: networkx by default. To save memory for grand-challenge evaluation, we use netowrkx_lite

def compute_segment_lut_tile(seg, pts, seg_oset=0, pts_oset=None):
    """Sample segmentation values for points inside one tile.

    Returns a boolean mask over `pts` and the sampled segment ids for points inside the tile.
    """
    pts = np.asarray(pts)
    if pts_oset is None:
        pts_oset = np.array([0, 0, 0], dtype=int)
    else:
        pts_oset = np.asarray(pts_oset, dtype=int)
    if pts.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=seg.dtype)
    sz = seg.shape
    ind = np.ones(pts.shape[0], dtype=bool)
    if pts_oset[0] > -1:
        ind &= (pts[:, 0] >= pts_oset[0]) & (pts[:, 0] < pts_oset[0] + sz[0])
    if pts_oset[1] > -1:
        ind &= (pts[:, 1] >= pts_oset[1]) & (pts[:, 1] < pts_oset[1] + sz[1])
    if pts_oset[2] > -1:
        ind &= (pts[:, 2] >= pts_oset[2]) & (pts[:, 2] < pts_oset[2] + sz[2])
    if not np.any(ind):
        return ind, np.zeros(0, dtype=seg.dtype)
    val = seg[
        pts[ind, 0] - pts_oset[0],
        pts[ind, 1] - pts_oset[1],
        pts[ind, 2] - pts_oset[2],
    ].copy()
    if seg_oset is not None and np.any(np.asarray(seg_oset) != 0):
        if np.isscalar(seg_oset):
            if seg_oset != 0:
                val[val > 0] += seg_oset
        else:
            raise ValueError("compute_segment_lut_tile only supports scalar seg_oset")
    return ind, val


def _write_tile_lut(output_file, point_count, selected_point_indices, values):
    ind = np.zeros(point_count, dtype=bool)
    if len(selected_point_indices) > 0:
        ind[np.asarray(selected_point_indices, dtype=np.int64)] = True
    write_h5(output_file, [ind, np.asarray(values)], ["ind", "val"])


def _empty_tile_lut(output_file, point_count, value_dtype=np.uint32):
    _write_tile_lut(
        output_file=output_file,
        point_count=point_count,
        selected_point_indices=np.zeros(0, dtype=np.int64),
        values=np.zeros(0, dtype=value_dtype),
    )


def _prepare_z_lookup(pts):
    pts = np.asarray(pts)
    order = np.argsort(pts[:, 0], kind="mergesort")
    z_sorted = pts[order, 0]
    return order, z_sorted


def _indices_for_z_range(order, z_sorted, z0, z1):
    lo = int(np.searchsorted(z_sorted, z0, side="left"))
    hi = int(np.searchsorted(z_sorted, z1, side="left"))
    return order[lo:hi]


def _resolve_seg_offset(seg_oset, idx=None):
    if isinstance(seg_oset, (list, tuple, np.ndarray)):
        if idx is None:
            raise ValueError("idx is required when seg_oset is a sequence")
        return seg_oset[idx]
    return seg_oset


def _prebin_points_by_yx(pts, factor):
    factor = np.asarray(factor, dtype=int)
    if factor.shape != (3,):
        raise ValueError("factor must be length-3")
    if factor[1] <= 0 or factor[2] <= 0:
        raise ValueError("factor[1] and factor[2] must be positive")
    y_bin = np.floor_divide(pts[:, 1], factor[1]).astype(int)
    x_bin = np.floor_divide(pts[:, 2], factor[2]).astype(int)
    bins = {}
    for idx, key in enumerate(zip(y_bin, x_bin)):
        bins.setdefault(key, []).append(idx)
    for key, indices in bins.items():
        arr = np.asarray(indices, dtype=np.int64)
        z_order = np.argsort(pts[arr, 0], kind="mergesort")
        bins[key] = arr[z_order]
    return bins

def compute_segment_lut_tile_z(
    seg_path_format, zran, pts, output_path_format, factor=1, dataset=None, seg_oset=0
):
    pts = np.asarray(pts)
    point_count = len(pts)
    z_order, z_sorted = _prepare_z_lookup(pts)
    for i, z in enumerate(zran):
        mkdir(output_path_format, "parent")
        sn = output_path_format % (z)
        if os.path.exists(sn):
            continue
        print(f"computing: {sn}")
        seg = read_vol(seg_path_format % (z), dataset)
        z0 = int(z * factor)
        z1 = z0 + int(seg.shape[0])
        candidate_idx = _indices_for_z_range(z_order, z_sorted, z0, z1)
        if len(candidate_idx) == 0:
            _empty_tile_lut(sn, point_count, value_dtype=seg.dtype)
            continue
        local_ind, val = compute_segment_lut_tile(
            seg,
            pts[candidate_idx],
            seg_oset=_resolve_seg_offset(seg_oset, i),
            pts_oset=[z0, -1, -1],
        )
        _write_tile_lut(sn, point_count, candidate_idx[local_ind], val)

def compute_segment_lut_tile_zyx(
    seg_path_format, zran, yran, xran, pts, output_path_format, factor=None, dataset=None, seg_oset=0
):
    if factor is None:
        factor = [1, 2048, 2048]
    factor = np.asarray(factor, dtype=int)
    pts = np.asarray(pts)
    point_count = len(pts)
    yx_bins = _prebin_points_by_yx(pts, factor)
    for z in zran:
        mkdir(output_path_format % (z, 0, 0), "parent")
        for y in yran:
            for x in xran:
                sn = output_path_format % (z, y, x)
                if os.path.exists(sn):
                    continue

                candidate_idx = yx_bins.get((int(y), int(x)))
                if candidate_idx is None or len(candidate_idx) == 0:
                    _empty_tile_lut(sn, point_count)
                    continue

                print(f"computing: {sn}")
                seg = read_vol(seg_path_format % (z, y, x), dataset)
                z0 = int(z * factor[0])
                z1 = z0 + int(seg.shape[0])
                z_vals = pts[candidate_idx, 0]
                lo = int(np.searchsorted(z_vals, z0, side="left"))
                hi = int(np.searchsorted(z_vals, z1, side="left"))
                if hi <= lo:
                    _empty_tile_lut(sn, point_count, value_dtype=seg.dtype)
                    continue
                candidate_z_idx = candidate_idx[lo:hi]
                local_ind, val = compute_segment_lut_tile(
                    seg,
                    pts[candidate_z_idx],
                    seg_oset=_resolve_seg_offset(seg_oset),
                    pts_oset=np.array([z, y, x]) * factor,
                )
                _write_tile_lut(sn, point_count, candidate_z_idx[local_ind], val)

def _combine_lut_from_files(output_files, dry_run=False):
    """Combine LUT results from a list of file paths."""
    out = None
    for output_file in output_files:
        if dry_run:
            if not os.path.exists(output_file):
                raise FileNotFoundError(f"File not exists: {output_file}")
        else:
            ind, val = read_vol(output_file)
            if out is None:
                out = np.zeros(ind.shape, dtype=val.dtype)
            out[ind] = val
    return out

def combine_segment_lut_tile(output_files, dry_run=False):
    return _combine_lut_from_files(output_files, dry_run)

def combine_segment_lut_tile_z(filename_format, zran, dry_run=False):
    files = [filename_format % z for z in zran]
    return _combine_lut_from_files(files, dry_run)

def combine_segment_lut_tile_zyx(zran, yran, xran, output_path_format, dry_run=False):
    files = [output_path_format % (z, y, x) for z in zran for y in yran for x in xran]
    return _combine_lut_from_files(files, dry_run)


def compute_segment_lut(
    segment,
    node_position,
    mask=None,
    chunk_num=1,
    data_type=np.uint32,
    segment_dataset=None,
    mask_dataset=None,
    num_workers: int = 1,
    mask_zrange: tuple[int, int] | None = None,
):
    """
    The function `compute_segment_lut` is a low memory version of a lookup table
    computation for node segments in a 3D volume.

    :param node_position: A numpy array containing the coordinates of each node. The shape of the array
    is (N, 3), where N is the number of nodes and each row represents the (z, y, x) coordinates of a
    node
    :param segment: either a 3D volume or a string representing the
    name of a file containing segment data.
    :param chunk_num: The parameter `chunk_num` is the number of chunks into which the volume is divided
    for reading. It is used in the `read_vol` function to specify which chunk to read, defaults to 1
    (optional)
    :param data_type: The parameter `data_type` is the data type of the array used to store the node segment
    lookup table. In this case, it is set to `np.uint32`, which means the array will store unsigned
    32-bit integers
    :param num_workers: Number of worker processes for path-backed HDF5/Zarr inputs. Defaults to 1.
    :param mask_zrange: Optional half-open z range restricting mask voxels in segmentation coordinates.
    :return: a list of numpy arrays, where each array represents the node segment lookup table for a
    specific segment.
    """
    return sample_segment_lut(
        segment=segment,
        node_position_zyx=node_position,
        mask=mask,
        chunk_num=chunk_num,
        data_type=data_type,
        segment_dataset=segment_dataset,
        mask_dataset=mask_dataset,
        num_workers=num_workers,
        mask_zrange=mask_zrange,
    )


def skeleton_assignment_zero_stats(node_segment_lut):
    node_segment_lut = np.asarray(node_segment_lut)
    total = int(node_segment_lut.size)
    assignment_zero = int(np.count_nonzero(node_segment_lut == 0))
    ratio = 0.0 if total == 0 else assignment_zero / total
    return assignment_zero, total, ratio


def print_skeleton_assignment_zero_stats(node_segment_lut):
    assignment_zero, total, ratio = skeleton_assignment_zero_stats(node_segment_lut)
    print(f"Skeleton points with assignment 0: {assignment_zero}/{total} (ratio: {ratio:.6f})")


def _try_pack_pair_keys(left, right):
    left_i = np.asarray(left, dtype=np.int64)
    right_i = np.asarray(right, dtype=np.int64)
    if left_i.shape != right_i.shape:
        raise ValueError("Pair arrays must have the same shape")
    if left_i.size == 0:
        return np.zeros(0, dtype=np.int64), 1
    if left_i.min() < 0 or right_i.min() < 0:
        return None, None

    right_max = int(right_i.max())
    left_max = int(left_i.max())
    radix = right_max + 1
    max_int64 = np.iinfo(np.int64).max
    if radix <= 0 or left_max > (max_int64 - right_max) // radix:
        return None, None
    return left_i * radix + right_i, radix


def _pair_keys(left, right):
    """Pack ``(left, right)`` pairs into one int64 key, with a decoder.

    Returns ``(keys, decode)`` where ``decode(unique_keys)`` yields
    ``(left_values, right_values)`` in the original id space.

    The direct radix packing in :func:`_try_pack_pair_keys` only works while
    ``left_max * (right_max + 1)`` fits in int64. Real segmentations break that:
    ABISS emits per-chunk offsets around 2**56, so the packer bails as soon as a
    skeleton id exceeds ~127 -- i.e. on dense ground truth (the FFN pseudo-GT has
    796 skeletons), though not on the 63-skeleton human GT.

    The previous fallback was ``np.unique(np.column_stack([left, right]), axis=0)``.
    ``np.column_stack`` of int64 and uint64 promotes to **float64**, so any id above
    2**53 loses exactness and distinct segments silently merge into one pair --
    inflating pair counts and summed weights alike (measured: NERL 0.5542 instead
    of 0.5604 on abiss x FFN pseudo-GT).

    Factorizing each side to dense codes first keeps every id exact and makes the
    packing bound depend on the number of *distinct* ids rather than their
    magnitude, so it cannot overflow for any realistic array. It also accepts
    negative ids, which the direct packer rejects.
    """
    left = np.asarray(left)
    right = np.asarray(right)
    if left.shape != right.shape:
        raise ValueError("Pair arrays must have the same shape")

    keys, radix = _try_pack_pair_keys(left, right)
    if keys is not None:
        def decode(uniq):
            return (
                (uniq // radix).astype(np.int64, copy=False),
                (uniq % radix).astype(right.dtype, copy=False),
            )

        return keys, decode

    left_vals, left_code = np.unique(left, return_inverse=True)
    right_vals, right_code = np.unique(right, return_inverse=True)
    radix_c = int(right_vals.size)
    if radix_c and int(left_vals.size) - 1 > (np.iinfo(np.int64).max - radix_c) // radix_c:
        raise OverflowError(  # unreachable for any array that fits in memory
            f"cannot pack {left_vals.size} x {right_vals.size} distinct pairs into int64"
        )
    keys = left_code.astype(np.int64, copy=False).ravel() * radix_c
    keys += right_code.astype(np.int64, copy=False).ravel()

    def decode(uniq):
        return (
            left_vals[uniq // radix_c].astype(np.int64, copy=False),
            right_vals[uniq % radix_c].astype(right.dtype, copy=False),
        )

    return keys, decode


def _unique_pair_counts(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    if left.size == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=right.dtype if right.ndim > 0 else np.int64),
            np.zeros(0, dtype=np.int64),
        )

    keys, decode = _pair_keys(left, right)
    uniq, counts = np.unique(keys, return_counts=True)
    left_u, right_u = decode(uniq)
    return left_u, right_u, counts.astype(np.int64, copy=False)


def _sum_weights_by_pair(left, right, weights):
    left = np.asarray(left)
    right = np.asarray(right)
    weights = np.asarray(weights, dtype=np.float64)
    if left.size == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=right.dtype if right.ndim > 0 else np.int64),
            np.zeros(0, dtype=np.float64),
        )

    keys, decode = _pair_keys(left, right)
    uniq, inv = np.unique(keys, return_inverse=True)
    sums = np.bincount(inv.ravel(), weights=weights, minlength=uniq.size)
    left_u, right_u = decode(uniq)
    return left_u, right_u, sums


def _group_ptr_from_sorted_left(left_sorted, group_count):
    if group_count == 0:
        return np.zeros(1, dtype=np.int64)
    left_sorted = np.asarray(left_sorted, dtype=np.int64)
    search = np.arange(group_count + 1, dtype=np.int64)
    return np.searchsorted(left_sorted, search, side="left")


def _skeletons_on_segments(big_pair_skel, big_pair_seg, segments):
    if segments.size == 0 or big_pair_seg.size == 0:
        return np.zeros(0, dtype=int)
    # dtype must match big_pair_seg (see the np.isin note in step 3).
    hit = np.isin(big_pair_seg, segments.astype(big_pair_seg.dtype, copy=False))
    return np.unique(big_pair_skel[hit]).astype(int)


def compute_erl_score(
    erl_graph,
    node_segment_lut,
    mask_segment_id,
    merge_threshold,
    verbose=False,
    far_segment_counts=None,
):
    """Score ERL from a node-to-segment LUT.

    False merges come from three sources, all judged with ``merge_threshold``:

    1. a segment overlapping two or more GT skeletons by >= ``merge_threshold`` nodes;
    2. ``mask_segment_id``: segment ids of voxels inside a no-merge mask; a segment
       with > ``merge_threshold`` such voxels is a false merge;
    3. ``far_segment_counts``: ``(ids, counts)`` of voxels farther than a distance
       from every GT skeleton (``em_erl.far``); a segment with > ``merge_threshold``
       such voxels is a false merge.

    For 2 and 3, a GT skeleton overlapping the segment by >= ``merge_threshold``
    nodes loses every edge on that segment.
    """
    node_segment_lut = np.asarray(node_segment_lut)
    erl_score = ERLScore(erl_graph.skeleton_id, erl_graph.skeleton_len, verbose)
    num_skeleton = len(erl_graph.skeleton_id)
    erl_score.skeleton_erl = np.zeros(num_skeleton, dtype=np.float64)
    if verbose:
        erl_score.skeleton_score = [SkeletonScore() for _ in range(num_skeleton)]

    # 1. find merging segments among gt skeletons (vectorized pair counting)
    pair_skel, pair_seg, pair_count = _unique_pair_counts(
        erl_graph.node_skeleton_index,
        node_segment_lut,
    )
    big_pair_mask = pair_count >= merge_threshold
    big_pair_skel = pair_skel[big_pair_mask]
    big_pair_seg = pair_seg[big_pair_mask]
    big_pair_count = pair_count[big_pair_mask]

    seg_big, seg_big_counts = np.unique(big_pair_seg, return_counts=True)
    merged_segments = seg_big[seg_big_counts > 1]
    merged_skeletons = np.unique(pair_skel[np.isin(pair_seg, merged_segments)]).astype(int)

    # Build lookup sets for merged skeletons/segments
    merged_segments_set = set(merged_segments.tolist()) if merged_segments.size > 0 else set()
    is_merged_skeleton = np.zeros(num_skeleton, dtype=bool)
    if merged_skeletons.size > 0:
        is_merged_skeleton[merged_skeletons] = True

    # 2. find false merges with mask
    merged_mask = None
    merged_mask_skeletons = np.zeros(0, dtype=int)
    merged_mask_set = set()
    if mask_segment_id is not None:
        mask_segment_id = np.asarray(mask_segment_id)
        mask_id, mask_count = np.unique(mask_segment_id, return_counts=True)
        merged_mask = mask_id[mask_count > merge_threshold]
        merged_mask_set = set(merged_mask.tolist()) if merged_mask.size > 0 else set()
        merged_mask_skeletons = _skeletons_on_segments(big_pair_skel, big_pair_seg, merged_mask)
        if merged_mask_skeletons.size > 0:
            is_merged_skeleton[merged_mask_skeletons] = True

    # 2b. find false merges by distance from the gt skeletons
    merged_far = None
    merged_far_skeletons = np.zeros(0, dtype=int)
    merged_far_set = set()
    if far_segment_counts is not None:
        far_id, far_count = far_segment_counts
        far_id = np.asarray(far_id)
        far_count = np.asarray(far_count)
        if far_id.shape != far_count.shape:
            raise ValueError("far_segment_counts ids and counts must have the same shape")
        merged_far = far_id[(far_count > merge_threshold) & (far_id != 0)]
        merged_far_set = set(merged_far.tolist()) if merged_far.size > 0 else set()
        merged_far_skeletons = _skeletons_on_segments(big_pair_skel, big_pair_seg, merged_far)
        if merged_far_skeletons.size > 0:
            is_merged_skeleton[merged_far_skeletons] = True

    # Combine all merging segment IDs (skeleton-skeleton, mask and far merges)
    all_merging_segments_set = merged_segments_set | merged_mask_set | merged_far_set

    # 3. compute ERL for all edges
    edge_skel = erl_graph.edge_skeleton_index().astype(np.int64, copy=False)

    if edge_skel.size > 0:
        edge_u_idx = erl_graph.edge_u.astype(np.int64, copy=False)
        edge_v_idx = erl_graph.edge_v.astype(np.int64, copy=False)
        edge_len_all = erl_graph.edge_len.astype(np.float64, copy=False)

        seg_u = node_segment_lut[edge_u_idx]
        seg_v = node_segment_lut[edge_v_idx]

        # An edge is correct when:
        # - both endpoints map to the same non-zero segment
        # - the edge is NOT on a merging segment for a merged skeleton
        same_nonzero = (seg_u == seg_v) & (seg_u != 0)

        # Exclude edges on merging segments for merged skeletons
        if all_merging_segments_set and np.any(is_merged_skeleton):
            edge_is_merged_skel = is_merged_skeleton[edge_skel]
            # dtype MUST match seg_u: np.isin's sort path (taken once the test
            # array exceeds ~10 elements) concatenates the two arrays, and
            # uint64 x int64 promotes to float64. Segment ids here reach 2**60,
            # where float64 spacing is 256, so distinct ids collide and innocent
            # edges get excluded. This bites at merge_threshold=0 (large merging
            # set -> sort path) and hides at mt=50 (small set -> exact path).
            merging_arr = np.fromiter(
                all_merging_segments_set,
                dtype=seg_u.dtype,
                count=len(all_merging_segments_set),
            )
            edge_is_merging_seg = np.isin(seg_u, merging_arr)
            exclude_mask = edge_is_merged_skel & edge_is_merging_seg
            correct_edge_mask = same_nonzero & ~exclude_mask
        else:
            correct_edge_mask = same_nonzero
    else:
        edge_u_idx = np.zeros(0, dtype=np.int64)
        edge_v_idx = np.zeros(0, dtype=np.int64)
        edge_len_all = np.zeros(0, dtype=np.float64)
        seg_u = np.zeros(0, dtype=node_segment_lut.dtype)
        seg_v = np.zeros(0, dtype=node_segment_lut.dtype)
        correct_edge_mask = np.zeros(0, dtype=bool)

    if np.any(correct_edge_mask):
        correct_pair_skel, correct_pair_seg, correct_pair_len = _sum_weights_by_pair(
            edge_skel[correct_edge_mask],
            seg_u[correct_edge_mask],
            edge_len_all[correct_edge_mask],
        )
        erl_terms = (
            correct_pair_len * correct_pair_len / erl_graph.skeleton_len[correct_pair_skel]
        )
        erl_score.skeleton_erl += np.bincount(
            correct_pair_skel,
            weights=erl_terms,
            minlength=num_skeleton,
        )
    else:
        correct_pair_skel = np.zeros(0, dtype=np.int64)
        correct_pair_seg = np.zeros(0, dtype=node_segment_lut.dtype)
        correct_pair_len = np.zeros(0, dtype=np.float64)

    # 4. verbose diagnostics (secondary pass; not on the hot path)
    if verbose:
        erl_score.merged_mask = merged_mask

        if merged_segments.size > 0:
            for seg in merged_segments:
                erl_score.merged_seg[seg] = big_pair_skel[big_pair_seg == seg]
            merged_seg_lookup = set(np.asarray(merged_segments).tolist())
            for skel in merged_skeletons:
                mask = big_pair_skel == skel
                segs = big_pair_seg[mask]
                counts = big_pair_count[mask]
                keep = np.array([s in merged_seg_lookup for s in segs], dtype=bool)
                erl_score.skeleton_score[skel].merged_seg = segs[keep]
                erl_score.skeleton_score[skel].merged_seg_num = counts[keep].astype(int).tolist()

        if merged_mask is not None and len(merged_mask_skeletons) > 0:
            merged_mask_lookup = set(np.asarray(merged_mask).tolist())
            for skel in merged_mask_skeletons:
                mask = big_pair_skel == skel
                segs = big_pair_seg[mask]
                counts = big_pair_count[mask]
                keep = np.array([s in merged_mask_lookup for s in segs], dtype=bool)
                erl_score.skeleton_score[skel].merged_mask = segs[keep]
                erl_score.skeleton_score[skel].merged_mask_num = counts[keep].astype(int).tolist()

        erl_score.merged_far = merged_far
        if merged_far is not None and len(merged_far_skeletons) > 0:
            merged_far_lookup = set(np.asarray(merged_far).tolist())
            for skel in merged_far_skeletons:
                mask = big_pair_skel == skel
                segs = big_pair_seg[mask]
                counts = big_pair_count[mask]
                keep = np.array([s in merged_far_lookup for s in segs], dtype=bool)
                erl_score.skeleton_score[skel].merged_far = segs[keep]
                erl_score.skeleton_score[skel].merged_far_num = counts[keep].astype(int).tolist()

        if edge_skel.size > 0:
            # Omitted: either endpoint is segment 0
            is_omitted = (seg_u == 0) | (seg_v == 0)
            # Split: endpoints differ AND neither is 0 (omitted takes priority)
            is_split = (seg_u != seg_v) & ~is_omitted

            omitted_edge = np.bincount(
                edge_skel,
                weights=is_omitted.astype(np.int64),
                minlength=num_skeleton,
            ).astype(int, copy=False)
            split_edge = np.bincount(
                edge_skel,
                weights=is_split.astype(np.int64),
                minlength=num_skeleton,
            ).astype(int, copy=False)
        else:
            omitted_edge = np.zeros(num_skeleton, dtype=int)
            split_edge = np.zeros(num_skeleton, dtype=int)

        correct_ptr = _group_ptr_from_sorted_left(correct_pair_skel, num_skeleton)
        for skel in range(num_skeleton):
            score = erl_score.skeleton_score[skel]
            score.omitted = int(omitted_edge[skel])
            score.split = int(split_edge[skel])
            start = int(correct_ptr[skel])
            end = int(correct_ptr[skel + 1])
            score.correct_seg = correct_pair_seg[start:end]
            score.correct_len = correct_pair_len[start:end]

    return erl_score


def load_node_segment_lut(lut_path):
    """Load a saved node-to-segment LUT without importing CloudVolume."""
    return np.asarray(read_vol(lut_path), dtype=np.uint64)


def save_node_segment_lut(lut_path, node_segment_lut):
    lut = np.asarray(node_segment_lut, dtype=np.uint64)
    write_h5(lut_path, lut)
    print(f"Wrote node segment LUT: {lut_path}")
    return lut


def validate_node_segment_lut(node_segment_lut, graph, source="node_segment_lut"):
    lut = np.asarray(node_segment_lut, dtype=np.uint64)
    if lut.ndim != 1:
        raise ValueError(f"{source} must be a 1D array, got shape {lut.shape}")
    if len(lut) != graph.num_nodes:
        raise RuntimeError(
            f"{source} length does not match ERL graph node count: "
            f"{len(lut)} != {graph.num_nodes}. "
            "Regenerate the LUT with the same ground-truth skeleton file."
        )
    return lut


def score_graph_with_lut(
    graph,
    node_segment_lut,
    merge_threshold=50,
    output_path="",
    lut_source="node_segment_lut",
    far_segment_counts=None,
):
    node_segment_lut = validate_node_segment_lut(
        node_segment_lut,
        graph,
        source=lut_source,
    )

    print_skeleton_assignment_zero_stats(node_segment_lut)
    score = compute_erl_score(
        graph,
        node_segment_lut,
        None,
        merge_threshold,
        far_segment_counts=far_segment_counts,
    )
    score.compute_erl()
    score.print_erl()

    if output_path != "":
        write_pkl(output_path, score)
        print(f"Wrote ERL score pickle: {output_path}")

    return score


def score_skeletons_with_lut(
    skel_dict,
    node_segment_lut,
    merge_threshold=50,
    output_path="",
    lut_source="node_segment_lut",
):
    print("Building ERL graph in voxel units")
    graph = skel_to_erlgraph(skel_dict)
    return score_graph_with_lut(
        graph,
        node_segment_lut,
        merge_threshold=merge_threshold,
        output_path=output_path,
        lut_source=lut_source,
    )


def evaluate_skeletons_cloudvolume(
    gt_skeleton_path,
    seg_url,
    merge_threshold=50,
    num_workers=16,
    output_path="",
    lut_path="",
    mip=0,
    cache_dir="",
):
    print(f"Loading ground-truth skeletons: {gt_skeleton_path}")
    skel_dict = load_skeletons(gt_skeleton_path)
    print(f"Loaded {len(skel_dict)} skeletons")

    print("Building ERL graph in voxel units")
    graph = skel_to_erlgraph(skel_dict)

    lut_source = "sampled node_segment_lut"
    lut_file = Path(lut_path) if str(lut_path) != "" else None
    if lut_file is not None and lut_file.exists():
        print(f"Loading node segment LUT: {lut_file}")
        node_segment_lut = load_node_segment_lut(lut_file)
        lut_source = f"loaded LUT {lut_file}"
    else:
        node_zyx = graph.get_nodes_position(None)
        print(f"Sampling segment ids for {graph.num_nodes} graph nodes")
        cv = open_seg_cloudvolume(seg_url, mip=mip, cache_dir=cache_dir)
        node_segment_lut = sample_cloudvolume_lut(cv, node_zyx, num_workers)
        node_segment_lut = validate_node_segment_lut(
            node_segment_lut,
            graph,
            source="sampled node_segment_lut",
        )
        if lut_file is not None:
            node_segment_lut = save_node_segment_lut(lut_file, node_segment_lut)
            lut_source = f"saved LUT {lut_file}"

    return score_graph_with_lut(
        graph,
        node_segment_lut,
        merge_threshold=merge_threshold,
        output_path=output_path,
        lut_source=lut_source,
    )
