from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.spatial.distance import cdist

from em_erl.eval import compute_erl_score
from em_erl.far import (
    SkeletonDistance,
    accumulate_segment_counts,
    densify_skeleton_points,
    far_segment_counts,
    far_segment_counts_volume,
)
from em_erl.erl import skel_to_erlgraph


def _line_graph(start, end, num_nodes):
    """One skeleton: a straight polyline of ``num_nodes`` voxel nodes."""
    t = np.linspace(0.0, 1.0, num_nodes)[:, None]
    vertices = np.rint(np.asarray(start) + t * (np.asarray(end) - np.asarray(start)))
    edges = np.stack([np.arange(num_nodes - 1), np.arange(1, num_nodes)], axis=1)
    return {"0": SimpleNamespace(vertices=vertices.astype(np.int64), edges=edges)}


def _brute_force_far(seg, resolution, distance, points, candidate_ids=None, offset=(0, 0, 0)):
    keep = seg != 0
    if candidate_ids is not None:
        keep &= np.isin(seg, candidate_ids)
    vox = np.argwhere(keep)
    coords = (vox + np.asarray(offset)) * np.asarray(resolution, dtype=float)
    d = cdist(coords, points).min(axis=1)
    ids = seg[keep][d > distance]
    return np.unique(ids, return_counts=True)


def test_densify_bounds_the_gap_between_points():
    graph = skel_to_erlgraph(
        {"a": SimpleNamespace(vertices=np.array([[0, 0, 0], [0, 0, 10]]), edges=np.array([[0, 1]]))}
    )
    points = densify_skeleton_points(graph, spacing=3.0)
    assert len(points) == 2 + 3  # ceil(10 / 3) = 4 steps -> 3 interior points
    xs = np.sort(points[:, 2])
    assert np.max(np.diff(xs)) <= 3.0 + 1e-9

    scaled = densify_skeleton_points(graph, spacing=9.0, coord_resolution=(20, 9, 9))
    np.testing.assert_allclose(np.sort(scaled[:, 2]), np.arange(11) * 9.0)


@pytest.mark.parametrize("block_size", [None, (1, 1, 1), (2, 3, 5), (64, 64, 64)])
def test_far_counts_match_brute_force(block_size):
    rng = np.random.default_rng(0)
    seg = rng.integers(0, 6, size=(12, 30, 28)).astype(np.uint64)
    resolution = (20.0, 9.0, 9.0)
    graph = skel_to_erlgraph(_line_graph((2, 5, 3), (9, 24, 22), 12))
    points = densify_skeleton_points(graph, spacing=9.0, coord_resolution=resolution)
    skeleton = SkeletonDistance(points)
    distance = 60.0
    candidates = np.array([1, 2, 4], dtype=np.uint64)

    ids, counts = far_segment_counts(
        seg, resolution, distance, skeleton, candidate_ids=candidates, block_size=block_size
    )
    exp_ids, exp_counts = _brute_force_far(seg, resolution, distance, points, candidates)
    np.testing.assert_array_equal(ids, exp_ids)
    np.testing.assert_array_equal(counts, exp_counts)


def test_volume_slabs_and_offsets_match_single_block():
    rng = np.random.default_rng(1)
    seg = rng.integers(0, 5, size=(15, 20, 20)).astype(np.uint32)
    resolution = (20.0, 9.0, 9.0)
    graph = skel_to_erlgraph(_line_graph((1, 2, 2), (13, 17, 16), 10))
    skeleton = SkeletonDistance(
        densify_skeleton_points(graph, spacing=9.0, coord_resolution=resolution)
    )
    whole = far_segment_counts(seg, resolution, 50.0, skeleton)
    slabs = far_segment_counts_volume(seg, resolution, 50.0, skeleton, chunk_num=4)
    np.testing.assert_array_equal(whole[0], slabs[0])
    np.testing.assert_array_equal(whole[1], slabs[1])

    # The same counts from two offset blocks summed together.
    parts = [
        far_segment_counts(seg[:7], resolution, 50.0, skeleton),
        far_segment_counts(seg[7:], resolution, 50.0, skeleton, offset_zyx=(7, 0, 0)),
    ]
    summed = accumulate_segment_counts(parts)
    np.testing.assert_array_equal(whole[0], summed[0])
    np.testing.assert_array_equal(whole[1], summed[1])


def test_seg_oset_applies_to_candidates_and_output():
    seg = np.zeros((4, 4, 4), dtype=np.uint32)
    seg[0, 0, 0] = 3
    seg[3, 3, 3] = 3
    skeleton = SkeletonDistance(np.array([[0.0, 0.0, 0.0]]))
    ids, counts = far_segment_counts(
        seg, (1, 1, 1), 2.0, skeleton, candidate_ids=[1003], seg_oset=1000
    )
    np.testing.assert_array_equal(ids, [1003])
    np.testing.assert_array_equal(counts, [1])


def test_no_skeleton_points_means_every_voxel_is_far():
    seg = np.array([[[0, 1], [1, 2]]], dtype=np.uint32)
    ids, counts = far_segment_counts(seg, (1, 1, 1), 1.0, SkeletonDistance(np.zeros((0, 3))))
    np.testing.assert_array_equal(ids, [1, 2])
    np.testing.assert_array_equal(counts, [2, 1])


def test_distance_threshold_is_exclusive():
    seg = np.zeros((1, 1, 5), dtype=np.uint32)
    seg[0, 0, :] = 7
    skeleton = SkeletonDistance(np.array([[0.0, 0.0, 0.0]]))
    # voxels at x = 0..4; distance 3 keeps x <= 3 near, only x = 4 is far.
    ids, counts = far_segment_counts(seg, (1, 1, 1), 3.0, skeleton, block_size=(1, 1, 1))
    np.testing.assert_array_equal(ids, [7])
    np.testing.assert_array_equal(counts, [1])


def _two_segment_case():
    """Skeleton along x at (0, 0, *); segment 1 follows it, then a blob far away."""
    graph = skel_to_erlgraph(_line_graph((0, 0, 0), (0, 0, 19), 20))
    seg = np.zeros((1, 40, 20), dtype=np.uint64)
    seg[0, 0, :] = 1  # along the skeleton
    seg[0, 30:40, 0:10] = 1  # an unannotated object merged into segment 1
    lut = np.ones(graph.num_nodes, dtype=np.uint64)
    return graph, seg, lut


def test_far_merge_zeroes_the_skeleton_and_respects_merge_threshold():
    graph, seg, lut = _two_segment_case()
    skeleton = SkeletonDistance(densify_skeleton_points(graph, spacing=1.0))
    far = far_segment_counts(seg, (1, 1, 1), 3.0, skeleton, candidate_ids=np.unique(lut))
    np.testing.assert_array_equal(far[0], [1])
    assert far[1][0] == 100

    base = compute_erl_score(graph, lut, None, merge_threshold=0)
    assert base.skeleton_erl[0] == pytest.approx(graph.skeleton_len[0])

    flagged = compute_erl_score(
        graph, lut, None, merge_threshold=20, far_segment_counts=far, verbose=True
    )
    assert flagged.skeleton_erl[0] == 0.0
    np.testing.assert_array_equal(flagged.merged_far, [1])
    np.testing.assert_array_equal(flagged.skeleton_score[0].merged_far, [1])

    # Far voxels must exceed merge_threshold: 10 is tolerated, 11 is not.
    at = compute_erl_score(graph, lut, None, 10, far_segment_counts=(far[0], np.array([10])))
    over = compute_erl_score(graph, lut, None, 10, far_segment_counts=(far[0], np.array([11])))
    assert at.skeleton_erl[0] == pytest.approx(graph.skeleton_len[0])
    assert over.skeleton_erl[0] == 0.0

    # As with the no-merge mask, a skeleton overlapping the segment by fewer than
    # merge_threshold nodes (20 here) is not blamed.
    below = compute_erl_score(graph, lut, None, 21, far_segment_counts=far)
    assert below.skeleton_erl[0] == pytest.approx(graph.skeleton_len[0])


def test_far_segments_only_affect_skeletons_on_them():
    graph, seg, lut = _two_segment_case()
    far = (np.array([99], dtype=np.uint64), np.array([1000]))
    score = compute_erl_score(graph, lut, None, merge_threshold=0, far_segment_counts=far)
    assert score.skeleton_erl[0] == pytest.approx(graph.skeleton_len[0])
