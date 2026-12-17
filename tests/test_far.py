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


def _soma_case():
    """Skeleton ends in a big cell body; a second, unannotated cell body nearby."""
    from em_erl.far import SomaMask  # noqa: F401

    shape = (24, 48, 48)  # seg voxels, resolution 1
    mask = np.zeros((12, 24, 24), dtype=np.uint16)  # scale 2
    zz, yy, xx = np.indices(mask.shape)
    mask[(zz - 6) ** 2 + (yy - 8) ** 2 + (xx - 8) ** 2 <= 25] = 7  # radius 10 seg voxels
    mask[(zz - 6) ** 2 + (yy - 18) ** 2 + (xx - 18) ** 2 <= 9] = 9  # unannotated
    seg = np.zeros(shape, dtype=np.uint32)
    seg[np.kron(mask == 7, np.ones((2, 2, 2), dtype=bool))] = 1
    seg[np.kron(mask == 9, np.ones((2, 2, 2), dtype=bool))] = 1  # merged into segment 1
    # skeleton: from the soma center out along x
    vertices = np.array([[12, 16, x] for x in range(16, 47)])
    edges = np.stack([np.arange(len(vertices) - 1), np.arange(1, len(vertices))], axis=1)
    graph = skel_to_erlgraph({"0": SimpleNamespace(vertices=vertices, edges=edges)})
    return seg, mask, graph


def test_soma_selection_surface_and_inside():
    from em_erl.far import SomaMask

    seg, mask, graph = _soma_case()
    soma = SomaMask(mask, scale=(2, 2, 2))
    ids, hits = soma.select_from_nodes(graph.get_nodes_position(None))
    np.testing.assert_array_equal(ids, [7])
    # node (12, 16, x) -> mask (6, 8, x // 2), inside while |x // 2 - 8| <= 5
    assert hits[0] == sum(abs(x // 2 - 8) <= 5 for x in range(16, 47))
    assert SomaMask(mask, (2, 2, 2)).select_from_nodes(graph.get_nodes_position(None), min_hits=100)[0].size == 0


    surf = soma.surface_points((1, 1, 1))
    sel = mask == 7
    pad = np.pad(sel, 1)
    interior = sel.copy()
    for ax in range(3):
        for d in (-1, 1):
            interior &= np.roll(pad, d, axis=ax)[1:-1, 1:-1, 1:-1]
    assert len(surf) == int(np.sum(sel & ~interior))
    # centers of 2x2x2 seg blocks
    np.testing.assert_allclose(surf % 2, 0.5)

    assert soma.inside([[12, 16, 16]])[0]
    assert not soma.inside([[12, 36, 36]])[0]


@pytest.mark.parametrize("block_size", [None, (1, 1, 1), (3, 4, 5)])
def test_soma_joins_the_gt_target(block_size):
    from em_erl.far import SomaMask, build_gt_target

    seg, mask, graph = _soma_case()
    res = (1.0, 1.0, 1.0)
    distance = 3.0
    no_soma = far_segment_counts(seg, res, distance, build_gt_target(graph, res), block_size=block_size)

    soma = SomaMask(mask, scale=(2, 2, 2))
    soma.select_from_nodes(graph.get_nodes_position(None))
    target = build_gt_target(graph, res, soma=soma)
    with_soma = far_segment_counts(seg, res, distance, target, block_size=block_size, soma=soma)

    # Brute force: near = inside a selected instance, or within distance of
    # the skeleton points or the selected instances' surface centers.
    vox = np.argwhere(seg != 0).astype(float)
    pts = np.vstack([densify_skeleton_points(graph, 1.0), soma.surface_points(res)])
    near = cdist(vox, pts).min(axis=1) <= distance
    near |= soma.inside(vox.astype(int))
    np.testing.assert_array_equal(with_soma[1], [int(np.sum(~near))])

    # The annotated soma is no longer far; the unannotated one still is.
    unannotated = int(np.sum(np.kron(mask == 9, np.ones((2, 2, 2), dtype=bool))))
    assert no_soma[1][0] > with_soma[1][0] >= unannotated - 8  # minus voxels near the skeleton
    assert with_soma[1][0] > 0


def test_soma_counts_match_across_slabs():
    from em_erl.far import SomaMask, build_gt_target

    seg, mask, graph = _soma_case()
    soma = SomaMask(mask, scale=(2, 2, 2))
    soma.select_from_nodes(graph.get_nodes_position(None))
    target = build_gt_target(graph, (1, 1, 1), soma=soma)
    whole = far_segment_counts(seg, (1, 1, 1), 3.0, target, soma=soma)
    slabs = far_segment_counts_volume(seg, (1, 1, 1), 3.0, target, chunk_num=5, soma=soma)
    np.testing.assert_array_equal(whole[1], slabs[1])


def test_long_edge_through_a_soma_is_found_by_voxel_samples():
    from em_erl.far import SomaMask, skeleton_voxel_samples

    mask = np.zeros((4, 4, 10), dtype=np.uint16)
    mask[1:3, 1:3, 3:7] = 4  # a soma between the two nodes, holding neither
    vertices = np.array([[2, 2, 0], [2, 2, 19]])  # seg voxels, scale (1, 1, 2)
    graph = skel_to_erlgraph({"0": SimpleNamespace(vertices=vertices, edges=np.array([[0, 1]]))})
    soma = SomaMask(mask, scale=(1, 1, 2))
    assert soma.select_from_nodes(graph.get_nodes_position(None))[0].size == 0
    samples = skeleton_voxel_samples(graph)
    assert np.max(np.abs(np.diff(samples[np.argsort(samples[:, 2]), 2]))) <= 1
    ids, hits = soma.select_from_nodes(samples, min_hits=5)
    np.testing.assert_array_equal(ids, [4])
    assert hits[0] == 8  # x = 6..13

    physical = skel_to_erlgraph(
        {"0": SimpleNamespace(vertices=vertices * np.array([20, 9, 9]), edges=np.array([[0, 1]]))}
    )
    np.testing.assert_array_equal(
        np.unique(skeleton_voxel_samples(physical, coord_resolution=(20, 9, 9)), axis=0),
        np.unique(samples, axis=0),
    )
