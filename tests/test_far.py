from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from em_erl.eval import compute_erl_score
from em_erl.far import (
    SkeletonDistance,
    accumulate_segment_counts,
    densify_skeleton_points,
    far_segment_counts,
    far_segment_counts_volume,
    far_volume_threshold,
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


def test_far_merge_threshold_is_separate_from_the_node_overlap():
    graph, seg, lut = _two_segment_case()
    full = pytest.approx(graph.skeleton_len[0])
    far = (np.array([1], dtype=np.uint64), np.array([100]))

    def erl(merge_threshold, far_merge_threshold=None):
        return compute_erl_score(
            graph,
            lut,
            None,
            merge_threshold,
            far_segment_counts=far,
            far_merge_threshold=far_merge_threshold,
        ).skeleton_erl[0]

    assert erl(20) == 0.0  # default: merge_threshold judges the far voxels too
    assert erl(20, 99) == 0.0
    assert erl(20, 100) == full  # exclusive, like merge_threshold
    assert erl(20, 0) == 0.0  # 0 is a threshold, not "unset"
    assert erl(21, 0) == full  # node overlap still follows merge_threshold


def test_far_volume_threshold_counts_whole_voxels_exactly():
    assert far_volume_threshold(1e11, (20, 18, 18)) == pytest.approx(1e11 / 6480)
    assert far_volume_threshold(0, (20, 9, 9)) == 0
    # 0.3 / 0.1 is 2.9999999999999996 in floating point: 3 voxels must not exceed it.
    assert far_volume_threshold(0.3, (0.1, 1, 1)) == 3
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="far merge volume"):
            far_volume_threshold(bad, (1, 1, 1))


def test_eval_volume_applies_the_far_volume(tmp_path):
    from em_erl.io import write_h5
    from examples.eval_volume import run_volume_eval

    graph, seg, _ = _two_segment_case()
    write_h5(str(tmp_path / "seg.h5"), seg)
    graph.save_npz(str(tmp_path / "gt.npz"))

    def erl(**kwargs):
        paths = str(tmp_path / "seg.h5"), str(tmp_path / "gt.npz")
        return run_volume_eval(*paths, (1, 1, 1), merge_threshold=20, **kwargs).skeleton_erl[0]

    # 100 far voxels of volume 1
    assert erl(far_merge_distance=3) == 0.0
    assert erl(far_merge_distance=3, far_merge_volume=99) == 0.0
    assert erl(far_merge_distance=3, far_merge_volume=100) == pytest.approx(graph.skeleton_len[0])
    with pytest.raises(ValueError, match="far_merge_distance"):
        erl(far_merge_volume=100)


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


    # By default, every seg voxel of the instance with a neighbor outside it, once.
    surf = soma.surface_points((1, 1, 1))
    inside = np.pad(np.kron(mask == 7, np.ones((2, 2, 2), dtype=bool)), 1)
    outer = inside & ~np.logical_and.reduce(
        [np.roll(inside, d, axis=ax) for ax in range(3) for d in (-1, 1)]
    )
    assert sorted(map(tuple, surf + 1)) == sorted(map(tuple, np.argwhere(outer)))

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


BIG = 2**60  # float64 spacing is 256 here


def _far_everywhere(seg, **kwargs):
    return far_segment_counts(seg, (1, 1, 1), 1.0, SkeletonDistance(np.zeros((0, 3))), **kwargs)


def test_candidate_ids_outside_the_seg_dtype_do_not_wrap():
    seg = np.ones((1, 1, 4), dtype=np.uint16)
    assert len(_far_everywhere(seg, candidate_ids=np.array([2**16 + 1], dtype=np.uint64))[0]) == 0


def test_seg_oset_can_exceed_the_seg_dtype():
    ids, counts = _far_everywhere(np.ones((1, 1, 4), dtype=np.uint16), seg_oset=100000)
    np.testing.assert_array_equal(ids, [100001])
    np.testing.assert_array_equal(counts, [4])


def test_neighbouring_64_bit_ids_stay_distinct():
    seg = np.array([[[BIG + 1, BIG + 2, BIG + 2, BIG + 3]]], dtype=np.uint64)
    ids, counts = _far_everywhere(seg, candidate_ids=np.array([BIG + 2, BIG + 3], dtype=np.uint64))
    assert ids.tolist() == [BIG + 2, BIG + 3]
    assert counts.tolist() == [2, 1]


def _exact_distance(points, graph, resolution, covered=()):
    """Distance to the skeleton polyline and to the covered voxels, without samples."""
    a = graph.node_coords_zyx[graph.edge_u] * np.asarray(resolution, float)
    ab = graph.node_coords_zyx[graph.edge_v] * np.asarray(resolution, float) - a
    out = np.full(len(points), np.inf)
    for start, vec in zip(a, ab):
        t = np.clip((points - start) @ vec / (vec @ vec), 0, 1)[:, None]
        out = np.minimum(out, np.linalg.norm(points - start - t * vec, axis=1))
    if len(covered) > 0:
        body = cKDTree(np.asarray(covered) * np.asarray(resolution, float))
        out = np.minimum(out, body.query(points)[0])
    return out


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("seed", range(4))
def test_random_blobs_with_soma_match_brute_force(seed, workers):
    """Coherent segments, chunk offsets, a soma mask that misses part of the chunk."""
    from em_erl.far import SomaMask, build_gt_target

    rng = np.random.default_rng(seed)
    res = np.array([20.0, 9.0, 9.0])
    offset = np.array([5, 16, 3])
    small = rng.integers(0, 4, size=(5, 6, 7)).astype(np.uint64)
    seg = small.repeat(5, 0).repeat(9, 1).repeat(8, 2)
    seg[seg > 0] += np.uint64(BIG)
    scale = (2, 4, 4)
    mask = np.zeros((12, 14, 15), dtype=np.uint16)
    mask[2:9, 4:11, 3:9] = 3
    mask[0:3, 0:3, 9:12] = 8  # not touched by the skeleton: stays far
    graph = skel_to_erlgraph(_line_graph((8, 30, 20), (28, 60, 50), 9))
    soma = SomaMask(mask, scale)
    ids, _ = soma.select_from_nodes(graph.get_nodes_position(None))
    np.testing.assert_array_equal(ids, [3])
    # Samples this close leave nothing between the exact distance and the cut.
    target = build_gt_target(graph, res, coord_resolution=res, soma=soma, spacing=0.1)

    distance = 90.0
    candidates = np.array([BIG + 1, BIG + 3], dtype=np.uint64)
    got = far_segment_counts(
        seg, res, distance, target, candidates, offset, soma=soma, workers=workers
    )
    vox = np.argwhere(np.isin(seg, candidates))
    covered = np.argwhere(np.kron(mask == 3, np.ones(scale, dtype=bool)))
    exact = _exact_distance((vox + offset) * res, graph, res, covered)
    far = exact > distance
    assert 0 < far.sum() < len(far)
    expected = np.unique(seg[tuple(vox[far].T)], return_counts=True)
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])


def test_soma_block_matches_inside_past_the_mask_bounds():
    from em_erl.far import SomaMask

    mask = np.ones((2, 3, 4), dtype=np.uint64) * np.uint64(BIG + 1)
    mask[0, 0, 0] = BIG + 2
    soma = SomaMask(mask, ids=np.array([BIG + 1], dtype=np.uint64))
    block = soma.selected_block((-1, 1, 2), (4, 5, 6))
    expected = soma.inside(np.argwhere(np.ones_like(block)) + (-1, 1, 2)).reshape(block.shape)
    np.testing.assert_array_equal(block, expected)
    assert block.sum() == 2 * 2 * 2
    assert not soma.inside([[0, 0, 0]])[0]


def test_target_spacing_error_bound():
    from em_erl.far import target_spacing

    distance = 3000.0
    spacing = target_spacing((20, 9, 9), distance)
    assert spacing == 60.0
    assert target_spacing((20, 9, 9)) == 9.0
    # Worst case: beside the middle of a gap. It holds below 50 voxels too.
    for distance in (1.05, 100.0, 3000.0):
        gap = target_spacing((20, 9, 9), distance)
        assert np.hypot(distance, gap / 2) - distance <= distance / 19999


def test_physical_nodes_map_back_to_their_voxel():
    """float32 physical coordinates must not floor to the previous voxel."""
    from em_erl.far import skeleton_voxel_samples

    vox = np.stack([np.arange(2000)] * 3, axis=1)
    res = (8.1, 3.3, 9.0)
    edges = np.stack([np.arange(1999), np.arange(1, 2000)], axis=1)
    graph = skel_to_erlgraph(
        {"0": SimpleNamespace(vertices=vox, edges=edges)}, skeleton_resolution=res
    )
    np.testing.assert_array_equal(graph.get_nodes_position(res), vox)
    np.testing.assert_array_equal(skeleton_voxel_samples(graph, res)[:2000], vox)


@pytest.mark.parametrize("source", ["far", "mask"])
def test_blame_is_per_skeleton_and_segment(source):
    """A skeleton blamed for segment 1 keeps its edges on segment 2, which it only
    grazes (3 nodes < merge_threshold 5)."""
    graph = skel_to_erlgraph(_line_graph((0, 0, 0), (0, 0, 12), 13))
    lut = np.array([1] * 10 + [2] * 3, dtype=np.uint64)

    def erl(bad):
        if source == "far":
            far = (np.array(bad, dtype=np.uint64), np.full(len(bad), 99))
            return compute_erl_score(graph, lut, None, 5, far_segment_counts=far).skeleton_erl[0]
        return compute_erl_score(graph, lut, np.repeat(bad, 99), 5).skeleton_erl[0]

    assert erl([1]) == pytest.approx(2 * 2 / 12)
    assert erl([2]) == pytest.approx((9 * 9 + 2 * 2) / 12)
    assert erl([1, 2]) == pytest.approx(erl([1]))


def test_far_ids_outside_the_lut_dtype_are_ignored():
    graph = skel_to_erlgraph(_line_graph((0, 0, 0), (0, 0, 4), 5))
    far = (np.array([2**32 + 1], dtype=np.uint64), np.array([99]))
    score = compute_erl_score(graph, np.ones(5, np.uint32), None, 0, far_segment_counts=far)
    assert score.skeleton_erl[0] == pytest.approx(4.0)


def test_distance_to_a_coarse_soma_starts_at_its_outer_voxel():
    from em_erl.far import SomaMask, build_gt_target

    soma = SomaMask(np.array([[[1, 0]]], dtype=np.uint8), scale=(1, 1, 10), ids=[1])
    graph = skel_to_erlgraph(_line_graph((0, 0, 0), (0, 0, 1), 2))
    target = build_gt_target(graph, (1, 1, 1), soma=soma)
    # The soma covers x = 0..9, so x = 10, 11 are within 2 of it.
    _, counts = far_segment_counts(np.ones((1, 1, 20), np.uint8), (1, 1, 1), 2.0, target, soma=soma)
    np.testing.assert_array_equal(counts, [8])


def test_soma_scale_must_be_whole_voxels():
    from em_erl.far import SomaMask

    with pytest.raises(ValueError, match="whole"):
        SomaMask(np.zeros((1, 1, 1), np.uint8), scale=(4, 80 / 9, 80 / 9))


def test_block_bound_survives_rounding():
    """The voxel is at exactly ``distance`` and its block center at distance + radius."""
    seg = np.zeros((2, 2, 2), dtype=np.uint8)
    seg[1, 1, 1] = 1
    skeleton = SkeletonDistance(np.array([[3.0, 3.0, 3.0]]))
    ids, _ = far_segment_counts(seg, (1, 1, 1), np.sqrt(12.0), skeleton, block_size=(2, 2, 2))
    assert len(ids) == 0


def test_omitted_nodes_are_not_a_merge():
    graph = skel_to_erlgraph(
        {**_line_graph((0, 0, 0), (0, 0, 9), 10), "1": _line_graph((5, 0, 0), (5, 0, 9), 10)["0"]}
    )
    lut = np.zeros(20, dtype=np.uint64)
    lut[:5], lut[10:15] = 1, 2
    score = compute_erl_score(graph, lut, np.zeros(9, np.uint64), 3, verbose=True)
    assert not score.merged_seg and len(score.merged_mask) == 0
    np.testing.assert_allclose(score.skeleton_erl, 4 * 4 / 9)


@pytest.mark.parametrize("seg_oset", [10, -10])
def test_seg_oset_with_ids_past_int64(seg_oset):
    seg = np.array([[[2**63]]], dtype=np.uint64)
    ids, counts = _far_everywhere(
        seg, candidate_ids=np.array([2**63 + seg_oset], np.uint64), seg_oset=seg_oset
    )
    assert (ids.tolist(), counts.tolist()) == ([2**63 + seg_oset], [1])
    small = np.full((1, 1, 2), 30, dtype=np.uint8)
    ids, _ = _far_everywhere(small, candidate_ids=[30 + seg_oset], seg_oset=seg_oset)
    assert ids.tolist() == [30 + seg_oset]


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.int64, np.uint64])
def test_cast_ids_is_exact_for_every_dtype(dtype):
    from em_erl.ids import cast_ids

    for source in (np.int8, np.uint16, np.int64, np.uint64):
        info = np.iinfo(source)
        ids = np.array([info.min, 0, 7, info.max - 1, info.max], dtype=source)
        want = [i for i in ids.tolist() if np.iinfo(dtype).min <= i <= np.iinfo(dtype).max]
        assert cast_ids(ids, dtype).tolist() == want


@pytest.mark.parametrize(
    "vertices, voxel, distance, resolution",
    [
        ([[0, 0, 0], [0, 0, 6]], (0, 300, 3), 3000.0, (10, 10, 10)),
        ([[0, 0, 0], [0, 2, 2]], (1, 1, 1), 1.05, (1, 1, 1)),
        ([[0, 0, 0], [0, 0, 20]], (0, 7, 10), 1.05, (0.15, 0.15, 0.15)),
    ],
)
def test_voxel_within_the_distance_of_an_edge_is_never_far(vertices, voxel, distance, resolution):
    from em_erl.far import build_gt_target

    graph = skel_to_erlgraph(
        {1: SimpleNamespace(vertices=np.array(vertices), edges=np.array([[0, 1]]))}
    )
    target = build_gt_target(graph, resolution, coord_resolution=resolution, distance=distance)
    seg = np.ones((1, 1, 1), dtype=np.uint8)
    for shift, far in ((0, 0), (max(1, voxel[1] // 50), 1)):  # beside the edge, then farther
        offset = (voxel[0] + (shift if voxel[0] else 0), voxel[1] + shift, voxel[2])
        ids, _ = far_segment_counts(seg, resolution, distance, target, offset_zyx=offset)
        assert len(ids) == far


@pytest.mark.parametrize("seed", range(6))
def test_soma_cut_against_every_covered_voxel(seed):
    """Near the cutoff in all directions, also diagonal to corners and edges."""
    from em_erl.far import SomaMask, soma_spacing, target_spacing

    rng = np.random.default_rng(seed)
    scale = np.array([(4, 8, 8), (1, 8, 3), (5, 2, 7)][seed % 3])
    res = np.array([(20.0, 9.0, 9.0), (10.0, 10.0, 10.0)][seed % 2])
    mask = np.zeros((5, 6, 6), dtype=np.uint8)
    mask[1:3, 1:4, 2:5] = mask[2:4, 2:3, 0:3] = mask[4, 5, 5] = 1
    covered = np.argwhere(np.kron(mask, np.ones(scale, dtype=np.uint8)))
    for distance in (150.0, 1000.0, 3000.0):
        spacing = soma_spacing(target_spacing(res, distance))
        points = SomaMask(mask, scale, ids=[1]).surface_points(res, spacing=spacing)
        target = SkeletonDistance(points, spacing=spacing)
        step = rng.normal(size=(20000, 3))
        step *= distance / np.linalg.norm(step, axis=1)[:, None]
        start = covered[rng.integers(0, len(covered), len(step))] * res
        query = np.rint((start + step) / res) * res
        exact = cKDTree(covered * res).query(query)[0]
        near = target.within(query, target.reach(distance))
        assert np.count_nonzero(np.abs(exact - distance) < distance / 200) > 10
        assert near[exact <= distance].all()
        assert not near[exact > distance * (1 + 1 / 3000)].any()


def test_voxel_diagonal_to_a_soma_corner():
    from em_erl.far import SomaMask, build_gt_target

    res = (20.0, 10.0, 10.0)
    graph = skel_to_erlgraph(_line_graph((0, 0, 0), (0, 0, 1), 2))
    soma = SomaMask(np.ones((1, 1, 1), np.uint8), (4, 8, 8), ids=[1])
    target = build_gt_target(graph, res, coord_resolution=res, soma=soma, distance=3000.0)
    seg = np.ones((1, 1, 1), dtype=np.uint8)
    # 2998.1 nm from covered voxel (1, 7, 7), and exactly 3000 nm from (0, 3, 3)
    for offset in ((1, 219, 219), (150 + 3, 3, 3)):
        assert len(far_segment_counts(seg, res, 3000.0, target, offset_zyx=offset, soma=soma)[0]) == 0
    assert len(far_segment_counts(seg, res, 3000.0, target, offset_zyx=(1, 221, 221), soma=soma)[0]) == 1


@pytest.mark.parametrize("resolution", [(3.3, 3.3, 3.3), (20, 8.1, 8.1)])
@pytest.mark.parametrize("start", [1, 101, 32366])
def test_physical_and_voxel_graphs_give_the_same_soma_samples(resolution, start):
    from em_erl.far import skeleton_voxel_samples

    skeletons = _line_graph((start, start, start), (start, start, start + 98), 2)
    voxel = skel_to_erlgraph(skeletons)
    physical = skel_to_erlgraph(skeletons, skeleton_resolution=resolution)
    samples = skeleton_voxel_samples(physical, coord_resolution=resolution)
    np.testing.assert_array_equal(samples, skeleton_voxel_samples(voxel))
    assert len(samples) == 99


def test_voxel_rounding_only_undoes_float32_error():
    from em_erl.erl import floor_voxel

    assert floor_voxel([1.9995, -0.5, 2.0, 7.0]).tolist() == [1, -1, 2, 7]
    index = np.arange(40000)
    for res in (8.1, 3.3, 9.0, 0.1):
        physical = (index * res).astype(np.float32)
        np.testing.assert_array_equal(floor_voxel(physical / np.float64(res)), index)


def test_offset_ids_is_exact_or_an_error():
    from em_erl.ids import offset_ids

    ids = np.array([0, 2**63 + 20, 11], dtype=np.uint64)
    assert offset_ids(ids, -10).tolist() == [0, 2**63 + 10, 1]
    assert offset_ids(ids, 2**62).tolist() == [0, 2**63 + 2**62 + 20, 2**62 + 11]
    assert offset_ids(np.zeros(2, np.uint8), -(2**70)).tolist() == [0, 0]
    for offset in (-11, -12, 2**63, 2**64, -(2**64)):
        with pytest.raises(ValueError, match="not a valid id"):
            offset_ids(ids, offset)
    with pytest.raises(ValueError, match="not a valid id"):
        offset_ids(np.array([-3]), 5)


def test_candidates_that_cannot_come_from_the_offset_are_dropped():
    seg = np.array([[[4, 5]]], dtype=np.uint64)
    top = np.array([2**64 - 1], dtype=np.uint64)  # undoing -6 would wrap it to 5
    assert len(_far_everywhere(seg, candidate_ids=top, seg_oset=-6)[0]) == 0
    with pytest.raises(ValueError, match="larger than any segment id"):
        _far_everywhere(seg, candidate_ids=[1], seg_oset=2**64)


def test_ids_from_lists_booleans_and_empty_input():
    from em_erl.ids import as_ids, common_id_dtype, isin_ids

    big = 2**63 + 5
    assert as_ids([1, np.uint64(big)]).tolist() == [1, big]
    assert as_ids([[1], [big]]).shape == (2, 1)
    assert isin_ids([1, big, big + 1], [7, big]).tolist() == [False, True, False]
    assert isin_ids([], [1, 2]).tolist() == []
    assert isin_ids(np.zeros((0, 2)), [1]).shape == (0, 2)
    assert isin_ids(np.array([True, False]), [1]).tolist() == [True, False]
    assert common_id_dtype([bool, np.uint16]) == np.uint16
    for bad in ([1.0], np.array([0.5]), ["a"]):
        with pytest.raises(TypeError, match="integers"):
            as_ids(bad)

    seg = np.array([[[1, big]]], dtype=np.uint64)
    assert _far_everywhere(seg, candidate_ids=[7, big])[0].tolist() == [big]
    assert len(_far_everywhere(seg, candidate_ids=[])[0]) == 0
    assert _far_everywhere(seg > 1)[1].tolist() == [1]
    graph = skel_to_erlgraph(_line_graph((0, 0, 0), (0, 0, 1), 2))
    score = compute_erl_score(graph, [7, 7], [], 0, far_segment_counts=([], []))
    assert score.skeleton_erl.tolist() == [1.0]
    empty = skel_to_erlgraph({})
    assert len(compute_erl_score(empty, [], None, 0).skeleton_erl) == 0


@pytest.mark.parametrize("candidates", [[1], None])
@pytest.mark.parametrize("with_soma", [False, True])
def test_layer_without_candidates_asks_for_no_distance(candidates, with_soma, monkeypatch):
    from em_erl.far import SomaMask

    seg = np.full((4, 32, 32), 2 if candidates else 0, dtype=np.uint32)
    soma = SomaMask(np.ones((4, 32, 32), np.uint8), ids=[1]) if with_soma else None
    skeleton = SkeletonDistance(np.zeros((1, 3)))
    monkeypatch.setattr(skeleton, "within", lambda *a, **k: pytest.fail("distance query"))
    ids, _ = far_segment_counts(seg, (1, 1, 1), 3.0, skeleton, candidates, soma=soma, workers=1)
    assert len(ids) == 0


@pytest.mark.parametrize("seed", range(4))
def test_sparse_candidates_are_all_counted(seed):
    """Runs that cross rows and planes, in any block shape."""
    rng = np.random.default_rng(seed)
    seg = np.repeat(rng.integers(0, 5, 400), rng.integers(1, 40, 400))[: 9 * 23 * 31]
    seg = np.resize(seg, (9, 23, 31)).astype(np.uint32)
    seg[2:4] = 3
    block = tuple(int(b) for b in rng.integers(1, 12, 3))
    skeleton = SkeletonDistance(np.array([[4.0, 11.0, 15.0]]))
    got = far_segment_counts(seg, (1, 1, 1), 8.0, skeleton, [3, 4], block_size=block)
    vox = np.argwhere(np.isin(seg, [3, 4]))
    far = np.linalg.norm(vox - [4, 11, 15], axis=1) > 8
    expected = np.unique(seg[tuple(vox[far].T)], return_counts=True)
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])


def test_segment_counts_file_keeps_its_key(tmp_path):
    from em_erl.far import read_segment_counts, read_segment_counts_key, write_segment_counts

    path = str(tmp_path / "counts.h5")
    write_segment_counts(path, np.array([2**60 + 1], np.uint64), [3], key="a")
    assert read_segment_counts_key(path) == "a"
    assert read_segment_counts(path, key="a")[0].tolist() == [2**60 + 1]
    with pytest.raises(ValueError, match="other inputs"):
        read_segment_counts(path, key="b")
    assert read_segment_counts_key(str(tmp_path / "missing.h5")) == ""


@pytest.mark.parametrize("offset", [(0, 0, 0), (-3, -9, 5), (2, 7, -12)])
def test_chunk_reaching_past_the_soma_mask(offset):
    from em_erl.far import SomaMask

    seg = np.ones((4, 30, 30), dtype=np.uint8)
    scale = (4, 8, 8)
    skeleton = SkeletonDistance(np.zeros((1, 3)))
    vox = np.argwhere(seg) + offset
    for shape in ((1, 1, 1), (1, 2, 1), (3, 1, 5)):
        soma = SomaMask(np.ones(shape, np.uint8), scale, ids=[1])
        body = np.all((vox >= 0) & (vox < np.multiply(shape, scale)), axis=1)
        far = (np.linalg.norm(vox, axis=1) > 5) & ~body
        for block in (None, (1, 1, 1), (2, 5, 7)):
            _, counts = far_segment_counts(
                seg, (1, 1, 1), 5.0, skeleton, offset_zyx=offset, soma=soma, block_size=block
            )
            assert counts.tolist() == [far.sum()]


def _parallel_case():
    """Two GT neurites 40 apart. Segment 1 follows skeleton 0, then a branch no GT
    annotates runs beside skeleton 1, whose own segment is 2."""
    a = _line_graph((0, 0, 0), (0, 0, 29), 30)["0"]
    b = _line_graph((0, 40, 0), (0, 40, 29), 30)["0"]
    graph = skel_to_erlgraph({"0": a, "1": b})
    seg = np.zeros((1, 44, 30), dtype=np.uint64)
    seg[0, 0, :] = 1
    seg[0, 40, :] = 2
    seg[0, 38, :] = 1  # 38 from skeleton 0, 2 from skeleton 1
    lut = np.repeat(np.array([1, 2], dtype=np.uint64), 30)
    return graph, seg, lut


def _far_per_skeleton(graph, seg, lut, distance, mask=None, scale=(1, 1, 1), chunks=1, **kwargs):
    from em_erl.far import SkeletonTargets, SomaMask, skeleton_far_counts_volume
    from em_erl.far import skeleton_target_arrays

    soma = None if mask is None else SomaMask(mask, scale)
    arrays = skeleton_target_arrays(graph, (1, 1, 1), distance, soma=soma, **kwargs)
    targets = SkeletonTargets(arrays, graph.node_skeleton_index, lut, soma=soma)
    return skeleton_far_counts_volume(seg, (1, 1, 1), distance, targets, chunk_num=chunks)


def test_merge_beside_another_gt_skeleton_is_far():
    graph, seg, lut = _parallel_case()
    far = _far_per_skeleton(graph, seg, lut, 5.0)
    assert [x.tolist() for x in far] == [[1], [30], [0]]
    score = compute_erl_score(graph, lut, None, 0, far_segment_counts=far, verbose=True)
    np.testing.assert_allclose(score.skeleton_erl, [0, 29])
    assert score.skeleton_score[0].merged_far.tolist() == [1]
    assert len(score.skeleton_score[1].merged_far) == 0


def test_another_skeletons_soma_does_not_hide_a_merge():
    graph, seg, lut = _parallel_case()
    mask = np.zeros(seg.shape, dtype=np.uint16)
    mask[0, 36:44, :] = 7  # the cell body of skeleton 1
    mask[0, :3, :] = 6  # the cell body of skeleton 0, wider than the cut
    seg[0, :3, :] = 1
    far = _far_per_skeleton(graph, seg, lut, 1.0, mask=mask, soma_min_hits=5)
    assert [x.tolist() for x in far] == [[1], [30], [0]]


def test_far_is_judged_per_skeleton_and_segment():
    """Both skeletons lie on segment 1, but it is far from skeleton 0 only."""
    graph, _, _ = _parallel_case()
    lut = np.ones(60, dtype=np.uint64)
    lut[33:] = 2  # skeleton 1 grazes segment 1 with 3 nodes, below merge_threshold
    far = (np.array([1], np.uint64), np.array([99]), np.array([1]))
    np.testing.assert_allclose(
        compute_erl_score(graph, lut, None, 5, far_segment_counts=far).skeleton_erl,
        compute_erl_score(graph, lut, None, 5).skeleton_erl,
    )
    far = (far[0], far[1], np.array([0]))
    assert compute_erl_score(graph, lut, None, 5, far_segment_counts=far).skeleton_erl[0] == 0


@pytest.mark.parametrize("seed", range(4))
def test_per_skeleton_counts_match_brute_force(seed):
    """Every (skeleton, segment) pair against its own polyline and its own soma, in slabs."""
    rng = np.random.default_rng(seed)
    seg = rng.integers(0, 5, size=(5, 6, 7)).astype(np.uint64).repeat(4, 0).repeat(6, 1).repeat(5, 2)
    ends = rng.integers(0, seg.shape, size=(3, 2, 3))
    ends[:, 0, 0], ends[:, 1, 0] = 0, 19
    graph = skel_to_erlgraph({str(i): _line_graph(a, b, 9)["0"] for i, (a, b) in enumerate(ends)})
    lut = seg[tuple(graph.get_nodes_position().T)]
    # Touching instances: each one's surface must be sampled at the contact too.
    mask = rng.integers(1, 4, size=(5, 6, 7)).astype(np.uint16)
    mask[rng.random(mask.shape) < 0.8] = 0
    scale, distance = (4, 6, 5), 6.0
    far = _far_per_skeleton(
        graph, seg, lut, distance, mask=mask, scale=scale, soma_min_hits=2, chunks=3
    )
    full = np.kron(mask, np.ones(scale, dtype=np.uint16))
    expected = []
    for k in range(3):
        one = skel_to_erlgraph({"0": _line_graph(*ends[k], 9)["0"]})
        from em_erl.far import skeleton_voxel_samples

        hit, num = np.unique(full[tuple(skeleton_voxel_samples(one).T)], return_counts=True)
        body = np.argwhere(np.isin(full, hit[(num >= 2) & (hit > 0)]))
        for s in np.unique(lut[graph.node_skeleton_index == k]):
            vox = np.argwhere(seg == s).astype(float)
            count = int((_exact_distance(vox, one, (1, 1, 1), body) > distance).sum())
            if s and count:
                expected.append((int(s), count, k))
    got = list(zip(*[x.tolist() for x in far]))
    assert len(expected) > 0
    # The cut may move outward by distance / 3000, which no voxel distance here falls in.
    assert sorted(got) == sorted(expected)


@pytest.mark.parametrize("spacing", [None, 4.0])
def test_touching_cell_bodies_keep_their_own_surfaces(spacing):
    from em_erl.far import SomaMask

    mask = np.zeros((4, 5, 8), dtype=np.uint16)
    mask[:3, 1:4, 1:4], mask[1:, 1:4, 4:7] = 1, 2
    both = SomaMask(mask, (2, 3, 3), ids=[1, 2])
    points, ids = both.surface_points((1, 1, 1), spacing=spacing, return_ids=True)
    for i in (1, 2):
        alone = both.with_ids([i]).surface_points((1, 1, 1), spacing=spacing)
        assert sorted(points[ids == i].tolist()) == sorted(alone.tolist())
