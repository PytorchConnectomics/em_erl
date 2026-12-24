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


    # Points sit on the outer seg voxels of the instance, facing out of it.
    surf = soma.surface_points((1, 1, 1))
    inside = np.pad(np.kron(mask == 7, np.ones((2, 2, 2), dtype=bool)), 1)
    assert len(surf) > 0
    lo, hi = np.floor(surf).astype(int) + 1, np.ceil(surf).astype(int) + 1
    assert inside[tuple(lo.T)].all() and inside[tuple(hi.T)].all()
    exposed = sum(
        np.sum(inside & ~np.roll(inside, d, axis=ax)) for ax in range(3) for d in (-1, 1)
    )
    assert len(surf) * 4 == exposed  # each 2x2 mask-voxel face gives one point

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
    target = build_gt_target(graph, res, coord_resolution=res, soma=soma)

    distance = 90.0
    candidates = np.array([BIG + 1, BIG + 3], dtype=np.uint64)
    got = far_segment_counts(
        seg, res, distance, target, candidates, offset, soma=soma, workers=workers
    )
    vox = np.argwhere(np.isin(seg, candidates))
    points = np.vstack(
        [densify_skeleton_points(graph, 9.0, coord_resolution=res), soma.surface_points(res)]
    )
    far = cdist((vox + offset) * res, points).min(axis=1) > distance
    far &= ~soma.inside(vox + offset)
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
    assert target_spacing((20, 9, 9), 100.0) == 9.0
    # Worst case: beside the middle of a gap.
    assert np.hypot(distance, spacing / 2) - distance <= distance / 20000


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
        seg, candidate_ids=np.array([2**63 + 10], np.uint64), seg_oset=10
    )
    assert (ids.tolist(), counts.tolist()) == ([2**63 + 10], [1])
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
