import itertools
import os
from pathlib import Path
import shlex
import shutil
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from em_erl.erl import skel_to_erlgraph
from em_erl.eval import compute_segment_lut, score_graph_with_lut
from em_erl.io import write_h5
from examples import eval_volume_chunk as vec


def _write_skeleton_h5(path, vertices, edges):
    with h5py.File(path, "w") as handle:
        group = handle.create_group("17")
        group.create_dataset("vertices", data=vertices)
        group.create_dataset("edges", data=edges)


def _make_chunk_fixture(tmp_path):
    factor = [3, 4, 5]
    z_range = [1, 2]
    y_range = [1, 2]
    x_range = [1, 2]
    shape = (
        (max(z_range) + 1) * factor[0],
        (max(y_range) + 1) * factor[1],
        (max(x_range) + 1) * factor[2],
    )

    zz, yy, xx = np.indices(shape, dtype=np.uint32)
    volume = (
        (zz * np.uint32(100003) + yy * np.uint32(1009) + xx * np.uint32(9176) + 37)
        % np.uint32(1000003)
    ).astype(np.uint32)
    volume += np.uint32(1000)

    vertices = np.array(
        [
            [6, 8, 10],
            [3, 4, 5],
            [8, 11, 14],
            [5, 7, 9],
            [6, 7, 9],
            [4, 8, 5],
            [5, 4, 10],
        ],
        dtype=np.float32,
    )
    edges = np.array(
        [
            [1, 3],
            [3, 4],
            [0, 2],
            [5, 0],
            [6, 1],
        ],
        dtype=np.uint32,
    )
    same_label = np.uint32(733331)
    volume[tuple(vertices[1].astype(int))] = same_label
    volume[tuple(vertices[3].astype(int))] = same_label

    seg_path_format = str(tmp_path / "seg" / "%04d" / "%d_%d.h5")
    for z, y, x in itertools.product(z_range, y_range, x_range):
        z0 = z * factor[0]
        y0 = y * factor[1]
        x0 = x * factor[2]
        chunk = volume[
            z0 : z0 + factor[0],
            y0 : y0 + factor[1],
            x0 : x0 + factor[2],
        ]
        write_h5(seg_path_format % (z, y, x), chunk)

    skeleton_path = tmp_path / "skeletons.h5"
    _write_skeleton_h5(skeleton_path, vertices, edges)

    cfg = vec.build_config(
        config_data={
            "eval_volume_chunk": {
                "seg_path_format": seg_path_format,
                "z_range": "1,3,1",
                "y_range": y_range,
                "x_range": x_range,
                "factor": factor,
                "gt_skeleton": str(skeleton_path),
                "workflow_root": str(tmp_path / "workflow"),
                "merge_threshold": 50,
                "backend": "multiprocess",
                "num_workers": 1,
            }
        }
    )
    return cfg, volume


@pytest.mark.parametrize("num_workers", [1, 2])
def test_chunked_lut_matches_monolithic_and_erl(tmp_path, num_workers):
    cfg, volume = _make_chunk_fixture(tmp_path)
    graph = vec.init_workflow(cfg)

    vec.run_chunks_local(cfg, num_workers=num_workers)
    combined_lut, chunk_score = vec.reduce_and_score(
        cfg,
        do_reduce=True,
        do_score=True,
    )
    expected_lut, _ = compute_segment_lut(volume, graph.get_nodes_position(None))
    expected_score = score_graph_with_lut(
        graph,
        expected_lut,
        merge_threshold=cfg["merge_threshold"],
    )

    assert len(combined_lut) == graph.num_nodes
    np.testing.assert_array_equal(combined_lut, expected_lut)
    np.testing.assert_allclose(chunk_score.erl, expected_score.erl)
    np.testing.assert_allclose(chunk_score.skeleton_erl, expected_score.skeleton_erl)


def test_chunk_index_key_roundtrip_and_single_chunk_output(tmp_path):
    cfg, _ = _make_chunk_fixture(tmp_path)
    vec.init_workflow(cfg)
    chunks = vec.build_chunk_list(cfg)

    for index, key in enumerate(chunks):
        assert vec.chunk_index_to_key(cfg, index) == key
        assert vec.chunk_key_to_index(cfg, key) == index

    index = 5
    key = vec.chunk_index_to_key(cfg, index)
    expected_path = Path(vec.partial_lut_path(cfg, key))
    vec.run_chunk(cfg, chunk_index=index)

    written = sorted((Path(cfg["workflow_root"]) / "lut").glob("*.h5"))
    assert written == [expected_path]


def test_wait_complete_and_stall_reports_missing_chunk(tmp_path):
    cfg, _ = _make_chunk_fixture(tmp_path)
    vec.init_workflow(cfg)
    vec.run_chunks_local(cfg, num_workers=1)

    assert vec.wait_for_completion(cfg, stall_timeout=0.05, poll_interval=0.01)

    missing_key = vec.chunk_index_to_key(cfg, 3)
    missing_path = vec.partial_lut_path(cfg, missing_key)
    Path(missing_path).unlink()

    with pytest.raises(vec.WaitTimeoutError) as exc:
        vec.wait_for_completion(cfg, stall_timeout=0.03, poll_interval=0.01)

    message = str(exc.value)
    assert "chunk 3" in message
    assert missing_path in message


def test_reduce_length_matches_num_nodes(tmp_path):
    cfg, _ = _make_chunk_fixture(tmp_path)
    graph = vec.init_workflow(cfg)
    vec.run_chunks_local(cfg, num_workers=1)

    combined_lut, _ = vec.reduce_and_score(cfg, do_reduce=True, do_score=False)

    assert len(combined_lut) == graph.num_nodes


def test_build_sbatch_script_contains_array_and_worker_command(tmp_path):
    cfg, _ = _make_chunk_fixture(tmp_path)
    config_path = tmp_path / "eval_volume_chunk.yaml"
    script = vec.build_sbatch_script(cfg, config_path=config_path)
    n_chunks = len(vec.build_chunk_list(cfg))

    assert f"--array=0-{n_chunks - 1}" in script
    assert "--chunk-index $SLURM_ARRAY_TASK_ID" in script


def test_config_block_and_overrides_are_normalized(tmp_path):
    cfg, _ = _make_chunk_fixture(tmp_path)
    updated = vec.build_config(
        config_data={"eval_volume_chunk": cfg},
        overrides=["merge_threshold=25", "slurm.mem=4G", "backend=slurm"],
    )

    assert updated["z_range"] == [1, 2]
    assert updated["factor"] == [3, 4, 5]
    assert updated["merge_threshold"] == 25
    assert updated["backend"] == "slurm"
    assert updated["slurm"]["mem"] == "4G"


def _whole_block_far(graph, lut, volume, resolution, distance, **soma):
    """Far counts of volume[3:9, 4:12, 5:15] in one call."""
    from em_erl.far import SkeletonTargets, skeleton_far_counts, skeleton_target_arrays

    arrays = skeleton_target_arrays(
        graph, resolution, distance, coord_resolution=resolution, **soma
    )
    targets = SkeletonTargets(arrays, graph.node_skeleton_index, lut, soma=soma.get("soma"))
    block = volume[3:9, 4:12, 5:15]
    return skeleton_far_counts(block, resolution, distance, targets, offset_zyx=(3, 4, 5))


@pytest.mark.parametrize("num_workers", [1, 2])
def test_far_stage_matches_monolithic_far_counts(tmp_path, num_workers):
    cfg, volume = _make_chunk_fixture(tmp_path)
    volume = _use_coherent_segments(cfg, volume)
    cfg = vec.build_config(
        config_data={"eval_volume_chunk": cfg},
        overrides=["far_merge_distance=12", "resolution=10,4,4", "merge_threshold=0"],
    )
    assert cfg["resolution"] == [10.0, 4.0, 4.0]
    graph = vec.init_workflow(cfg)
    vec.run_chunks_local(cfg, num_workers=1)
    lut, _ = vec.reduce_and_score(cfg, do_reduce=True, do_score=False)

    with pytest.raises(FileNotFoundError):
        vec.reduce_and_score(cfg, do_reduce=False, do_score=True)

    vec.run_chunks_local(cfg, num_workers=num_workers, stage="far")
    assert vec.wait_for_completion(cfg, stall_timeout=0.05, poll_interval=0.01, stage="far")
    _, chunk_score = vec.reduce_and_score(cfg, do_reduce=False, do_score=True)

    # The chunks tile volume[3:9, 4:12, 5:15].
    expected_far = _whole_block_far(graph, lut, volume, cfg["resolution"], 12.0)
    got_far = vec.accumulate_skeleton_counts(
        vec.read_skeleton_counts(vec.partial_far_path(cfg, key))
        for key in vec.build_chunk_list(cfg)
    )
    assert len(expected_far[0]) > 0
    np.testing.assert_array_equal(got_far, expected_far)

    expected_score = score_graph_with_lut(
        graph, lut, merge_threshold=0, far_segment_counts=expected_far
    )
    np.testing.assert_allclose(chunk_score.skeleton_erl, expected_score.skeleton_erl)


def test_far_needs_resolution_and_sbatch_passes_flag(tmp_path):
    cfg, _ = _make_chunk_fixture(tmp_path)
    with pytest.raises(ValueError, match="resolution"):
        vec.build_config(
            config_data={"eval_volume_chunk": cfg},
            overrides=["far_merge_distance=3000"],
        )
    script = vec.build_sbatch_script(cfg, config_path=tmp_path / "c.yaml", stage="far")
    assert "--chunk-index $SLURM_ARRAY_TASK_ID --far" in script


def test_far_stage_with_soma_mask_matches_monolithic(tmp_path):
    from em_erl.far import SomaMask, skeleton_voxel_samples

    cfg, volume = _make_chunk_fixture(tmp_path)
    volume = _use_coherent_segments(cfg, volume)
    # coarse soma mask (scale 3,4,5 = one chunk per mask voxel) over the volume
    mask = np.zeros((3, 3, 3), dtype=np.uint16)
    mask[2, 2, 2] = 5  # holds gt vertices [6, 8, 10] and [8, 11, 14]
    mask[1, 1, 1] = 6  # holds gt vertices [3, 4, 5] and [5, 7, 9]
    mask[2, 0, 0] = 8  # no gt vertex
    mask_path = tmp_path / "soma.h5"
    write_h5(str(mask_path), mask)
    cfg = vec.build_config(
        config_data={"eval_volume_chunk": cfg},
        overrides=[
            "far_merge_distance=2",
            "resolution=1,1,1",
            "merge_threshold=0",
            f"soma_mask={mask_path}",
            "soma_scale=3,4,5",
            "soma_min_hits=1",
        ],
    )
    graph = vec.init_workflow(cfg)
    target = np.load(vec.far_target_path(cfg))
    # selected from edges sampled every voxel: the edge [6,7,9]-[5,4,10]... may
    # cross other cells, so compare with the same selection done directly.
    expected_ids, _ = SomaMask(mask, scale=(3, 4, 5)).select_from_nodes(
        skeleton_voxel_samples(graph)
    )
    np.testing.assert_array_equal(np.unique(target["soma_ids"]), expected_ids)
    assert {5, 6} <= set(expected_ids.tolist()) and 8 not in expected_ids

    vec.run_chunks_local(cfg, num_workers=1)
    lut, _ = vec.reduce_and_score(cfg, do_reduce=True, do_score=False)
    vec.run_chunks_local(cfg, num_workers=2, stage="far")
    got = vec.accumulate_skeleton_counts(
        vec.read_skeleton_counts(vec.partial_far_path(cfg, key))
        for key in vec.build_chunk_list(cfg)
    )

    soma = SomaMask(mask, scale=(3, 4, 5))
    expected = _whole_block_far(
        graph, lut, volume, (1, 1, 1), 2.0, soma=soma, soma_min_hits=1
    )
    assert len(expected[0]) > 0
    np.testing.assert_array_equal(got, expected)


def _use_coherent_segments(cfg, volume, shift=0):
    """Rewrite the chunks with four long segments, so that candidates have far voxels."""
    _, yy, xx = np.indices(volume.shape)
    volume = (1 + (yy // 6) % 2 + 2 * ((xx // 8) % 2)).astype(np.uint64) + np.uint64(shift)
    factor = np.array(cfg["factor"])
    for key in vec.build_chunk_list(cfg):
        lo = np.array(key) * factor
        chunk = volume[tuple(slice(a, b) for a, b in zip(lo, lo + factor))]
        write_h5(cfg["seg_path_format"] % key, chunk)
    return volume


def _score_far(cfg):
    vec.run_chunks_local(cfg, num_workers=1, stage="far")
    vec.reduce_and_score(cfg, do_reduce=False, do_score=True)
    return vec.accumulate_skeleton_counts(
        vec.read_skeleton_counts(vec.partial_far_path(cfg, key))
        for key in vec.build_chunk_list(cfg)
    )


def test_changed_settings_never_reuse_far_results(tmp_path):
    base, volume = _make_chunk_fixture(tmp_path)
    _use_coherent_segments(base, volume)

    def config(*overrides):
        return vec.build_config(
            config_data={"eval_volume_chunk": base},
            overrides=["resolution=10,4,4", "merge_threshold=0", *overrides],
        )

    near, wide = config("far_merge_distance=10"), config("far_merge_distance=25")
    vec.init_workflow(near)
    vec.run_chunks_local(near, num_workers=1)
    vec.reduce_and_score(near, do_reduce=True)
    first = _score_far(near)
    paths = [vec.partial_far_path(near, key) for key in vec.build_chunk_list(near)]
    stamps = [Path(p).stat().st_mtime_ns for p in paths]
    _score_far(near)
    assert [Path(p).stat().st_mtime_ns for p in paths] == stamps  # unchanged: reused

    Path(paths[0]).write_bytes(b"")  # a broken file is recomputed, not fatal
    np.testing.assert_array_equal(_score_far(near)[1], first[1])

    with pytest.raises(FileNotFoundError, match="far counts incomplete"):
        vec.reduce_and_score(wide, do_reduce=False, do_score=True)
    assert _score_far(wide)[1].sum() < first[1].sum()

    # A soma mask over the whole volume leaves nothing far.
    mask_path = tmp_path / "soma.h5"
    write_h5(str(mask_path), np.ones((9, 12, 15), dtype=np.uint8))
    soma = config("far_merge_distance=10", f"soma_mask={mask_path}", "soma_min_hits=1")
    assert len(_score_far(soma)[0]) == 0

    # A different LUT means different candidates.
    lut = vec.read_vol(vec.combined_lut_path(near))
    key = vec.read_h5_key(vec.combined_lut_path(near))
    write_h5(vec.combined_lut_path(near), np.zeros_like(lut), key=key)
    assert len(_score_far(near)[0]) == 0


def test_far_volume_rescores_without_counting_again(tmp_path):
    base, volume = _make_chunk_fixture(tmp_path)
    _use_coherent_segments(base, volume)

    def config(*overrides):
        return vec.build_config(
            config_data={"eval_volume_chunk": base},
            overrides=["resolution=10,4,4", "merge_threshold=1", *overrides],
        )

    plain = config("far_merge_distance=10")
    vec.init_workflow(plain)
    vec.run_chunks_local(plain, num_workers=1)
    vec.reduce_and_score(plain, do_reduce=True)
    counts = _score_far(plain)
    largest = int(counts[1].max()) * 160  # voxel volume 10 * 4 * 4

    def erl(cfg):  # raises if a far file does not match the config
        return vec.reduce_and_score(cfg, do_reduce=False, do_score=True)[1].skeleton_erl[0]

    lut = vec.read_vol(vec.combined_lut_path(plain))
    graph = vec.ERLGraph.from_npz(vec.graph_path(plain))
    without_far = score_graph_with_lut(graph, lut, merge_threshold=1).skeleton_erl[0]
    assert erl(plain) < without_far
    assert erl(config("far_merge_distance=10", f"far_merge_volume={largest}")) == without_far
    assert erl(config("far_merge_distance=10", f"far_merge_volume={largest - 1}")) < without_far
    assert erl(config("far_merge_distance=10", "far_merge_volume=0")) == erl(plain)

    with pytest.raises(ValueError, match="far_merge_volume needs far_merge_distance"):
        config("far_merge_volume=100")
    with pytest.raises(ValueError, match="far merge volume"):
        config("far_merge_distance=10", "far_merge_volume=-1")


def test_64_bit_ids_survive_the_chunked_workflow(tmp_path):
    cfg, volume = _make_chunk_fixture(tmp_path)
    volume = _use_coherent_segments(cfg, volume, shift=2**60)
    cfg = vec.build_config(
        config_data={"eval_volume_chunk": cfg},
        overrides=["far_merge_distance=5", "resolution=10,4,4", "merge_threshold=0"],
    )
    graph = vec.init_workflow(cfg)
    vec.run_chunks_local(cfg, num_workers=1)
    lut, _ = vec.reduce_and_score(cfg, do_reduce=True)
    pts = graph.get_nodes_position(None)
    np.testing.assert_array_equal(lut, volume[tuple(pts.T)])
    mono, _ = compute_segment_lut(volume, pts)
    np.testing.assert_array_equal(mono, lut)
    ids, _, _ = _score_far(cfg)
    assert len(ids) > 0 and np.all(ids > 2**60)


def test_file_stamp_sees_changes_inside_a_directory(tmp_path):
    chunk = tmp_path / "soma.zarr" / "main" / "0.0.0"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b"a")
    before = vec._file_stamp(str(tmp_path / "soma.zarr"))
    chunk.write_bytes(b"ab")
    assert vec._file_stamp(str(tmp_path / "soma.zarr")) != before


def _shuffled_workflow(tmp_path, **settings):
    """Skeletons whose nodes are in random order, on an isotropic unit-size volume.

    Returns the config, the volume and the path of the volume in one file.
    """
    rng = np.random.default_rng(0)
    volume = np.ones((8, 24, 48), dtype=np.uint64)
    volume[:, 8:16], volume[:, 16:] = 2, 3
    volume += np.uint64(2**60)
    volume[:, :, 24:] = 0
    volume[:, :, 36:] = 2**60 + 2  # away from every skeleton: a far merge
    skeletons = {}
    for i, y in enumerate((3, 11, 19), start=1):
        line = np.stack([np.arange(16) // 2, np.full(16, y), np.arange(4, 20)], axis=1)
        order = rng.permutation(16)
        rank = np.argsort(order)
        edges = np.stack([rank[:-1], rank[1:]], axis=1)
        skeletons[i] = SimpleNamespace(vertices=line[order], edges=edges)
    graph = skel_to_erlgraph(skeletons)
    graph.save_npz(tmp_path / "gt.npz")
    seg_path_format = str(tmp_path / "seg" / "%d_%d_%d.h5")
    for z, y, x in itertools.product(range(2), repeat=3):
        tile = volume[4 * z : 4 * z + 4, 12 * y : 12 * y + 12, 24 * x : 24 * x + 24]
        write_h5(seg_path_format % (z, y, x), tile)
    whole = tmp_path / "whole.h5"
    write_h5(whole, volume)
    cfg = {
        "seg_path_format": seg_path_format,
        "z_range": [0, 1],
        "y_range": [0, 1],
        "x_range": [0, 1],
        "factor": [4, 12, 24],
        "gt_graph": str(tmp_path / "gt.npz"),
        "workflow_root": str(tmp_path / "workflow"),
        "merge_threshold": 0,
        "far_merge_distance": 10,
        "resolution": [1, 1, 1],
        **settings,
    }
    return vec.normalize_config(cfg), volume, whole


def _run_all(cfg, init=True):
    if init:
        vec.init_workflow(cfg)
    vec.run_chunks_local(cfg)
    vec.reduce_and_score(cfg)
    vec.run_chunks_local(cfg, stage="far")
    return vec.reduce_and_score(cfg, do_reduce=False, do_score=True)


def test_shuffled_nodes_score_like_the_monolithic_evaluation(tmp_path):
    from examples.eval_volume import run_volume_eval

    cfg, volume, whole = _shuffled_workflow(tmp_path)
    lut, score = _run_all(cfg)
    pts = np.load(cfg["gt_graph"])["node_coords_zyx"].astype(int)
    np.testing.assert_array_equal(lut, volume[tuple(pts.T)])
    mono = run_volume_eval(
        str(whole), cfg["gt_graph"], cfg["resolution"], far_merge_distance=10, verbose=True
    )
    assert mono.merged_far.tolist() == [2**60 + 2]
    np.testing.assert_allclose(score.skeleton_erl, mono.skeleton_erl)
    assert np.count_nonzero(score.skeleton_erl) == 2


def test_lut_files_without_the_current_key_are_not_used(tmp_path):
    cfg, volume, _ = _shuffled_workflow(tmp_path)
    graph = vec.init_workflow(cfg)
    # What the version before the node order fix left behind: values, but no key.
    for path in vec.expected_partial_lut_paths(cfg):
        write_h5(path, [np.ones(graph.num_nodes, bool), np.full(graph.num_nodes, 9)], ["ind", "val"])
    write_h5(vec.combined_lut_path(cfg), np.full(graph.num_nodes, 9))
    with pytest.raises(FileNotFoundError, match="out of date"):
        vec.reduce_and_score(cfg)
    for action in (
        lambda: vec.reduce_and_score(cfg, do_reduce=False, do_score=True),
        lambda: vec.run_far_chunk(cfg, chunk_index=0),
    ):
        with pytest.raises(ValueError, match="--reduce again"):
            action()
    lut, _ = _run_all(cfg, init=False)
    assert set(lut.tolist()) == {2**60 + 1, 2**60 + 2, 2**60 + 3}


def test_changed_seg_oset_gives_the_result_of_a_fresh_root(tmp_path):
    cfg, _, _ = _shuffled_workflow(tmp_path)
    _run_all(cfg)
    cfg["seg_oset"] = 100
    lut, score = _run_all(cfg)
    fresh_lut, fresh = _run_all(dict(cfg, workflow_root=str(tmp_path / "fresh")))
    np.testing.assert_array_equal(lut, fresh_lut)
    assert lut.min() == 2**60 + 101
    np.testing.assert_array_equal(score.skeleton_erl, fresh.skeleton_erl)


def test_larger_grid_keeps_partial_luts_but_not_the_combined_one(tmp_path):
    cfg, _, _ = _shuffled_workflow(tmp_path)
    small = dict(cfg, z_range=[0])
    _run_all(small)
    first = vec.partial_lut_path(cfg, (0, 0, 0))
    stamp = Path(first).stat().st_mtime_ns
    with pytest.raises(ValueError, match="--reduce again"):
        vec.far_counts_key(cfg)
    lut, _ = _run_all(cfg, init=False)
    assert np.all(lut != 0)
    assert Path(first).stat().st_mtime_ns == stamp


def _soma_files(tmp_path):
    whole, none = tmp_path / "soma.h5", tmp_path / "no_soma.h5"
    write_h5(whole, np.ones((8, 24, 48), dtype=np.uint8))
    write_h5(none, np.zeros((8, 24, 48), dtype=np.uint8))
    return whole, none


def test_target_replaced_by_another_job_is_not_used(tmp_path, monkeypatch):
    whole, _ = _soma_files(tmp_path)
    cfg, _, _ = _shuffled_workflow(tmp_path, soma_mask=str(whole), soma_min_hits=1)
    expected = _run_all(cfg)[1].skeleton_erl  # the soma covers everything: nothing far
    other = dict(cfg, soma_min_hits=10**6)
    build, calls = vec._build_far_target, []

    def interleave(run_cfg, *args):
        out = build(run_cfg, *args)
        if not calls:
            calls.append(1)
            vec.build_far_target(other)  # the other job publishes its target now
        return out

    fresh = dict(cfg, workflow_root=str(tmp_path / "fresh"))
    other["workflow_root"] = fresh["workflow_root"]
    vec.init_workflow(fresh)
    vec.run_chunks_local(fresh)
    vec.reduce_and_score(fresh)
    Path(vec.far_target_path(fresh)).unlink()
    vec._FAR_CACHE.clear()
    monkeypatch.setattr(vec, "_build_far_target", interleave)
    vec.run_chunks_local(fresh, stage="far")
    assert calls
    _, score = vec.reduce_and_score(fresh, do_reduce=False, do_score=True)
    np.testing.assert_array_equal(score.skeleton_erl, expected)
    assert np.count_nonzero(expected) == 3


def test_counts_replaced_by_another_job_are_not_scored(tmp_path, monkeypatch):
    cfg, _, _ = _shuffled_workflow(tmp_path)
    _run_all(cfg)
    read = vec.read_skeleton_counts

    def interleave(path, **kwargs):
        vec.run_chunks_local(dict(cfg, far_merge_distance=100), stage="far")
        return read(path, **kwargs)

    monkeypatch.setattr(vec, "read_skeleton_counts", interleave)
    with pytest.raises(ValueError, match="other inputs"):
        vec.reduce_and_score(cfg, do_reduce=False, do_score=True)


def test_graph_replaced_while_mapping_never_reaches_the_score(tmp_path, monkeypatch):
    cfg, _, _ = _shuffled_workflow(tmp_path)
    vec.init_workflow(cfg)
    other = skel_to_erlgraph(
        {1: SimpleNamespace(vertices=np.array([[0, 0, 0], [0, 0, 5]]), edges=np.array([[0, 1]]))}
    )
    compute, calls = vec.compute_segment_lut_tile_zyx, []

    def interleave(*args, **kwargs):
        if not calls:
            calls.append(1)
            other.save_npz(vec.graph_path(cfg))
            write_h5(vec.vertices_path(cfg), other.get_nodes_position(None))
        return compute(*args, **kwargs)

    monkeypatch.setattr(vec, "compute_segment_lut_tile_zyx", interleave)
    vec.run_chunks_local(cfg)
    with pytest.raises(FileNotFoundError, match="missing 8/8"):
        vec.reduce_and_score(cfg)


def test_soma_mask_replaced_during_the_run(tmp_path, monkeypatch):
    whole, none = _soma_files(tmp_path)
    cfg, _, _ = _shuffled_workflow(tmp_path, soma_mask=str(whole), soma_min_hits=1)
    vec.init_workflow(cfg)
    vec.run_chunks_local(cfg)
    vec.reduce_and_score(cfg)

    def replace_mask():
        stat = whole.stat()
        new = tmp_path / "new.h5"
        shutil.copy(none, new)
        os.utime(new, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        os.replace(new, whole)

    before = vec._file_stamp(str(whole))
    count = vec.skeleton_far_counts

    def interleave(*args, **kwargs):
        out = count(*args, **kwargs)
        replace_mask()
        return out

    monkeypatch.setattr(vec, "skeleton_far_counts", interleave)
    with pytest.raises(RuntimeError, match="changed while it was read"):
        vec.run_far_chunk(cfg, chunk_index=0)
    assert not Path(vec.partial_far_path(cfg, (0, 0, 0))).exists()
    assert vec._file_stamp(str(whole))[:2] == before[:2]  # same size and mtime

    monkeypatch.undo()
    _, score = _run_all(cfg, init=False)
    assert np.count_nonzero(score.skeleton_erl) == 2  # the empty mask excuses nothing

    build = vec.skeleton_target_arrays
    monkeypatch.setattr(
        vec, "skeleton_target_arrays", lambda *a, **k: (build(*a, **k), replace_mask())[0]
    )
    with pytest.raises(RuntimeError, match="changed while it was read"):
        vec.build_far_target(cfg)


def test_fractional_nodes_map_and_reduce_alike(tmp_path):
    """gt_vertices.h5 of an older version may round a node to another voxel."""
    cfg, _, _ = _shuffled_workflow(tmp_path)
    graph = vec.init_workflow(cfg)
    write_h5(vec.vertices_path(cfg), graph.get_nodes_position(None) + 1)
    lut, _ = _run_all(cfg, init=False)
    assert np.all(lut != 0)


def test_far_target_path_is_still_returned(tmp_path):
    cfg, _, _ = _shuffled_workflow(tmp_path)
    vec.init_workflow(cfg)
    assert vec.build_far_target(cfg) == vec.far_target_path(cfg)


@pytest.mark.parametrize("stage", [[], ["--far"]])
def test_wait_never_submits(tmp_path, monkeypatch, stage):
    yaml = pytest.importorskip("yaml")
    cfg, _, _ = _shuffled_workflow(tmp_path, backend="slurm")
    _run_all(cfg)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"eval_volume_chunk": cfg}))
    submitted = []
    monkeypatch.setattr(vec, "submit_sbatch", lambda *a, **k: submitted.append(a))
    args = ["--config", str(config_path), "--wait", "--wait-timeout", "5", *stage]
    assert vec.main(args) == 0
    assert submitted == []
    assert vec.main(args[:2] + stage) == 0
    assert len(submitted) == 1


def test_sbatch_workers_get_the_same_config(tmp_path):
    yaml = pytest.importorskip("yaml")
    cfg, _, _ = _shuffled_workflow(tmp_path)
    config_path = tmp_path / "my config.yaml"
    config_path.write_text(yaml.safe_dump({"eval_volume_chunk": cfg}))
    overrides = ["far_merge_distance=9", f"workflow_root={tmp_path}/a b; $HOME"]
    submitted = vec.build_config(config_path, overrides)
    script = vec.build_sbatch_script(submitted, config_path=config_path, stage="far")
    command = shlex.split(script.strip().splitlines()[-1])
    args = vec.build_parser().parse_args(
        [a.replace("$SLURM_ARRAY_TASK_ID", "3") for a in command[3:]]
    )
    worker = vec.build_config(args.config, args.overrides)
    assert args.far and args.chunk_index == 3
    assert worker == submitted


def test_far_files_of_the_previous_version_are_recomputed(tmp_path):
    """Planted with the keys and layout that version gave the same settings."""
    cfg, _, _ = _shuffled_workflow(tmp_path)
    lut, score = _run_all(cfg)
    graph = vec.ERLGraph.from_npz(vec.graph_path(cfg))
    settings = [cfg["soma_mask"], cfg["soma_dataset"], cfg["soma_scale"], cfg["soma_min_hits"]]
    arrays = (graph.node_coords_zyx, graph.edge_u, graph.edge_v)
    target_key = vec._digest(*arrays, [cfg["resolution"], 1.0], settings, None)
    counts_key = vec._digest(
        target_key,
        np.unique(lut),
        [cfg["far_merge_distance"], cfg["seg_path_format"], cfg["dataset"]],
        [cfg["factor"], cfg["seg_oset"]],
    )
    # A target everywhere and no counts: reusing either would hide the far merge.
    everywhere = np.argwhere(np.ones((8, 24, 48))).astype(float)
    np.savez(vec.far_target_path(cfg), points=everywhere, soma_ids=[], key=target_key)
    empty = np.zeros(0, dtype=np.int64)
    for chunk in vec.build_chunk_list(cfg):
        write_h5(
            vec.partial_far_path(cfg, chunk),
            [empty, empty, np.frombuffer(counts_key.encode(), dtype=np.uint8)],
            ["ids", "counts", "key"],
        )
    vec._FAR_CACHE.clear()
    with pytest.raises(FileNotFoundError, match="far counts incomplete"):
        vec.reduce_and_score(cfg, do_reduce=False, do_score=True)
    _, again = _run_all(cfg, init=False)
    np.testing.assert_array_equal(again.skeleton_erl, score.skeleton_erl)
    assert np.count_nonzero(score.skeleton_erl) == 2


def test_run_chunk_with_given_points_writes_a_usable_lut(tmp_path):
    cfg, _, _ = _shuffled_workflow(tmp_path)
    pts = vec.init_workflow(cfg).get_nodes_position(None)
    for index in range(8):
        vec.run_chunk(cfg, chunk_index=index, pts=pts)
    lut, _ = vec.reduce_and_score(cfg)
    assert np.all(lut != 0)
