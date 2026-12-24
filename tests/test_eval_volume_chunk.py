import itertools
from pathlib import Path

import h5py
import numpy as np
import pytest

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
    expected_paths = vec.expected_partial_lut_paths(cfg)
    for path in expected_paths:
        write_h5(path, np.zeros(1, dtype=np.uint8))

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


@pytest.mark.parametrize("num_workers", [1, 2])
def test_far_stage_matches_monolithic_far_counts(tmp_path, num_workers):
    from em_erl.far import SkeletonDistance, densify_skeleton_points, far_segment_counts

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
    skeleton = SkeletonDistance(
        densify_skeleton_points(graph, spacing=4.0, coord_resolution=cfg["resolution"])
    )
    expected_far = far_segment_counts(
        volume[3:9, 4:12, 5:15],
        cfg["resolution"],
        12.0,
        skeleton,
        candidate_ids=np.unique(lut),
        offset_zyx=(3, 4, 5),
    )
    got_far = vec.accumulate_segment_counts(
        vec.read_segment_counts(vec.partial_far_path(cfg, key))
        for key in vec.build_chunk_list(cfg)
    )
    assert len(expected_far[0]) > 0
    np.testing.assert_array_equal(got_far[0], expected_far[0])
    np.testing.assert_array_equal(got_far[1], expected_far[1])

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
    from em_erl.far import SomaMask, build_gt_target, far_segment_counts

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
        vec.skeleton_voxel_samples(graph)
    )
    np.testing.assert_array_equal(target["soma_ids"], expected_ids)
    assert {5, 6} <= set(expected_ids.tolist()) and 8 not in expected_ids

    vec.run_chunks_local(cfg, num_workers=1)
    lut, _ = vec.reduce_and_score(cfg, do_reduce=True, do_score=False)
    vec.run_chunks_local(cfg, num_workers=2, stage="far")
    got = vec.accumulate_segment_counts(
        vec.read_segment_counts(vec.partial_far_path(cfg, key))
        for key in vec.build_chunk_list(cfg)
    )

    soma = SomaMask(mask, scale=(3, 4, 5), ids=target["soma_ids"])
    expected = far_segment_counts(
        volume[3:9, 4:12, 5:15],
        (1, 1, 1),
        2.0,
        build_gt_target(graph, (1, 1, 1), coord_resolution=(1, 1, 1), soma=soma),
        candidate_ids=np.unique(lut),
        offset_zyx=(3, 4, 5),
        soma=soma,
    )
    assert len(expected[0]) > 0
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])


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
    return vec.accumulate_segment_counts(
        vec.read_segment_counts(vec.partial_far_path(cfg, key))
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
    write_h5(vec.combined_lut_path(near), np.zeros_like(lut))
    assert len(_score_far(near)[0]) == 0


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
    ids, _ = _score_far(cfg)
    assert len(ids) > 0 and np.all(ids > 2**60)


def test_file_stamp_sees_changes_inside_a_directory(tmp_path):
    chunk = tmp_path / "soma.zarr" / "main" / "0.0.0"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b"a")
    before = vec._file_stamp(str(tmp_path / "soma.zarr"))
    chunk.write_bytes(b"ab")
    assert vec._file_stamp(str(tmp_path / "soma.zarr")) != before
