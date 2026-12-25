import tempfile
import os
import numpy as np
import pytest

from em_erl.erl import ERLGraph, ERLScore, SkeletonScore, skel_to_erlgraph
from em_erl.eval import (
    compute_segment_lut,
    compute_erl_score,
    compute_segment_lut_tile,
    compute_segment_lut_tile_zyx,
    combine_segment_lut_tile_zyx,
    skeleton_assignment_zero_stats,
)
from em_erl.io import read_h5, write_h5, read_pkl, write_pkl
import em_erl.sampling as sampling_module
from em_erl.sampling import sample_segment_lut
from em_erl.skel import cable_length


def make_graph(
    skeleton_id,
    skeleton_len,
    node_skeleton_index,
    node_coords_zyx,
    edge_u,
    edge_v,
    edge_len,
    edge_ptr,
):
    return ERLGraph(
        skeleton_id=np.asarray(skeleton_id),
        skeleton_len=np.asarray(skeleton_len, dtype=float),
        node_skeleton_index=np.asarray(node_skeleton_index, dtype=np.uint32),
        node_coords_zyx=np.asarray(node_coords_zyx),
        edge_u=np.asarray(edge_u, dtype=np.uint32),
        edge_v=np.asarray(edge_v, dtype=np.uint32),
        edge_len=np.asarray(edge_len, dtype=np.float32),
        edge_ptr=np.asarray(edge_ptr, dtype=np.uint64),
    )


class TestSkeletonScore:
    def test_defaults(self):
        s = SkeletonScore()
        assert s.omitted == 0
        assert s.split == 0
        assert s.merged_seg == []
        assert s.correct_seg == []


class TestERLScore:
    def test_compute_erl(self):
        score = ERLScore(
            skeleton_id=np.array([0, 1]),
            skeleton_len=np.array([100.0, 200.0]),
            verbose=False,
        )
        score.skeleton_erl = np.array([80.0, 150.0])
        score.compute_erl()
        assert score.erl is not None
        assert score.erl.shape == (3,)
        assert score.erl[2] == 2  # num_skel

    def test_compute_erl_with_intervals(self):
        score = ERLScore(
            skeleton_id=np.array([0, 1]),
            skeleton_len=np.array([50.0, 200.0]),
            verbose=False,
        )
        score.skeleton_erl = np.array([40.0, 180.0])
        score.compute_erl(erl_intervals=[0, 100, 300])
        assert score.erl.shape == (3, 3)


class TestERLGraph:
    def test_save_load_roundtrip(self, tmp_path):
        g = make_graph(
            skeleton_id=[10, 20],
            skeleton_len=[100.0, 200.0],
            node_skeleton_index=[0, 0, 1, 1],
            node_coords_zyx=[
                [0, 0, 0],
                [0, 0, 10],
                [5, 5, 5],
                [5, 5, 15],
            ],
            edge_u=[0, 2],
            edge_v=[1, 3],
            edge_len=[10.0, 10.0],
            edge_ptr=[0, 1, 2],
        )
        path = str(tmp_path / "test_graph.npz")
        g.save_npz(path)

        g2 = ERLGraph.from_npz(path)
        np.testing.assert_array_equal(g.skeleton_id, g2.skeleton_id)
        np.testing.assert_array_equal(g.skeleton_len, g2.skeleton_len)
        np.testing.assert_array_equal(g.node_skeleton_index, g2.node_skeleton_index)
        np.testing.assert_array_equal(g.node_coords_zyx, g2.node_coords_zyx)
        np.testing.assert_array_equal(g.edge_u, g2.edge_u)
        np.testing.assert_array_equal(g.edge_v, g2.edge_v)
        np.testing.assert_allclose(g.edge_len, g2.edge_len)
        np.testing.assert_array_equal(g.edge_ptr, g2.edge_ptr)

    def test_get_nodes_position(self):
        g = make_graph(
            skeleton_id=[1, 2],
            skeleton_len=[1.0, 1.0],
            node_skeleton_index=[0, 1],
            node_coords_zyx=[[30, 60, 90], [60, 120, 180]],
            edge_u=[],
            edge_v=[],
            edge_len=[],
            edge_ptr=[0, 0, 0],
        )
        pos = g.get_nodes_position(resolution=np.array([30, 30, 30]))
        np.testing.assert_array_equal(pos, [[1, 2, 3], [2, 4, 6]])


class TestCableLength:
    def test_simple(self):
        vertices = np.array([[0, 0, 0], [3, 4, 0]], dtype=float)
        edges = np.array([[0, 1]])
        assert cable_length(vertices, edges) == pytest.approx(5.0)

    def test_with_resolution(self):
        vertices = np.array([[0, 0, 0], [1, 1, 0]], dtype=float)
        edges = np.array([[0, 1]])
        length = cable_length(vertices, edges, res=[2, 2, 2])
        assert length == pytest.approx(2 * np.sqrt(2))

    def test_empty_edges(self):
        vertices = np.array([[0, 0, 0]])
        assert cable_length(vertices, np.array([]).reshape(0, 2)) == 0


class TestComputeSegmentLutTile:
    def test_returns_ind_and_val(self):
        seg = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=np.uint32)
        pts = np.array([[0, 0, 0], [0, 0, 1], [1, 1, 1]], dtype=int)
        ind, val = compute_segment_lut_tile(seg, pts)
        assert ind.shape == (3,)
        assert val.shape[0] > 0


class TestComputeSegmentLut:
    def test_skeleton_assignment_zero_stats(self):
        assignment_zero, total, ratio = skeleton_assignment_zero_stats(
            np.array([0, 4, 0, 8], dtype=np.uint32)
        )
        assert assignment_zero == 2
        assert total == 4
        assert ratio == pytest.approx(0.5)

    def test_chunked_h5_matches_array(self, tmp_path):
        seg = np.arange(4 * 5 * 6, dtype=np.uint32).reshape(4, 5, 6)
        mask = np.zeros_like(seg, dtype=np.uint8)
        mask[0, 1, 2] = 1
        mask[2, 4, 5] = 1
        mask[3, 0, 0] = 1

        seg_path = str(tmp_path / "seg.h5")
        mask_path = str(tmp_path / "mask.h5")
        write_h5(seg_path, seg)
        write_h5(mask_path, mask)

        pts = np.array(
            [
                [0, 1, 2],
                [1, 3, 4],
                [2, 4, 5],
                [3, 0, 0],
            ],
            dtype=int,
        )

        lut_arr, mask_ids_arr = compute_segment_lut(seg, pts, mask=mask, chunk_num=1)
        lut_h5, mask_ids_h5 = compute_segment_lut(seg_path, pts, mask=mask_path, chunk_num=3)

        np.testing.assert_array_equal(lut_arr, lut_h5)
        np.testing.assert_array_equal(np.sort(mask_ids_arr), np.sort(mask_ids_h5))


class TestSampleSegmentLutMultiprocess:
    @staticmethod
    def _fixture():
        seg = np.arange(6 * 4 * 5, dtype=np.uint32).reshape(6, 4, 5) + 1
        mask = np.zeros_like(seg, dtype=np.uint8)
        mask[0, 0, 0] = 1
        mask[3, 1, 2] = 1
        mask[5, 3, 4] = 1
        pts = np.array(
            [
                [5, 3, 4],
                [0, 0, 0],
                [2, 2, 2],
                [3, 1, 2],
            ],
            dtype=int,
        )
        return seg, mask, pts

    def test_parity_path_input_no_mask(self, tmp_path):
        seg, _, pts = self._fixture()
        seg_path = str(tmp_path / "seg.h5")
        write_h5(seg_path, seg)

        serial_lut, serial_mask = sample_segment_lut(seg_path, pts, chunk_num=3)
        parallel_lut, parallel_mask = sample_segment_lut(
            seg_path,
            pts,
            chunk_num=3,
            num_workers=2,
        )

        np.testing.assert_array_equal(serial_lut, parallel_lut)
        assert serial_mask is None
        assert parallel_mask is None

    def test_parity_path_input_with_mask(self, tmp_path):
        seg, mask, pts = self._fixture()
        seg_path = str(tmp_path / "seg.h5")
        mask_path = str(tmp_path / "mask.h5")
        write_h5(seg_path, seg)
        write_h5(mask_path, mask)

        serial_lut, serial_mask = sample_segment_lut(
            seg_path,
            pts,
            mask=mask_path,
            chunk_num=4,
        )
        parallel_lut, parallel_mask = sample_segment_lut(
            seg_path,
            pts,
            mask=mask_path,
            chunk_num=4,
            num_workers=2,
        )

        np.testing.assert_array_equal(serial_lut, parallel_lut)
        np.testing.assert_array_equal(np.sort(serial_mask), np.sort(parallel_mask))

    def test_parity_ndarray_input_no_mask(self):
        seg, _, pts = self._fixture()

        parallel_lut, parallel_mask = sample_segment_lut(
            seg,
            pts,
            chunk_num=3,
            num_workers=2,
        )
        serial_lut, serial_mask = sample_segment_lut(seg, pts, chunk_num=3)

        np.testing.assert_array_equal(serial_lut, parallel_lut)
        assert serial_mask is None
        assert parallel_mask is None

    def test_parity_ndarray_input_with_mask(self):
        seg, mask, pts = self._fixture()

        serial_lut, serial_mask = sample_segment_lut(
            seg,
            pts,
            mask=mask,
            chunk_num=4,
        )
        parallel_lut, parallel_mask = sample_segment_lut(
            seg,
            pts,
            mask=mask,
            chunk_num=4,
            num_workers=2,
        )

        np.testing.assert_array_equal(serial_lut, parallel_lut)
        np.testing.assert_array_equal(np.sort(serial_mask), np.sort(parallel_mask))

    def test_chunk_num_auto_bumps(self, tmp_path, monkeypatch):
        seg, _, pts = self._fixture()
        seg_path = str(tmp_path / "seg.h5")
        write_h5(seg_path, seg)
        seen_chunk_nums = []
        original_iter_z_chunks = sampling_module.iter_z_chunks

        def capture_iter_z_chunks(total_z, chunk_num):
            seen_chunk_nums.append(chunk_num)
            yield from original_iter_z_chunks(total_z, chunk_num)

        monkeypatch.setattr(sampling_module, "iter_z_chunks", capture_iter_z_chunks)

        sample_segment_lut(seg_path, pts, chunk_num=1, num_workers=2)

        assert seen_chunk_nums == [2]

    def test_empty_node_position(self, tmp_path):
        seg, mask, _ = self._fixture()
        seg_path = str(tmp_path / "seg.h5")
        mask_path = str(tmp_path / "mask.h5")
        write_h5(seg_path, seg)
        write_h5(mask_path, mask)

        lut, mask_ids = sample_segment_lut(
            seg_path,
            np.zeros((0, 3), dtype=int),
            mask=mask_path,
            num_workers=2,
        )

        assert lut.shape == (0,)
        assert lut.dtype == np.dtype(np.uint32)
        assert mask_ids.shape == (0,)
        assert mask_ids.dtype == seg.dtype


class TestMaskZrange:
    def test_serial_mask_zrange_matches_legacy_preslice(self):
        seg = np.arange(5 * 3 * 3, dtype=np.uint32).reshape(5, 3, 3) + 1
        mask = np.zeros_like(seg, dtype=np.uint8)
        mask[1, 0, 0] = 1
        mask[2, 1, 1] = 1
        mask[4, 2, 2] = 1
        z0, z1 = 1, 4
        pts = np.array([[1, 0, 0], [2, 1, 1], [3, 2, 2]], dtype=int)

        lut, mask_ids = sample_segment_lut(
            seg,
            pts,
            mask=mask,
            chunk_num=2,
            mask_zrange=(z0, z1),
        )

        local_pts = pts.copy()
        local_pts[:, 0] -= z0
        legacy_lut, legacy_mask_ids = sample_segment_lut(
            seg[z0:z1],
            local_pts,
            mask=mask[z0:z1],
            chunk_num=2,
        )

        np.testing.assert_array_equal(lut, legacy_lut)
        np.testing.assert_array_equal(np.sort(mask_ids), np.sort(legacy_mask_ids))

    def test_parallel_mask_zrange_matches_serial(self, tmp_path):
        seg = np.arange(6 * 4 * 5, dtype=np.uint32).reshape(6, 4, 5) + 1
        mask = np.zeros_like(seg, dtype=np.uint8)
        mask[0, 0, 0] = 1
        mask[1, 1, 1] = 1
        mask[4, 2, 2] = 1
        mask[5, 3, 4] = 1
        pts = np.array([[0, 0, 0], [1, 1, 1], [4, 2, 2], [5, 3, 4]], dtype=int)
        seg_path = str(tmp_path / "seg.h5")
        mask_path = str(tmp_path / "mask.h5")
        write_h5(seg_path, seg)
        write_h5(mask_path, mask)

        serial_lut, serial_mask = compute_segment_lut(
            seg_path,
            pts,
            mask=mask_path,
            chunk_num=3,
            mask_zrange=(1, 5),
        )
        parallel_lut, parallel_mask = compute_segment_lut(
            seg_path,
            pts,
            mask=mask_path,
            chunk_num=3,
            num_workers=2,
            mask_zrange=(1, 5),
        )

        np.testing.assert_array_equal(serial_lut, parallel_lut)
        np.testing.assert_array_equal(np.sort(serial_mask), np.sort(parallel_mask))

    def test_parallel_mask_zrange_segment_inside_and_outside_zrange(self, tmp_path):
        seg = np.zeros((5, 3, 3), dtype=np.uint32)
        seg[1, 0, 0] = 7
        seg[2, 0, 0] = 7
        seg[1, 1, 1] = 7
        seg[0, 0, 1] = 7
        seg[4, 0, 1] = 7
        mask = np.zeros_like(seg, dtype=np.uint8)
        mask[1, 1, 1] = 1
        mask[0, 0, 1] = 1
        mask[4, 0, 1] = 1
        pts = np.array([[1, 0, 0], [2, 0, 0]], dtype=int)
        z0, z1 = 1, 3

        seg_path = str(tmp_path / "seg.h5")
        mask_path = str(tmp_path / "mask.h5")
        write_h5(seg_path, seg)
        write_h5(mask_path, mask)

        parallel_lut, parallel_mask = compute_segment_lut(
            seg_path,
            pts,
            mask=mask_path,
            chunk_num=4,
            num_workers=2,
            mask_zrange=(z0, z1),
        )

        local_pts = pts.copy()
        local_pts[:, 0] -= z0
        baseline_lut, baseline_mask = compute_segment_lut(
            seg[z0:z1],
            local_pts,
            mask=mask[z0:z1],
        )
        full_lut, full_mask = compute_segment_lut(seg_path, pts, mask=mask_path, chunk_num=4)

        graph = make_graph(
            skeleton_id=[0],
            skeleton_len=[1.0],
            node_skeleton_index=[0, 0],
            node_coords_zyx=pts,
            edge_u=[0],
            edge_v=[1],
            edge_len=[1.0],
            edge_ptr=[0, 1],
        )
        parallel_score = compute_erl_score(
            graph,
            parallel_lut,
            parallel_mask,
            merge_threshold=1,
            verbose=True,
        )
        baseline_score = compute_erl_score(
            graph,
            baseline_lut,
            baseline_mask,
            merge_threshold=1,
            verbose=True,
        )
        full_score = compute_erl_score(
            graph,
            full_lut,
            full_mask,
            merge_threshold=1,
            verbose=True,
        )

        np.testing.assert_array_equal(parallel_lut, baseline_lut)
        np.testing.assert_array_equal(np.sort(parallel_mask), np.sort(baseline_mask))
        np.testing.assert_array_equal(parallel_score.merged_mask, baseline_score.merged_mask)
        assert 7 not in set(parallel_score.merged_mask.tolist())
        assert 7 in set(full_score.merged_mask.tolist())


class TestComputeSegmentLutTileZyx:
    def test_skips_reading_empty_tiles(self, tmp_path):
        seg_path_format = str(tmp_path / "seg" / "%04d" / "%d_%d.h5")
        out_path_format = str(tmp_path / "lut" / "%04d" / "%d_%d.h5")

        os.makedirs(os.path.dirname(seg_path_format % (0, 0, 0)), exist_ok=True)
        seg = np.zeros((2, 10, 10), dtype=np.uint32)
        seg[0, 1, 1] = 11
        seg[1, 2, 3] = 22
        write_h5(seg_path_format % (0, 0, 0), seg)
        # Intentionally do not create (0,0,1), (0,1,0), (0,1,1)

        pts = np.array([[0, 1, 1], [1, 2, 3]], dtype=int)
        compute_segment_lut_tile_zyx(
            seg_path_format=seg_path_format,
            zran=[0],
            yran=[0, 1],
            xran=[0, 1],
            pts=pts,
            output_path_format=out_path_format,
            factor=[1, 10, 10],
        )

        for y in [0, 1]:
            for x in [0, 1]:
                assert os.path.exists(out_path_format % (0, y, x))

        out = combine_segment_lut_tile_zyx([0], [0, 1], [0, 1], out_path_format)
        np.testing.assert_array_equal(out, np.array([11, 22], dtype=np.uint32))

    @pytest.mark.parametrize("factor", [[1, 10, 10], [1, 1, 1], [1, 10, 1]])
    def test_nodes_in_any_order(self, tmp_path, factor):
        """Tile keys are indices (factor 10) or voxel starts (factor 1) per axis."""
        rng = np.random.default_rng(0)
        volume = rng.permutation(6 * 20 * 20).reshape(6, 20, 20).astype(np.uint32) + 1
        pts = np.stack([rng.integers(0, n, 300) for n in volume.shape], axis=1)
        seg_path, out_path = str(tmp_path / "s%d_%d_%d.h5"), str(tmp_path / "o%d_%d_%d.h5")
        zran = [0, 3]
        yran, xran = ([0, 10] if f == 1 else [0, 1] for f in factor[1:])
        for z in zran:
            for y in yran:
                for x in xran:
                    y0, x0 = y * factor[1], x * factor[2]
                    tile = volume[z : z + 3, y0 : y0 + 10, x0 : x0 + 10]
                    write_h5(seg_path % (z, y, x), tile)
        compute_segment_lut_tile_zyx(seg_path, zran, yran, xran, pts, out_path, factor)
        out = combine_segment_lut_tile_zyx(zran, yran, xran, out_path)
        np.testing.assert_array_equal(out, volume[tuple(pts.T)])

    def test_overlap_margin_does_not_take_nodes_from_the_next_tile(self, tmp_path):
        seg_path, out_path = str(tmp_path / "s%d_%d_%d.h5"), str(tmp_path / "o%d_%d_%d.h5")
        write_h5(seg_path % (0, 0, 0), np.full((1, 4, 6), 1, np.uint32))  # 2 voxels of margin
        write_h5(seg_path % (0, 0, 1), np.full((1, 4, 6), 2, np.uint32))
        pts = np.array([[0, 0, 3], [0, 0, 5]])
        for xran in ([0, 1], [1, 0]):
            compute_segment_lut_tile_zyx(seg_path, [0], [0], xran, pts, out_path, [1, 4, 4])
            assert combine_segment_lut_tile_zyx([0], [0], xran, out_path).tolist() == [1, 2]

    def test_z_tiles(self, tmp_path):
        from em_erl.eval import combine_segment_lut_tile_z, compute_segment_lut_tile_z

        rng = np.random.default_rng(0)
        volume = rng.permutation(6 * 9 * 9).reshape(6, 9, 9).astype(np.uint32) + 1
        pts = np.stack([rng.integers(0, n, 100) for n in volume.shape], axis=1)
        pts[0] = [2, 8, 8]
        for z in (0, 1):
            write_h5(str(tmp_path / f"s{z}.h5"), volume[3 * z : 3 * z + 3])
        out_path = str(tmp_path / "o%d.h5")
        compute_segment_lut_tile_z(str(tmp_path / "s%d.h5"), [0, 1], pts, out_path, factor=3)
        out = combine_segment_lut_tile_z(out_path, [0, 1])
        np.testing.assert_array_equal(out, volume[tuple(pts.T)])


@pytest.mark.parametrize("num_workers", [1, 2])
def test_nodes_outside_the_volume_are_segment_0(num_workers):
    volume = np.arange(1, 28, dtype=np.uint32).reshape(3, 3, 3)
    pts = [[1, 1, 1], [-1, 0, 0], [0, 0, -1], [0, 3, 0], [3, 0, 0], [2, 2, 2]]
    lut, _ = compute_segment_lut(volume, np.array(pts), num_workers=num_workers)
    assert lut.tolist() == [14, 0, 0, 0, 0, 27]


def test_zarr_volume_source(tmp_path, monkeypatch):
    zarr = pytest.importorskip("zarr")
    from em_erl.sampling import open_volume_source

    data = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    path = str(tmp_path / "vol.zarr")
    zarr.open_group(path, mode="w").create_dataset("main", data=data, shape=data.shape)
    monkeypatch.delattr(zarr, "hierarchy", raising=False)  # zarr 3 has none
    with open_volume_source(path) as source:
        np.testing.assert_array_equal(source.read_full(), data)


class TestComputeErlScore:
    def test_perfect_segmentation(self):
        """All nodes map to the same segment per skeleton → ERL = skeleton length."""
        g = make_graph(
            skeleton_id=[0],
            skeleton_len=[100.0],
            node_skeleton_index=[0, 0],
            node_coords_zyx=[[0, 0, 0], [0, 0, 1]],
            edge_u=[0],
            edge_v=[1],
            edge_len=[100.0],
            edge_ptr=[0, 1],
        )

        node_lut = np.array([5, 5], dtype=np.uint32)  # same segment
        score = compute_erl_score(g, node_lut, None, merge_threshold=0)
        assert score.skeleton_erl[0] == pytest.approx(100.0)

    def test_split_segmentation(self):
        """Nodes map to different segments → ERL < skeleton length."""
        g = make_graph(
            skeleton_id=[0],
            skeleton_len=[100.0],
            node_skeleton_index=[0, 0],
            node_coords_zyx=[[0, 0, 0], [0, 0, 1]],
            edge_u=[0],
            edge_v=[1],
            edge_len=[100.0],
            edge_ptr=[0, 1],
        )

        node_lut = np.array([5, 6], dtype=np.uint32)  # different segments
        score = compute_erl_score(g, node_lut, None, merge_threshold=0)
        assert score.skeleton_erl[0] == pytest.approx(0.0)

    def test_grouped_correct_lengths(self):
        g = make_graph(
            skeleton_id=[0],
            skeleton_len=[60.0],
            node_skeleton_index=[0, 0, 0, 0, 0, 0],
            node_coords_zyx=[
                [0, 0, 0],
                [0, 0, 1],
                [0, 0, 2],
                [0, 0, 3],
                [0, 0, 4],
                [0, 0, 5],
            ],
            edge_u=[0, 2, 4],
            edge_v=[1, 3, 5],
            edge_len=[10.0, 20.0, 30.0],
            edge_ptr=[0, 3],
        )
        # first two edges in seg 5 (sum=30), last edge in seg 9 (sum=30)
        node_lut = np.array([5, 5, 5, 5, 9, 9], dtype=np.uint32)

        score = compute_erl_score(g, node_lut, None, merge_threshold=0)
        assert score.skeleton_erl[0] == pytest.approx((30.0**2 + 30.0**2) / 60.0)

    def test_verbose_without_mask(self):
        g = make_graph(
            skeleton_id=[0],
            skeleton_len=[30.0],
            node_skeleton_index=[0, 0, 0],
            node_coords_zyx=[[0, 0, 0], [0, 0, 1], [0, 0, 2]],
            edge_u=[0, 1],
            edge_v=[1, 2],
            edge_len=[10.0, 20.0],
            edge_ptr=[0, 2],
        )
        node_lut = np.array([5, 0, 0], dtype=np.uint32)

        score = compute_erl_score(g, node_lut, None, merge_threshold=1, verbose=True)
        assert score.merged_mask is None
        # Edge (0,1): seg 5→0, omitted (seg_v==0)
        # Edge (1,2): seg 0→0, omitted (both==0)
        assert score.skeleton_score[0].omitted == 2
        assert score.skeleton_score[0].split == 0
        assert len(score.skeleton_score[0].correct_seg) == 0

    def test_omitted_edges_not_counted_as_correct(self):
        """Edges where either endpoint maps to segment 0 should be omitted, not correct."""
        g = make_graph(
            skeleton_id=[0],
            skeleton_len=[30.0],
            node_skeleton_index=[0, 0, 0],
            node_coords_zyx=[[0, 0, 0], [0, 0, 1], [0, 0, 2]],
            edge_u=[0, 1],
            edge_v=[1, 2],
            edge_len=[10.0, 20.0],
            edge_ptr=[0, 2],
        )
        # Both nodes 1,2 map to segment 0 → edge (1,2) should NOT be correct
        node_lut = np.array([5, 0, 0], dtype=np.uint32)
        score = compute_erl_score(g, node_lut, None, merge_threshold=1)
        assert score.skeleton_erl[0] == pytest.approx(0.0)

    def test_merged_skeleton_partial_correct(self):
        """Merged skeletons should still get credit for edges on non-merging segments.

        Reference behavior: in evaluate_skeletons (funlib.evaluate), a merged
        skeleton only loses edges on the merging segment itself. Other edges
        on non-merging segments remain correct.
        """
        # Two skeletons: skel 0 has 3 nodes, skel 1 has 2 nodes
        g = make_graph(
            skeleton_id=[0, 1],
            skeleton_len=[30.0, 10.0],
            node_skeleton_index=[0, 0, 0, 1, 1],
            node_coords_zyx=[
                [0, 0, 0], [0, 0, 1], [0, 0, 2],
                [5, 5, 5], [5, 5, 6],
            ],
            edge_u=[0, 1, 3],
            edge_v=[1, 2, 4],
            edge_len=[10.0, 20.0, 10.0],
            edge_ptr=[0, 2, 3],
        )
        # Segment 99 merges both skeletons (node 2 of skel 0, node 3 of skel 1)
        # Segment 5 is only in skel 0 (non-merging)
        node_lut = np.array([5, 5, 99, 99, 99], dtype=np.uint32)

        score = compute_erl_score(g, node_lut, None, merge_threshold=1)
        # Skel 0: edge (0,1) seg 5→5, correct (non-merging segment)
        #         edge (1,2) seg 5→99, split
        # Skel 1: edge (3,4) seg 99→99, but 99 is merging → excluded
        # Skel 0 ERL = 10^2 / 30 = 100/30
        assert score.skeleton_erl[0] == pytest.approx(10.0**2 / 30.0)
        assert score.skeleton_erl[1] == pytest.approx(0.0)


class TestH5Roundtrip:
    def test_single_dataset(self, tmp_path):
        data = np.array([1, 2, 3], dtype=np.int32)
        path = str(tmp_path / "test.h5")
        write_h5(path, data)
        loaded = read_h5(path)
        np.testing.assert_array_equal(data, loaded)

    def test_single_dataset_by_name(self, tmp_path):
        data = np.array([4, 5, 6], dtype=np.int32)
        path = str(tmp_path / "named.h5")
        write_h5(path, data, dataset="main")
        loaded = read_h5(path, dataset="main")
        np.testing.assert_array_equal(data, loaded)

    def test_multiple_datasets(self, tmp_path):
        d1 = np.array([1.0, 2.0])
        d2 = np.array([3.0, 4.0])
        path = str(tmp_path / "test.h5")
        write_h5(path, [d1, d2], ["a", "b"])
        r1, r2 = read_h5(path)
        np.testing.assert_array_equal(d1, r1)
        np.testing.assert_array_equal(d2, r2)

    def test_multiple_datasets_explicit_list(self, tmp_path):
        d1 = np.array([7, 8], dtype=np.int32)
        d2 = np.array([9, 10], dtype=np.int32)
        path = str(tmp_path / "multi_named.h5")
        write_h5(path, [d1, d2], ["x", "y"])
        out = read_h5(path, dataset=["x", "y"])
        assert isinstance(out, list)
        np.testing.assert_array_equal(out[0], d1)
        np.testing.assert_array_equal(out[1], d2)


class TestPklRoundtrip:
    def test_single_object(self, tmp_path):
        path = str(tmp_path / "test.pkl")
        write_pkl(path, {"key": "value"})
        loaded = read_pkl(path)
        assert loaded == {"key": "value"}

    def test_list_of_objects(self, tmp_path):
        path = str(tmp_path / "test.pkl")
        write_pkl(path, [1, 2, 3])
        loaded = read_pkl(path)
        assert loaded == [1, 2, 3]


class TestReferenceMatch:
    """Tests verifying compute_erl_score matches the reference funlib.evaluate implementation."""

    @staticmethod
    def _reference_erl(skeleton_ids, skeleton_lens, edges_per_skel, node_lut):
        """Minimal re-implementation of funlib.evaluate.expected_run_length logic.

        Args:
            skeleton_ids: list of skeleton IDs
            skeleton_lens: dict mapping skeleton_id -> total length
            edges_per_skel: list of lists, each [(u, v, length), ...] per skeleton
            node_lut: dict mapping node_id -> segment_id
        """
        # Step 1: find merging segments (unique skeleton-segment pairs)
        skeleton_segment_pairs = set()
        for skel_idx, skel_id in enumerate(skeleton_ids):
            for u, v, _ in edges_per_skel[skel_idx]:
                skeleton_segment_pairs.add((skel_id, node_lut[u]))
                skeleton_segment_pairs.add((skel_id, node_lut[v]))
        pairs = np.array(list(skeleton_segment_pairs)) if skeleton_segment_pairs else np.zeros((0, 2), dtype=int)
        if pairs.size > 0:
            segments, counts = np.unique(pairs[:, 1], return_counts=True)
            merging_segments = set(segments[counts > 1].tolist())
            merging_mask = np.isin(pairs[:, 1], list(merging_segments))
            merged_skeletons = set(pairs[:, 0][merging_mask].tolist())
        else:
            merging_segments = set()
            merged_skeletons = set()

        total_length = sum(skeleton_lens.values())

        # Step 2: classify edges and compute per-skeleton ERL
        erl = 0.0
        for skel_idx, skel_id in enumerate(skeleton_ids):
            skel_len = skeleton_lens[skel_id]
            correct_edges = {}  # segment -> total length
            for u, v, length in edges_per_skel[skel_idx]:
                seg_u = node_lut[u]
                seg_v = node_lut[v]
                if seg_u == 0 or seg_v == 0:
                    continue  # omitted
                if seg_u != seg_v:
                    continue  # split
                segment = seg_u
                if skel_id in merged_skeletons and segment in merging_segments:
                    continue  # merged
                correct_edges[segment] = correct_edges.get(segment, 0.0) + length
            skel_erl = sum(l * (l / skel_len) for l in correct_edges.values())
            erl += (skel_len / total_length) * skel_erl
        return erl

    def test_perfect_segmentation(self):
        """Single skeleton, all nodes same segment."""
        g = make_graph(
            skeleton_id=[0],
            skeleton_len=[100.0],
            node_skeleton_index=[0, 0, 0],
            node_coords_zyx=[[0, 0, 0], [0, 0, 1], [0, 0, 2]],
            edge_u=[0, 1],
            edge_v=[1, 2],
            edge_len=[40.0, 60.0],
            edge_ptr=[0, 2],
        )
        node_lut = np.array([5, 5, 5], dtype=np.uint32)
        score = compute_erl_score(g, node_lut, None, merge_threshold=1)

        ref = self._reference_erl(
            [0], {0: 100.0}, [[(0, 1, 40.0), (1, 2, 60.0)]],
            {0: 5, 1: 5, 2: 5},
        )
        # ref = 100^2 / 100 / 100 * 100 = 100.0
        assert score.skeleton_erl[0] == pytest.approx(ref)

    def test_split_two_segments(self):
        """Single skeleton split across two segments."""
        g = make_graph(
            skeleton_id=[0],
            skeleton_len=[60.0],
            node_skeleton_index=[0, 0, 0, 0],
            node_coords_zyx=[[0, 0, i] for i in range(4)],
            edge_u=[0, 1, 2],
            edge_v=[1, 2, 3],
            edge_len=[20.0, 10.0, 30.0],
            edge_ptr=[0, 3],
        )
        # seg 5 on edges (0,1), seg 5→9 split on edge (1,2), seg 9 on edge (2,3)
        node_lut = np.array([5, 5, 9, 9], dtype=np.uint32)
        score = compute_erl_score(g, node_lut, None, merge_threshold=1)

        ref = self._reference_erl(
            [0], {0: 60.0}, [[(0, 1, 20.0), (1, 2, 10.0), (2, 3, 30.0)]],
            {0: 5, 1: 5, 2: 9, 3: 9},
        )
        # correct: seg 5 len=20, seg 9 len=30
        # erl = (20^2/60 + 30^2/60) = (400+900)/60
        assert score.skeleton_erl[0] == pytest.approx(ref)

    def test_omitted_edges(self):
        """Edges with segment 0 should be omitted (not counted as correct)."""
        g = make_graph(
            skeleton_id=[0],
            skeleton_len=[30.0],
            node_skeleton_index=[0, 0, 0],
            node_coords_zyx=[[0, 0, 0], [0, 0, 1], [0, 0, 2]],
            edge_u=[0, 1],
            edge_v=[1, 2],
            edge_len=[10.0, 20.0],
            edge_ptr=[0, 2],
        )
        node_lut = np.array([5, 0, 0], dtype=np.uint32)
        score = compute_erl_score(g, node_lut, None, merge_threshold=1)

        ref = self._reference_erl(
            [0], {0: 30.0}, [[(0, 1, 10.0), (1, 2, 20.0)]],
            {0: 5, 1: 0, 2: 0},
        )
        # Both edges omitted → erl = 0
        assert ref == pytest.approx(0.0)
        assert score.skeleton_erl[0] == pytest.approx(ref)

    def test_merge_partial_credit(self):
        """Merged skeletons should still get credit for edges on non-merging segments."""
        # Skel 0: nodes 0,1,2. Skel 1: nodes 3,4.
        g = make_graph(
            skeleton_id=[0, 1],
            skeleton_len=[30.0, 10.0],
            node_skeleton_index=[0, 0, 0, 1, 1],
            node_coords_zyx=[
                [0, 0, 0], [0, 0, 1], [0, 0, 2],
                [5, 5, 5], [5, 5, 6],
            ],
            edge_u=[0, 1, 3],
            edge_v=[1, 2, 4],
            edge_len=[10.0, 20.0, 10.0],
            edge_ptr=[0, 2, 3],
        )
        # seg 5 only in skel 0, seg 99 in both skeletons → merging
        node_lut = np.array([5, 5, 99, 99, 99], dtype=np.uint32)
        score = compute_erl_score(g, node_lut, None, merge_threshold=1)

        ref = self._reference_erl(
            [0, 1], {0: 30.0, 1: 10.0},
            [[(0, 1, 10.0), (1, 2, 20.0)], [(3, 4, 10.0)]],
            {0: 5, 1: 5, 2: 99, 3: 99, 4: 99},
        )
        # Skel 0: edge (0,1) seg 5→5 correct, edge (1,2) seg 5→99 split
        # Skel 1: edge (3,4) seg 99→99 but 99 is merging → excluded
        # Skel 0 erl = 10^2/30 = 100/30
        # Skel 1 erl = 0
        # total = (30/40)*(100/30) + (10/40)*0
        score.compute_erl()
        assert score.skeleton_erl[0] == pytest.approx(10.0**2 / 30.0)
        assert score.skeleton_erl[1] == pytest.approx(0.0)
        assert score.erl[0] == pytest.approx(ref)

    def test_two_skeletons_no_merge(self):
        """Two skeletons with distinct segments (no merging)."""
        g = make_graph(
            skeleton_id=[0, 1],
            skeleton_len=[20.0, 30.0],
            node_skeleton_index=[0, 0, 1, 1],
            node_coords_zyx=[[0, 0, 0], [0, 0, 1], [5, 5, 5], [5, 5, 6]],
            edge_u=[0, 2],
            edge_v=[1, 3],
            edge_len=[20.0, 30.0],
            edge_ptr=[0, 1, 2],
        )
        node_lut = np.array([5, 5, 9, 9], dtype=np.uint32)
        score = compute_erl_score(g, node_lut, None, merge_threshold=1)

        ref = self._reference_erl(
            [0, 1], {0: 20.0, 1: 30.0},
            [[(0, 1, 20.0)], [(2, 3, 30.0)]],
            {0: 5, 1: 5, 2: 9, 3: 9},
        )
        # Both perfect → erl = total_len
        score.compute_erl()
        assert score.erl[0] == pytest.approx(ref)

    def test_merged_skeleton_edges_on_nonmerging_segment(self):
        """Merged skeleton with some edges on a non-merging segment should get partial credit."""
        # 3 skeletons. Seg 100 merges skel 0 and skel 1.
        # Skel 0 also has edges on seg 7 (non-merging).
        g = make_graph(
            skeleton_id=[0, 1, 2],
            skeleton_len=[50.0, 20.0, 30.0],
            node_skeleton_index=[0, 0, 0, 0, 1, 1, 2, 2],
            node_coords_zyx=[
                [0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3],
                [5, 5, 5], [5, 5, 6],
                [9, 9, 9], [9, 9, 10],
            ],
            edge_u=[0, 1, 2, 4, 6],
            edge_v=[1, 2, 3, 5, 7],
            edge_len=[10.0, 15.0, 25.0, 20.0, 30.0],
            edge_ptr=[0, 3, 4, 5],
        )
        # Skel 0: nodes seg [7, 7, 100, 100]. Skel 1: [100, 100]. Skel 2: [3, 3]
        node_lut = np.array([7, 7, 100, 100, 100, 100, 3, 3], dtype=np.uint32)
        score = compute_erl_score(g, node_lut, None, merge_threshold=1)

        ref = self._reference_erl(
            [0, 1, 2], {0: 50.0, 1: 20.0, 2: 30.0},
            [[(0, 1, 10.0), (1, 2, 15.0), (2, 3, 25.0)],
             [(4, 5, 20.0)],
             [(6, 7, 30.0)]],
            {0: 7, 1: 7, 2: 100, 3: 100, 4: 100, 5: 100, 6: 3, 7: 3},
        )
        # Skel 0: edge(0,1) seg 7→7 correct, edge(1,2) seg 7→100 split,
        #         edge(2,3) seg 100→100 merged (100 is merging) → excluded
        # Skel 1: edge(4,5) seg 100→100 merged → excluded
        # Skel 2: edge(6,7) seg 3→3 correct
        # Skel 0 erl = 10^2/50
        # Skel 1 erl = 0
        # Skel 2 erl = 30^2/30 = 30
        assert score.skeleton_erl[0] == pytest.approx(10.0**2 / 50.0)
        assert score.skeleton_erl[1] == pytest.approx(0.0)
        assert score.skeleton_erl[2] == pytest.approx(30.0**2 / 30.0)
        score.compute_erl()
        assert score.erl[0] == pytest.approx(ref)


class TestEndToEnd:
    """End-to-end test using the shipped test data."""

    def test_volume_evaluation(self):
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        pred_path = os.path.join(data_dir, "vol_pred.h5")
        gt_path = os.path.join(data_dir, "gt_graph.npz")
        mask_path = os.path.join(data_dir, "vol_no-mask.h5")

        if not os.path.exists(gt_path):
            pytest.skip("gt_graph.npz not found")

        from em_erl.io import read_vol

        pred_seg = read_vol(pred_path)
        gt_graph = ERLGraph.from_npz(gt_path)
        gt_mask = read_vol(mask_path)

        resolution = np.array([30, 30, 30])
        node_position = gt_graph.get_nodes_position(resolution)

        node_lut, mask_id = compute_segment_lut(pred_seg, node_position, gt_mask)
        score = compute_erl_score(gt_graph, node_lut, mask_id, merge_threshold=0)
        score.compute_erl()

        assert score.erl[0] > 0  # ERL should be positive
        assert score.erl[1] > 0  # gt ERL should be positive
        assert score.erl[2] == 2  # 2 skeletons


# ---------------------------------------------------------------------------
# Regression: large segment ids must not collide.
#
# `_try_pack_pair_keys` packs (skeleton, segment) into one int64 with
# radix = segment_max + 1. For real segmentations whose ids are large (ABISS
# emits per-chunk offsets around 7.2e16) that product overflows int64, the
# packer bails, and the fallback used `np.column_stack([int64, uint64])` --
# which numpy promotes to **float64**. Ids above 2**53 are then no longer
# exactly representable and distinct segments silently merge into one pair,
# inflating both the pair counts and the summed weights.
# ---------------------------------------------------------------------------

# NOTE the skeleton ids must be large too. radix = segment_max + 1, and the packer
# only bails when left_max > (2**63-1 - segment_max) // radix, which for segment ids
# around 2**56 means a skeleton id above ~127. With a handful of skeletons the fast
# path still works and the bug is invisible -- it appears on dense ground truth
# (the FFN pseudo-GT has 796 skeletons) but not on the 63-skeleton human GT.
_BIG_BASE = 72057594037927936  # 2**56, the ABISS per-chunk offset scale
_MANY_SKEL = 796               # matches the FFN pseudo-GT on z2_y5_x5


def _big_ids():
    base = np.uint64(_BIG_BASE)
    # distinct as integers, indistinguishable once cast to float64
    return np.array([base, base + np.uint64(1), base + np.uint64(2)], dtype=np.uint64)


def _many_skel():
    return np.array([_MANY_SKEL - 1] * 3, dtype=np.int64)


def test_unique_pair_counts_preserves_large_segment_ids():
    from em_erl.eval import _unique_pair_counts

    seg = _big_ids()
    skel = _many_skel()

    left, right, counts = _unique_pair_counts(skel, seg)

    assert len(right) == 3, f"expected 3 distinct segments, got {len(right)}: {right}"
    assert sorted(int(v) for v in right) == sorted(int(v) for v in seg)
    assert counts.tolist() == [1, 1, 1]
    assert left.tolist() == [_MANY_SKEL - 1] * 3


def test_sum_weights_by_pair_preserves_large_segment_ids():
    from em_erl.eval import _sum_weights_by_pair

    seg = _big_ids()
    skel = _many_skel()
    weights = np.array([10.0, 20.0, 30.0], dtype=np.float64)

    left, right, sums = _sum_weights_by_pair(skel, seg, weights)

    assert len(right) == 3, f"expected 3 distinct segments, got {len(right)}: {right}"
    order = np.argsort(right)
    assert [int(v) for v in right[order]] == sorted(int(v) for v in seg)
    assert sums[order].tolist() == [10.0, 20.0, 30.0]


def test_pair_helpers_match_python_reference_on_large_ids():
    """Cross-check against an exact Python-int grouping on a mixed workload."""
    from collections import Counter, defaultdict
    from em_erl.eval import _unique_pair_counts, _sum_weights_by_pair

    rng = np.random.default_rng(0)
    base = _BIG_BASE
    seg = (base + rng.integers(0, 5, size=200)).astype(np.uint64)
    skel = rng.integers(1, _MANY_SKEL, size=200).astype(np.int64)
    weights = rng.random(200)

    ref_counts = Counter(zip(skel.tolist(), [int(v) for v in seg]))
    ref_sums = defaultdict(float)
    for s, g, w in zip(skel.tolist(), [int(v) for v in seg], weights.tolist()):
        ref_sums[(s, g)] += w

    left, right, counts = _unique_pair_counts(skel, seg)
    got_counts = {(int(a), int(b)): int(c) for a, b, c in zip(left, right, counts)}
    assert got_counts == dict(ref_counts)

    left, right, sums = _sum_weights_by_pair(skel, seg, weights)
    got_sums = {(int(a), int(b)): float(c) for a, b, c in zip(left, right, sums)}
    assert set(got_sums) == set(ref_sums)
    for k in got_sums:
        assert abs(got_sums[k] - ref_sums[k]) < 1e-12

# ---------------------------------------------------------------------------
# Property: NERL is a function of the PARTITION, so relabelling segments
# bijectively must not move it.
#
# This is not hypothetical bookkeeping. Segment ids here reach 1.22e18 (2**60.1)
# and only 644 of the 11,388 scored ids on the zebrafinch matchguard LUT are
# exactly representable in float64; 110 of them fall into 55 shared float64
# buckets. Any operation that routes ids through float64 therefore conflates
# distinct segments. `np.column_stack` / `np.concatenate` of int64 with uint64 DO
# promote to float64 (that is the bug `_pair_keys` above was written to avoid).
# `np.isin`, which `compute_erl_score` uses to exclude edges on merging segments,
# does NOT promote on numpy >= 2 -- this test pins that, because the exclusion
# line reads `np.isin(seg_u_uint64, np.array(list(set_of_python_ints)))` and would
# silently start conflating ids if that ever changed.
# ---------------------------------------------------------------------------


def _two_skeleton_graph(nodes_per_skeleton=4):
    n = nodes_per_skeleton
    node_skeleton_index = np.array([0] * n + [1] * n, dtype=np.int64)
    coords = np.arange(2 * n, dtype=np.int64)
    node_coords_zyx = np.stack([coords, np.zeros(2 * n), np.zeros(2 * n)], axis=1).astype(np.int64)
    eu, ev = [], []
    for base in (0, n):
        for i in range(n - 1):
            eu.append(base + i)
            ev.append(base + i + 1)
    edge_u = np.array(eu, dtype=np.int64)
    edge_v = np.array(ev, dtype=np.int64)
    edge_len = np.ones(len(edge_u), dtype=np.float64)
    edge_ptr = np.array([0, n - 1, 2 * (n - 1)], dtype=np.int64)
    return ERLGraph(
        skeleton_id=np.array([0, 1], dtype=np.int64),
        skeleton_len=np.array([float(n - 1), float(n - 1)], dtype=np.float64),
        node_skeleton_index=node_skeleton_index,
        node_coords_zyx=node_coords_zyx,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_len=edge_len,
        edge_ptr=edge_ptr,
    )


def _merge_graph(n_skeletons, nodes_per_skeleton=4):
    n = nodes_per_skeleton
    node_skeleton_index = np.repeat(np.arange(n_skeletons, dtype=np.int64), n)
    total = n_skeletons * n
    coords = np.arange(total, dtype=np.int64)
    node_coords_zyx = np.stack([coords, np.zeros(total), np.zeros(total)], axis=1).astype(np.int64)
    eu, ev = [], []
    for k in range(n_skeletons):
        base = k * n
        for i in range(n - 1):
            eu.append(base + i)
            ev.append(base + i + 1)
    edge_u = np.array(eu, dtype=np.int64)
    edge_v = np.array(ev, dtype=np.int64)
    edge_len = np.ones(len(edge_u), dtype=np.float64)
    edge_ptr = np.arange(n_skeletons + 1, dtype=np.int64) * (n - 1)
    return ERLGraph(
        skeleton_id=np.arange(n_skeletons, dtype=np.int64),
        skeleton_len=np.full(n_skeletons, float(n - 1), dtype=np.float64),
        node_skeleton_index=node_skeleton_index,
        node_coords_zyx=node_coords_zyx,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_len=edge_len,
        edge_ptr=edge_ptr,
    )


def test_erl_is_invariant_to_segment_relabelling_with_huge_ids():
    # NOTE the merging set must be LARGE. np.isin switches from an elementwise
    # comparison to a sort-based path at ~10 elements, and only the sort path
    # concatenates (and therefore promotes uint64 x int64 to float64). With a
    # handful of merging segments the bug is invisible -- which is exactly why it
    # showed up at merge_threshold=0 (every multi-skeleton segment merges, so the
    # set is large) and never at mt=50.
    n_skel = 48
    graph = _merge_graph(n_skel, nodes_per_skeleton=4)

    base = np.uint64(1 << 60)   # float64 spacing here is 256
    lut_big = np.zeros(n_skel * 4, dtype=np.uint64)
    for k in range(n_skel):
        o = k * 4
        # Skeletons 2j and 2j+1 share M_j, a merging segment, on their last two nodes.
        lut_big[o:o + 2] = base + np.uint64(2 * (k + 1) + 1)  # private to skeleton k
        lut_big[o + 2:o + 4] = base + np.uint64(2 * (k // 2 + 1))

    uniq = np.unique(lut_big)
    lut_small = (np.searchsorted(uniq, lut_big) + 1).astype(np.uint64)

    big = compute_erl_score(graph, lut_big, None, merge_threshold=0)
    big.compute_erl()
    small = compute_erl_score(graph, lut_small, None, merge_threshold=0)
    small.compute_erl()

    merging = [s for s in np.unique(lut_big) if len(set(np.flatnonzero(lut_big == s) // 4)) > 1]
    assert len(merging) == 24, "np.isin sorts, and promotes, only for a large set"
    assert small.erl[0] > 0, "degenerate fixture -- nothing left to lose"
    assert big.erl[0] == pytest.approx(small.erl[0]), (
        f"ERL changed under a bijective relabelling: {big.erl[0]} (huge ids) vs "
        f"{small.erl[0]} (small ids) -- ids are being compared through float64"
    )


def test_float64_route_would_have_conflated_those_ids():
    """Pins the premise of the test above: the float64 route really is lossy here."""
    M = np.uint64(1 << 60)
    C = M + np.uint64(1)

    # what the exclusion line must never become
    lossy = np.isin(np.array([C], dtype=np.uint64).astype(np.float64),
                    np.array([int(M)], dtype=np.int64).astype(np.float64))
    assert bool(lossy[0]), "premise broken: these ids no longer collide in float64"

    # what it currently is
    exact = np.isin(np.array([C], dtype=np.uint64), np.array([int(M)]))
    assert not bool(exact[0]), (
        "np.isin now promotes uint64 x int64 through float64 -- em_erl/eval.py's "
        "merging-segment exclusion is conflating distinct segment ids"
    )
