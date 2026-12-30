import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse

import numpy as np

from em_erl.io import read_vol, write_pkl
from em_erl.eval import (
    compute_segment_lut,
    compute_erl_score,
    print_skeleton_assignment_zero_stats,
)
from em_erl.erl import ERLGraph
from em_erl.far import (
    SkeletonTargets,
    SomaMask,
    far_volume_threshold,
    skeleton_far_counts_volume,
    skeleton_target_arrays,
)


def run_volume_eval(
    pred_path,
    gt_path,
    gt_resolution,
    gt_zrange="",
    gt_mask_path="",
    merge_threshold=0,
    erl_intervals=None,
    verbose=False,
    num_workers=1,
    chunk_num=1,
    far_merge_distance=0,
    soma_mask_path="",
    soma_scale=(1, 1, 1),
    soma_min_hits=100,
    far_merge_volume=None,
):
    far_merge_threshold = merge_threshold
    if far_merge_volume is not None:
        if far_merge_distance <= 0:
            raise ValueError("far_merge_volume needs far_merge_distance > 0")
        far_merge_threshold = far_volume_threshold(far_merge_volume, gt_resolution)
    print("Load data")
    if num_workers > 1:
        pred_seg = pred_path
        gt_mask = None if gt_mask_path == "" else gt_mask_path
    else:
        pred_seg = read_vol(pred_path)
        gt_mask = None if gt_mask_path == "" else read_vol(gt_mask_path)

    # erl graph: in physical unit
    gt_graph = ERLGraph.from_npz(gt_path)

    print("Compute seg lookup table for gt skeletons")
    # node position: need voxel unit
    node_position = gt_graph.get_nodes_position(gt_resolution)
    mask_zrange = None
    if gt_zrange != "":
        # need to trim the gt_graph
        z_start, z_end = [int(x) for x in gt_zrange.split(",")]
        ignore_id = (node_position[:, 0] < z_start) | (node_position[:, 0] > z_end)
        node_position[node_position[:, 0] < z_start, 0] = z_start
        node_position[node_position[:, 0] > z_end, 0] = z_end
        mask_zrange = (z_start, z_end + 1)

    node_segment_lut, mask_segment_id = compute_segment_lut(
        pred_seg,
        node_position,
        mask=gt_mask,
        chunk_num=chunk_num,
        num_workers=num_workers,
        mask_zrange=mask_zrange,
    )
    if gt_zrange != "":
        node_segment_lut[ignore_id] = 0

    print_skeleton_assignment_zero_stats(node_segment_lut)

    far_counts = None
    if far_merge_distance > 0:
        # gt graph coordinates are physical, in the same unit as gt_resolution
        print(f"Count segment voxels farther than {far_merge_distance} from the gt skeletons")
        soma = None if soma_mask_path == "" else SomaMask(soma_mask_path, scale=soma_scale)
        arrays = skeleton_target_arrays(
            gt_graph,
            gt_resolution,
            far_merge_distance,
            soma=soma,
            soma_min_hits=soma_min_hits,
            soma_zrange=mask_zrange,
        )
        if soma is not None:
            print(
                f"cell bodies hit by a gt skeleton (>= {soma_min_hits} voxel samples): "
                f"{len(soma.ids)} {dict(zip(arrays['soma_ids'].tolist(), arrays['soma_hits'].tolist()))}"
            )
        targets = SkeletonTargets(
            arrays, gt_graph.node_skeleton_index, node_segment_lut, soma=soma
        )
        far_counts = skeleton_far_counts_volume(
            pred_seg,
            gt_resolution,
            far_merge_distance,
            targets,
            chunk_num=chunk_num,
            zrange=mask_zrange,
        )
        n_far = int(np.count_nonzero(far_counts[1] > far_merge_threshold))
        print(f"(skeleton, segment) pairs with > {far_merge_threshold:g} far voxels: {n_far}")

    print("Compute erl")
    score = compute_erl_score(
        erl_graph=gt_graph,
        node_segment_lut=node_segment_lut,
        mask_segment_id=mask_segment_id,
        merge_threshold=merge_threshold,
        verbose=verbose,
        far_segment_counts=far_counts,
        far_merge_threshold=far_merge_threshold,
    )
    score.compute_erl(erl_intervals)
    score.print_erl()
    return score


def parse_args():
    """
    The `get_arguments` function is used to parse command line arguments for the ERL evaluation on small
    volume.
    :return: the parsed arguments from the command line.
    """
    parser = argparse.ArgumentParser(description="ERL evaluation on small volume")
    parser.add_argument(
        "-p",
        "--pred-path",
        type=str,
        help="path to the segmentation prediction",
        required=True,
    )
    parser.add_argument(
        "-g",
        "--gt-path",
        type=str,
        help="path to ground truth network-lite graph",
        default="",
    )
    parser.add_argument(
        "-r",
        "--gt-resolution",
        type=str,
        help="resolution of the ground truth skeleton (zyx-order). e.g., 30,32,32",
        required=True,
    )
    parser.add_argument(
        "-gz",
        "--gt-zrange",
        type=str,
        help='range of z in the gt. Full range of z if unspecified. Example: "0,979" for the first 980 slices',
        default="",
    )
    parser.add_argument(
        "-m",
        "--gt-mask-path",
        type=str,
        help="path to ground truth mask for false merge",
        default="",
    )
    parser.add_argument(
        "-t",
        "--merge-threshold",
        type=int,
        help="number of false merge voxels to classify a gt skel to have the false merge error",
        default=0,
    )
    parser.add_argument(
        "-d",
        "--far-merge-distance",
        type=float,
        help=(
            "count a segment as a false merge when more than merge-threshold of its "
            "voxels are farther than this distance from the gt skeleton it is scored for; same "
            "physical unit as --gt-resolution (e.g., 3000 for 3um in nm). 0 disables"
        ),
        default=0,
    )
    parser.add_argument(
        "--far-merge-volume",
        type=float,
        help=(
            "far volume above which --far-merge-distance counts a false merge, in the cubed "
            "unit of --gt-resolution (e.g., 1e11 for 100um^3 in nm^3). It replaces "
            "merge-threshold for the far voxels only. Default: merge-threshold voxels"
        ),
        default=None,
    )
    parser.add_argument(
        "--soma-mask",
        type=str,
        help=(
            "cell-body/nucleus instance mask for --far-merge-distance: instances that "
            "gt nodes fall in join the gt target (inside = near; distance is also "
            "measured to their surface)"
        ),
        default="",
    )
    parser.add_argument(
        "--soma-scale",
        type=str,
        help="zyx segmentation voxels per soma-mask voxel, e.g. 4,8,8",
        default="1,1,1",
    )
    parser.add_argument(
        "--soma-min-hits",
        type=int,
        help=(
            "skeleton samples (edges sampled every voxel) needed inside a soma "
            "instance to select it"
        ),
        default=100,
    )
    parser.add_argument(
        "-i",
        "--erl-intervals",
        type=str,
        help="compute erl for each range. e.g., 0,5000,50000,150000",
        default="",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        type=lambda x: (str(x).lower() == "true"),
        help="store detailed info",
        default=False,
    )
    parser.add_argument(
        "-o",
        "--output-path",
        type=str,
        help="output pickle file path (under results/ by default)",
        default="results/erl_score.pkl",
    )
    parser.add_argument(
        "-w",
        "--num-workers",
        type=int,
        help="number of worker processes for HDF5/Zarr segmentation sampling",
        default=1,
    )
    parser.add_argument(
        "-c",
        "--chunk-num",
        type=int,
        help="number of z chunks used for segmentation sampling",
        default=1,
    )
    result = parser.parse_args()
    result.gt_resolution = [float(x) for x in result.gt_resolution.split(",")]
    result.soma_scale = [int(x) for x in result.soma_scale.split(",")]
    result.erl_intervals = (
        [int(x) for x in result.erl_intervals.split(",")]
        if "," in result.erl_intervals
        else None
    )
    return result


def main():
    # python examples/eval_volume.py -p tests/data/vol_pred.h5 -g tests/data/gt_graph.npz -r 30,30,30 -m tests/data/vol_no-mask.h5
    # python examples/eval_volume.py -p pni_seg_32nm.h5 -g axon_graph.npz -r 30,32,32 -m axon_no-mask_erode2.h5 -i 5000,20000,50000,200000 -v True -t 30 -o results/axon_score.pkl
    args = parse_args()
    erl_score = run_volume_eval(
        args.pred_path,
        args.gt_path,
        args.gt_resolution,
        args.gt_zrange,
        args.gt_mask_path,
        args.merge_threshold,
        args.erl_intervals,
        args.verbose,
        args.num_workers,
        args.chunk_num,
        args.far_merge_distance,
        args.soma_mask,
        args.soma_scale,
        args.soma_min_hits,
        args.far_merge_volume,
    )
    if args.output_path != "":
        write_pkl(args.output_path, erl_score)


if __name__ == "__main__":
    main()
