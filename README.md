# erl
Evaluation script for expected run length (ERL)

## Highlights
- Efficient implementation: more than 10x speed up than [funlib implementation](https://github.com/funkelab/funlib.evaluate/blob/master/funlib/evaluate/run_length.py)
- Refined ERL definition (backward compatible):
    - `no-merge`: specify non-merging regions (for example, different semantic classes) with a mask, so false merges into forbidden regions are counted correctly.
    - `--merge-threshold`: specify merge tolerance (merge percentage / voxel-count threshold): allow minor false-merge contacts instead of immediately forcing a skeleton score to `0`.
- Reproduced FFN's result on j0126 dataset ([Januszewski et. al 2018](https://www.nature.com/articles/s41592-018-0049-4)): `examples/README.md` 

## Installation
  - Python `>=3.10` is required.
```
conda create -n erl-eval python=3.10 -y
conda activate erl-eval
# if only h5 files
pip install -e ".[h5]"
```

## Example
<table>
  <tr align=center>
    <td>Ground Truth<br/> (2 seg)</td><td>Prediction<br/> (1 false merge and 1 false split)</td><td>No-merge Mask</td>
  </tr>
  <tr>
    <td> <img src="tests/figure/test_gt.png" width = 360px></td>
    <td><img src="tests/figure/test_pred.png" width = 360px></td>
    <td><img src="tests/figure/test_mask.png" width = 360px></td>
  </tr>
</table>


- GT: Each of the two axons is around 4&mu;m and the total ERL is 4.275&mu;m.
- Prediction: One predicted axon is falsely merged with a dendrite. The other two predicted segments are falsely split (around 2&mu;m each).
- Naive ERL evaluation (defined in the [FFN paper](https://www.nature.com/articles/s41592-018-0049-4))
  - `python examples/eval_volume.py -p tests/data/vol_pred.h5 -g tests/data/gt_graph.npz -r 30,30,30`
  - ❌ The falsely merged segment is considered correct (ERL=4&mu;m), as the ground truth segments do not know the existence of other segments.
  - ✅ The ground truth axon matched with two falsely split segments has ERL=2&mu;m. It agrees with the intuition that 1 split error per 2&mu;m.
  - The total ERL=3.054&mu;m is overrated.
- Improved ERL evaluation with `no-merge` mask
  - `python examples/eval_volume.py -p tests/data/vol_pred.h5 -g tests/data/gt_graph.npz -r 30,30,30 -m tests/data/vol_no-mask.h5`
  - ✅ The falsely merged segment is considered wrong, as it merges with the `no-merge` mask. The corresponding gt segment has ERL=0&mu;m.
  - ✅ The falsely split segment is the same as above.
  - The total ERL=1.176&mu;m is reasonable.
- Merge-tolerant false-merge handling (`--merge-threshold`)
  - `python examples/eval_volume.py -p <pred.h5> -g <gt_graph.npz> -r 30,30,30 -m <no_merge_mask.h5> -t 30`
  - Small accidental merge contacts below the threshold are tolerated, instead of harshly zeroing the skeleton score for tiny false merges.

- Far-from-GT false merges (`--far-merge-distance`)
  - `python examples/eval_volume.py -p <pred.h5> -g <gt_graph.npz> -r 30,30,30 -d 3000 -t 50`
  - Sparse skeleton GT cannot see a merge with an unannotated neurite. A segment that follows a GT neurite stays within about one radius of its skeleton, so its voxels farther than `-d` (same unit as `-r`, e.g. 3000 nm = 3&mu;m) from that skeleton belong to something else. Distance is measured to the skeleton being scored, not to the nearest of all of them, which would hide a merge that runs near another GT neurite. Scores from versions before this change are not comparable.
  - A segment with more than `-t` voxels far from a GT skeleton is a false merge for that skeleton, which loses its edges on the segment if it overlaps it by at least `-t` nodes.
  - By default `-t` sets both the node overlap and the far voxel count, and 50 voxels is a tiny volume (0.0003&mu;m&sup3; at 18x18x20 nm), so a thin sliver past `-d` is enough. Set the far part on its own with `--far-merge-volume`, in the cubed unit of `-r`: `-d 7500 -t 50 --far-merge-volume 1e11` needs 50 nodes and more than 100&mu;m&sup3; beyond 7.5&mu;m.
  - On the example above, `-d 300` without a mask gives the same ERL (1.170&mu;m) as the hand-drawn `no-merge` mask.
  - Cell bodies are wider than `-d` (soma radius ~5&mu;m). Pass a cell-body or nucleus instance mask with `--soma-mask cb.h5 --soma-scale 4,8,8` (segmentation voxels per mask voxel): the instances a GT skeleton passes through join its own target. Edges are sampled every voxel before the lookup, because a GT skeleton often spans a soma with one long edge and has no node inside it; an instance needs `--soma-min-hits` samples (default 100) to be selected. On test_50 with `yl_cb_80nm_neuron.h5` (`--soma-scale 4,8,8`) every soma gets 441-4362 samples and the only stray contact gets 1. A voxel inside one is near, and distance is also measured to their surface, so cytoplasm within `-d` of a nucleus mask is covered. Cytoplasm farther out is not: `yl_cb_80nm_neuron.h5` marks nuclei, and one very large test_50 cell (instance 456) has cytoplasm more than 5&mu;m from its nucleus. Other instances stay far, so a merge into another cell body still counts.
  - Distances are Euclidean in physical units, to points sampled every `d/50` along each skeleton edge and every `d/20` on soma surfaces. The cut allows for the gaps, so a voxel within `d` is never far; it moves outward by less than `d/20000` for the skeleton (0.15 nm at 3&mu;m) and `d/3000` with a soma mask (1 nm). Needs `scipy` (`pip install -e ".[far]"`).
  - Chunked volumes: set `far_merge_distance` and `resolution` (and optionally `far_merge_volume`, `soma_mask`, `soma_scale`, `soma_min_hits`) in the `eval_volume_chunk` config; `--init-only` writes `far_target.npz` (skeleton plus selected soma surface points) once; then run the LUT stage and `--reduce`, then the same map step with `--far` (local, `--chunk-index` or `--sbatch`), then `--score`. The far stage reads every chunk, including chunks with no skeleton nodes. LUT and far files record the settings, skeleton, soma mask and LUT they came from. `far_merge_volume` is applied at `--score`, so changing it needs no new `--far` run. Files from other inputs, or from versions that assigned nodes to the wrong segments, are mapped again, and `--reduce`, `--far` and `--score` refuse them. Not detected: a segmentation rewritten under the same path (use a new `workflow_root`), and a soma mask overwritten in place with the same size and timestamps.

## Parallel evaluation
For large HDF5/Zarr volumes, run segmentation sampling with multiple worker processes:
```
python examples/eval_volume.py -p pred.h5 -g gt_graph.npz -r 30,30,30 \
  -m mask.h5 --num-workers 4
```


# Change Log
---
- [Funkelab](https://github.com/funkelab): [Original implementation](https://github.com/funkelab/funlib.evaluate/blob/master/funlib/evaluate/run_length.py) with `networkx`, which requires much memory.
- [jasonkena](https://jasonkena.github.io/): Designed a `networkx-lite` class that only keeps relevant info, which is still costly to compute.
- current: Uses flat-array `ERLGraph` storage (node arrays + edge arrays + `edge_ptr`), precomputed edge lengths, and detailed error statistics.
