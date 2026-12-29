import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
import copy
import hashlib
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import textwrap
import time
from types import SimpleNamespace

import numpy as np

from em_erl.io import (
    StaleFileError,
    load_skeletons,
    read_h5,
    read_h5_key,
    read_vol,
    write_atomic,
    write_h5,
)
from em_erl.erl import ERLGraph, floor_voxel, skel_to_erlgraph
from em_erl.eval import (
    combine_segment_lut_tile_zyx,
    compute_segment_lut_tile_zyx,
    score_graph_with_lut,
)
from em_erl.far import (
    SkeletonTargets,
    SomaMask,
    accumulate_skeleton_counts,
    far_volume_threshold,
    read_skeleton_counts,
    skeleton_far_counts,
    skeleton_target_arrays,
    write_skeleton_counts,
)


DEFAULT_CONDA_INIT = "/projects/weilab/weidf/lib/miniconda3/bin/activate"
DEFAULT_CONDA_ENV = "pytc"


class WaitTimeoutError(RuntimeError):
    def __init__(self, message, missing_chunks):
        super().__init__(message)
        self.missing_chunks = missing_chunks


def _coerce_override_value(value):
    for caster in (int, float):
        try:
            return caster(value)
        except ValueError:
            pass
    return value


def apply_overrides(config, overrides):
    config = copy.deepcopy(config)
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Invalid override {override!r}; expected key=value")
        key, value = override.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid override {override!r}; empty key")
        target = config
        parts = key.split(".")
        for part in parts[:-1]:
            child = target.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError(f"Override parent {part!r} is not a mapping")
            target = child
        target[parts[-1]] = _coerce_override_value(value.strip())
    return config


def parse_range(spec):
    if isinstance(spec, str):
        values = [x.strip() for x in spec.split(",") if x.strip() != ""]
        if len(values) != 3:
            raise ValueError(
                f"Range string {spec!r} must be 'start,stop,step'"
            )
        start, stop, step = [int(x) for x in values]
        return list(range(start, stop, step))
    if isinstance(spec, int):
        return [int(spec)]
    try:
        return [int(x) for x in spec]
    except TypeError as exc:
        raise ValueError(f"Range must be a list or 'start,stop,step', got {spec!r}") from exc


def parse_factor(spec):
    if spec is None:
        factor = [1, 1, 1]
    elif isinstance(spec, str):
        factor = [int(x.strip()) for x in spec.split(",") if x.strip() != ""]
    else:
        factor = [int(x) for x in spec]
        if any(a != float(b) for a, b in zip(factor, spec)):
            raise ValueError(f"factor entries must be whole voxels, got {spec!r}")
    if len(factor) != 3:
        raise ValueError(f"factor must have length 3, got {factor!r}")
    return factor


def normalize_config(config):
    cfg = dict(config)
    required = ["seg_path_format", "workflow_root", "z_range", "y_range", "x_range"]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")

    cfg["workflow_root"] = str(Path(cfg["workflow_root"]).expanduser())
    cfg["z_range"] = parse_range(cfg["z_range"])
    cfg["y_range"] = parse_range(cfg["y_range"])
    cfg["x_range"] = parse_range(cfg["x_range"])
    cfg["factor"] = parse_factor(cfg.get("factor", [1, 1, 1]))
    cfg["seg_oset"] = int(cfg.get("seg_oset", 0))
    cfg["merge_threshold"] = int(cfg.get("merge_threshold", 50))
    cfg["num_workers"] = int(cfg.get("num_workers", 1))
    cfg["backend"] = cfg.get("backend", "multiprocess")
    cfg["dataset"] = cfg.get("dataset", None) or None
    cfg["output_path"] = cfg.get("output_path", "")
    cfg["slurm"] = dict(cfg.get("slurm") or {})
    # far-from-gt false merges: physical distance and the zyx voxel size of the
    # segmentation (the workflow graph is in voxel units). 0 disables.
    cfg["far_merge_distance"] = float(cfg.get("far_merge_distance", 0) or 0)
    resolution = cfg.get("resolution")
    if isinstance(resolution, str):
        resolution = [float(x) for x in resolution.split(",") if x.strip() != ""]
    cfg["resolution"] = None if resolution is None else [float(x) for x in resolution]
    if cfg["resolution"] is not None and len(cfg["resolution"]) != 3:
        raise ValueError(f"resolution must have 3 zyx entries, got {cfg['resolution']!r}")
    if cfg["far_merge_distance"] > 0 and cfg["resolution"] is None:
        raise ValueError("far_merge_distance needs resolution (zyx voxel size, same unit)")
    # far volume (cubed unit of resolution) above which a pair is a false merge;
    # unset: merge_threshold voxels. Used by --score only, so changing it keeps the far files.
    volume = cfg.get("far_merge_volume")
    cfg["far_merge_volume"] = None if volume in (None, "") else float(volume)
    if cfg["far_merge_volume"] is not None:
        if cfg["far_merge_distance"] <= 0:
            raise ValueError("far_merge_volume needs far_merge_distance > 0")
        far_volume_threshold(cfg["far_merge_volume"], cfg["resolution"])  # refuse a bad value now
    # optional cell-body instance mask joining the gt target for the far test
    cfg["soma_mask"] = cfg.get("soma_mask", "") or ""
    cfg["soma_dataset"] = cfg.get("soma_dataset", None) or None
    cfg["soma_scale"] = parse_factor(cfg.get("soma_scale", [1, 1, 1]))
    cfg["soma_min_hits"] = int(cfg.get("soma_min_hits", 100))
    return cfg


def build_config(config_path=None, overrides=None, config_data=None):
    if config_data is None:
        if config_path is None:
            raise ValueError("config_path is required")
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML is required to load --config YAML files") from exc
        with open(config_path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        block = raw.get("eval_volume_chunk", {})
    else:
        block = config_data.get("eval_volume_chunk", config_data)

    cfg = apply_overrides(block, overrides or [])
    # SLURM workers read the YAML file again and need the same overrides.
    cfg["_overrides"] = [*block.get("_overrides", []), *(overrides or [])]
    if config_path is not None:
        cfg["_config_path"] = str(Path(config_path).expanduser().resolve())
    return normalize_config(cfg)


def build_chunk_list(config):
    cfg = normalize_config(config)
    return list(itertools.product(cfg["z_range"], cfg["y_range"], cfg["x_range"]))


def _as_chunk_list(config_or_chunks):
    if isinstance(config_or_chunks, dict):
        return build_chunk_list(config_or_chunks)
    return list(config_or_chunks)


def chunk_index_to_key(config_or_chunks, index):
    chunks = _as_chunk_list(config_or_chunks)
    index = int(index)
    if index < 0 or index >= len(chunks):
        raise IndexError(f"chunk index {index} out of range 0..{len(chunks) - 1}")
    return chunks[index]


def chunk_key_to_index(config_or_chunks, key):
    chunks = _as_chunk_list(config_or_chunks)
    key = tuple(int(x) for x in key)
    try:
        return chunks.index(key)
    except ValueError as exc:
        raise ValueError(f"chunk key {key!r} is not in the configured grid") from exc


def vertices_path(config):
    return str(Path(config["workflow_root"]) / "gt_vertices.h5")


def graph_path(config):
    return str(Path(config["workflow_root"]) / "gt_graph.npz")


def lut_output_path_format(config):
    return str(Path(config["workflow_root"]) / "lut" / "%04d_%d_%d.h5")


def combined_lut_path(config):
    return str(Path(config["workflow_root"]) / "seg_lut_all.h5")


def partial_lut_path(config, key):
    return lut_output_path_format(config) % tuple(key)


def far_output_path_format(config):
    return str(Path(config["workflow_root"]) / "far" / "%04d_%d_%d.h5")


def far_target_path(config):
    return str(Path(config["workflow_root"]) / "far_target.npz")


def partial_far_path(config, key):
    return far_output_path_format(config) % tuple(key)


def partial_path(config, key, stage="lut"):
    if stage == "far":
        return partial_far_path(config, key)
    return partial_lut_path(config, key)


def expected_partial_lut_paths(config):
    cfg = normalize_config(config)
    return [partial_lut_path(cfg, key) for key in build_chunk_list(cfg)]


def print_workflow_summary(config, graph=None):
    cfg = normalize_config(config)
    chunks = build_chunk_list(cfg)
    print(f"workflow_root: {cfg['workflow_root']}")
    print(
        "grid: "
        f"z={len(cfg['z_range'])}, y={len(cfg['y_range'])}, "
        f"x={len(cfg['x_range'])}, chunks={len(chunks)}"
    )
    print(f"factor: {cfg['factor']}")
    print(f"backend: {cfg['backend']}")
    if graph is not None:
        print(
            "graph: "
            f"skeletons={graph.num_skeletons}, nodes={graph.num_nodes}, "
            f"edges={graph.num_edges}"
        )
    print(f"vertices: {vertices_path(cfg)}")
    print(f"graph_npz: {graph_path(cfg)}")
    print(f"partial_lut_format: {lut_output_path_format(cfg)}")
    print(f"combined_lut: {combined_lut_path(cfg)}")
    if cfg["far_merge_distance"] > 0:
        print(
            f"far_merge_distance: {cfg['far_merge_distance']} "
            f"(resolution zyx {cfg['resolution']})"
        )
        print(f"partial_far_format: {far_output_path_format(cfg)}")


def init_workflow(config):
    cfg = normalize_config(config)
    Path(cfg["workflow_root"]).mkdir(parents=True, exist_ok=True)

    if cfg.get("gt_graph"):
        graph = ERLGraph.from_npz(cfg["gt_graph"])
    elif cfg.get("gt_skeleton"):
        skeletons = load_skeletons(cfg["gt_skeleton"])
        graph = skel_to_erlgraph(skeletons)
    else:
        raise ValueError("Config must provide gt_skeleton or gt_graph for --init-only")

    pts = graph.get_nodes_position(None)
    write_atomic(graph_path(cfg), graph.save_npz)
    write_atomic(vertices_path(cfg), lambda path: write_h5(path, pts))
    if cfg["far_merge_distance"] > 0:
        build_far_target(cfg, graph)
    print("initialized chunked volume evaluation workflow")
    print_workflow_summary(cfg, graph)
    return graph


def _chunk_indices_from_range(chunk_range):
    out = []
    if not chunk_range:
        return out
    for part in chunk_range.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_str, end_str = part.split("-", 1)
            start = int(start_str)
            end = int(end_str)
            if end < start:
                raise ValueError(f"Invalid chunk range {part!r}: end < start")
            out.extend(range(start, end + 1))
        else:
            out.append(int(part))
    return out


def _resolve_chunk(cfg, chunk_index=None, chunk_key=None):
    if chunk_key is None:
        if chunk_index is None:
            env_index = os.environ.get("SLURM_ARRAY_TASK_ID")
            if env_index is None:
                raise ValueError("chunk_index is required outside a SLURM array task")
            chunk_index = int(env_index)
        chunk_key = chunk_index_to_key(cfg, chunk_index)
    else:
        chunk_key = tuple(int(x) for x in chunk_key)
        chunk_index = chunk_key_to_index(cfg, chunk_key)
    return chunk_index, chunk_key


_FAR_CACHE = {}


def _soma_mask(cfg, ids=None):
    if cfg["soma_mask"] == "":
        return None
    return SomaMask(cfg["soma_mask"], scale=cfg["soma_scale"], ids=ids, dataset=cfg["soma_dataset"])


def _digest(*items):
    """Hash of arrays and JSON-able settings."""
    sha = hashlib.sha256()
    for item in items:
        if isinstance(item, np.ndarray):
            sha.update(f"{item.dtype.str}{item.shape}".encode())
            sha.update(np.ascontiguousarray(item).tobytes())
        else:
            sha.update(json.dumps(item, sort_keys=True).encode())
    return sha.hexdigest()


def _file_stamp(path):
    """Size, times and inode of a file (of every file in a Zarr directory); None if missing.

    A copied mtime does not hide a replaced file: ctime and inode still differ.
    """
    if not path or not os.path.exists(path):
        return None
    if os.path.isdir(path):
        files = sorted(p for p in Path(path).rglob("*") if p.is_file())
        return [[str(p.relative_to(path)), *_file_stamp(p)] for p in files]
    stat = os.stat(path)
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]


def _workflow_points(cfg):
    """Voxel index of every graph node, from the file that scoring uses."""
    with np.load(graph_path(cfg)) as graph:
        return floor_voxel(graph["node_coords_zyx"])


def _lut_key(cfg, pts):
    """Digest of everything a partial LUT is computed from, except the segmentation
    content. The tag changes when the code gives other values for the same inputs."""
    return _digest(
        "lut-2",
        pts,
        [cfg["seg_path_format"], cfg["dataset"], cfg["factor"], cfg["seg_oset"]],
    )


def _combined_lut_key(cfg, pts):
    """Like ``_lut_key``, plus the grid: partial LUTs stay valid when it grows."""
    return _digest(_lut_key(cfg, pts), [cfg["z_range"], cfg["y_range"], cfg["x_range"]])


def _load_combined_lut(cfg, pts):
    path = combined_lut_path(cfg)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing; run the LUT stage and --reduce first")
    try:
        return read_h5(path, key=_combined_lut_key(cfg, pts))
    except StaleFileError as exc:
        raise StaleFileError(
            f"{path} does not match the current settings or skeleton; "
            "run the LUT stage and --reduce again"
        ) from exc


def _far_target_key(cfg, graph, soma_stamp):
    """Digest of everything far_target.npz is computed from."""
    return _digest(
        "far-target-3",
        graph.node_coords_zyx,
        graph.node_skeleton_index,
        graph.edge_u,
        graph.edge_v,
        [cfg["resolution"], cfg["far_merge_distance"]],
        [cfg["soma_mask"], cfg["soma_dataset"], cfg["soma_scale"], cfg["soma_min_hits"]],
        soma_stamp,
    )


def _far_run(cfg, graph=None, lut=None):
    """Inputs of the far stage, each read once, and the keys computed from them.

    Another job may replace any file of the workflow at any time, so nothing is read
    a second time after it went into a key.
    """
    if cfg["far_merge_distance"] <= 0:
        raise ValueError("--far needs far_merge_distance > 0 in the config")
    if graph is None:
        graph = ERLGraph.from_npz(graph_path(cfg))
    if lut is None:
        lut = _load_combined_lut(cfg, graph.get_nodes_position(None))
    soma_stamp = _file_stamp(cfg["soma_mask"])
    target_key = _far_target_key(cfg, graph, soma_stamp)
    # A changed setting, skeleton, soma or LUT must not reuse counts from an earlier
    # run in the same workflow_root.
    key = _digest(
        "far-3",
        target_key,
        lut,
        [cfg["far_merge_distance"], cfg["seg_path_format"], cfg["dataset"]],
        [cfg["factor"], cfg["seg_oset"]],
    )
    return SimpleNamespace(
        graph=graph,
        lut=lut,
        soma_stamp=soma_stamp,
        target_key=target_key,
        key=key,
    )


def far_counts_key(cfg):
    """Digest of everything a partial far file is computed from, except the
    segmentation content."""
    return _far_run(normalize_config(cfg)).key


def _check_soma_unchanged(cfg, soma_stamp):
    if _file_stamp(cfg["soma_mask"]) != soma_stamp:
        raise RuntimeError(f"{cfg['soma_mask']} changed while it was read; run --far again")


def build_far_target(cfg, graph=None):
    """Write far_target.npz: ``skeleton_target_arrays`` of the gt graph."""
    cfg = normalize_config(cfg)
    if graph is None:
        graph = ERLGraph.from_npz(graph_path(cfg))
    _build_far_target(cfg, graph, _file_stamp(cfg["soma_mask"]))
    return far_target_path(cfg)


def _build_far_target(cfg, graph, soma_stamp):
    """``skeleton_target_arrays``, also written to far_target.npz."""
    soma = _soma_mask(cfg)
    try:
        arrays = skeleton_target_arrays(
            graph,
            cfg["resolution"],
            cfg["far_merge_distance"],
            coord_resolution=cfg["resolution"],
            soma=soma,
            soma_min_hits=cfg["soma_min_hits"],
        )
    finally:
        if soma is not None:
            soma.close()
    if soma is not None:
        soma_ids, soma_hits = arrays["soma_ids"], arrays["soma_hits"]
        _check_soma_unchanged(cfg, soma_stamp)
        print(
            f"soma: {len(soma_ids)} instances hit by the gt skeleton "
            f"(>= {cfg['soma_min_hits']} voxel samples): "
            f"{dict(zip(soma_ids.tolist(), soma_hits.tolist()))}; "
            f"{len(arrays['surface'])} surface points"
        )

        def write_ids(tmp):
            with open(tmp, "w") as handle:
                handle.write("# soma_id\tskeleton_voxel_samples\n")
                for sid, hit in zip(soma_ids.tolist(), soma_hits.tolist()):
                    handle.write(f"{sid}\t{hit}\n")

        write_atomic(Path(cfg["workflow_root"]) / "far_soma_ids.txt", write_ids)
    path = far_target_path(cfg)
    write_atomic(
        path,
        lambda tmp: np.savez(
            tmp,
            **arrays,
            key=_far_target_key(cfg, graph, soma_stamp),
        ),
    )
    print(f"wrote far target: {path} ({len(arrays['points'])} skeleton points)")
    return arrays


def _load_far_target(cfg, run):
    path = far_target_path(cfg)
    if os.path.exists(path):
        with np.load(path) as target:
            if "key" in target and str(target["key"]) == run.target_key:
                return dict(target)
        print(f"far target is out of date, rebuilding: {path}")
    return _build_far_target(cfg, run.graph, run.soma_stamp)


def _far_inputs(cfg, run):
    """``SkeletonTargets`` and the soma mask they read, cached per process."""
    if run.key not in _FAR_CACHE:
        arrays = _load_far_target(cfg, run)
        # One process per core: a pool worker must not start threads of its own.
        workers = 1 if multiprocessing.parent_process() is not None else -1
        for _, soma in _FAR_CACHE.values():
            if soma is not None:
                soma.close()
        _FAR_CACHE.clear()
        soma = _soma_mask(cfg)
        targets = SkeletonTargets(
            arrays, run.graph.node_skeleton_index, run.lut, soma=soma, workers=workers
        )
        _FAR_CACHE[run.key] = targets, soma
    return _FAR_CACHE[run.key][0]


def run_far_chunk(config, chunk_index=None, chunk_key=None, run=None):
    """Count far voxels per (skeleton, segment) pair in one segmentation chunk.

    Every chunk is read, including chunks without skeleton nodes: a segment that
    touches a skeleton elsewhere can run into any chunk. An existing output is kept
    only when its key matches the current inputs (``run``, default ``_far_run``).
    """
    cfg = normalize_config(config)
    run = _far_run(cfg) if run is None else run
    chunk_index, chunk_key = _resolve_chunk(cfg, chunk_index, chunk_key)
    output_path = partial_far_path(cfg, chunk_key)
    if read_h5_key(output_path) == run.key:
        return output_path
    targets = _far_inputs(cfg, run)
    seg_path = cfg["seg_path_format"] % tuple(chunk_key)
    print(f"computing far counts: {output_path}")
    seg = read_vol(seg_path, cfg["dataset"])
    far = skeleton_far_counts(
        seg,
        cfg["resolution"],
        cfg["far_merge_distance"],
        targets,
        offset_zyx=np.array(chunk_key) * np.array(cfg["factor"]),
        seg_oset=cfg["seg_oset"],
    )
    _check_soma_unchanged(cfg, run.soma_stamp)
    write_atomic(
        output_path, lambda path: write_skeleton_counts(path, *far, key=run.key)
    )
    print(f"chunk {chunk_index} key={chunk_key} far pairs={len(far[0])} output={output_path}")
    return output_path


def run_chunk(config, chunk_index=None, chunk_key=None, pts=None, lut_key=None):
    """Write the partial LUT of one chunk; ``pts`` and ``lut_key`` belong together."""
    cfg = normalize_config(config)
    chunk_index, chunk_key = _resolve_chunk(cfg, chunk_index, chunk_key)
    if pts is None:
        pts, lut_key = _workflow_points(cfg), None
    if lut_key is None:
        lut_key = _lut_key(cfg, pts)

    z, y, x = chunk_key
    compute_segment_lut_tile_zyx(
        cfg["seg_path_format"],
        [z],
        [y],
        [x],
        pts,
        lut_output_path_format(cfg),
        factor=cfg["factor"],
        dataset=cfg["dataset"],
        seg_oset=cfg["seg_oset"],
        key=lut_key,
    )
    output_path = partial_lut_path(cfg, chunk_key)
    print(f"chunk {chunk_index} key={chunk_key} output={output_path}")
    return output_path


def run_chunk_indices(config, chunk_indices, stage="lut"):
    cfg = normalize_config(config)
    if stage == "far":
        run = _far_run(cfg)
        return [run_far_chunk(cfg, chunk_index=index, run=run) for index in chunk_indices]
    pts = _workflow_points(cfg)
    lut_key = _lut_key(cfg, pts)
    return [
        run_chunk(cfg, chunk_index=index, pts=pts, lut_key=lut_key) for index in chunk_indices
    ]


def _set_worker_thread_env():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"


def _run_chunk_subset_worker(payload):
    config, indices, stage = payload
    _set_worker_thread_env()
    return run_chunk_indices(config, indices, stage=stage)


def run_chunks_local(config, chunk_indices=None, num_workers=1, stage="lut"):
    cfg = normalize_config(config)
    chunks = build_chunk_list(cfg)
    if chunk_indices is None:
        chunk_indices = list(range(len(chunks)))
    else:
        chunk_indices = [int(x) for x in chunk_indices]
    if len(chunk_indices) == 0:
        return []

    num_workers = max(1, int(num_workers))
    print(f"mapping {len(chunk_indices)} chunks ({stage}) with {num_workers} local worker(s)")
    if num_workers == 1:
        return run_chunk_indices(cfg, chunk_indices, stage=stage)

    subsets = [
        chunk_indices[i::num_workers]
        for i in range(num_workers)
        if len(chunk_indices[i::num_workers]) > 0
    ]
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=len(subsets)) as pool:
        nested = pool.map(
            _run_chunk_subset_worker, [(cfg, subset, stage) for subset in subsets]
        )
    return [path for group in nested for path in group]


def _slurm_value(slurm, *keys, default=""):
    for key in keys:
        if key in slurm:
            return slurm[key]
    return default


def _worker_args(cfg, config_path):
    """Quoted ``--config`` and overrides that give another process the same config."""
    config = shlex.quote(str(config_path))
    return " ".join([config, *map(shlex.quote, cfg.get("_overrides", []))])


def build_sbatch_script(config, config_path=None, stage="lut"):
    cfg = normalize_config(config)
    n_chunks = len(build_chunk_list(cfg))
    if n_chunks <= 0:
        raise ValueError("Cannot build sbatch script for an empty chunk grid")
    slurm = cfg.get("slurm", {})
    abs_config = Path(config_path or cfg.get("_config_path", "")).expanduser()
    if str(abs_config) == ".":
        raise ValueError("config_path is required to build an sbatch script")
    abs_config = abs_config.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    slurm_dir = Path(cfg["workflow_root"]) / "slurm_outputs"
    conda_init = _slurm_value(slurm, "conda_init", default=DEFAULT_CONDA_INIT)
    conda_env = _slurm_value(slurm, "conda_env", default=DEFAULT_CONDA_ENV)
    far_flag = " --far" if stage == "far" else ""

    return textwrap.dedent(
        f"""\
        #!/bin/bash
        #SBATCH --job-name=eval_volume_chunk
        #SBATCH --array=0-{n_chunks - 1}
        #SBATCH --partition={_slurm_value(slurm, "partition", default="default")}
        #SBATCH --mem={_slurm_value(slurm, "mem", default="16G")}
        #SBATCH --cpus-per-task={_slurm_value(slurm, "cpus_per_task", "cpus-per-task", default=1)}
        #SBATCH --time={_slurm_value(slurm, "time", default="12:00:00")}
        #SBATCH --output={slurm_dir}/%A_%a.out
        #SBATCH --error={slurm_dir}/%A_%a.err

        set -euo pipefail
        cd {shlex.quote(str(repo_root))}
        source {conda_init} {conda_env}
        python -u examples/eval_volume_chunk.py --config {_worker_args(cfg, abs_config)} --chunk-index $SLURM_ARRAY_TASK_ID{far_flag}
        """
    )


def submit_sbatch(config, config_path=None, stage="lut"):
    cfg = normalize_config(config)
    slurm_dir = Path(cfg["workflow_root"]) / "slurm_outputs"
    slurm_dir.mkdir(parents=True, exist_ok=True)
    script = build_sbatch_script(cfg, config_path=config_path, stage=stage)
    with tempfile.NamedTemporaryFile("w", suffix=".sbatch", delete=False) as handle:
        handle.write(script)
        script_path = handle.name

    result = subprocess.run(
        ["sbatch", script_path],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip(), file=sys.stderr)
    monitor_config = Path(config_path or cfg.get("_config_path", "")).expanduser().resolve()
    print(
        "monitor: "
        f"python examples/eval_volume_chunk.py --config {_worker_args(cfg, monitor_config)} --wait"
        + (" --far" if stage == "far" else "")
    )
    return result


def _stage_key(cfg, stage):
    return _far_run(cfg).key if stage == "far" else _lut_key(cfg, _workflow_points(cfg))


def _missing_chunks(config, chunks=None, stage="lut", key=None):
    """``(index, chunk key, path)`` of chunks without output, or with output computed
    from other inputs. ``chunks`` holds ``(index, chunk key)``, default the whole grid."""
    cfg = normalize_config(config)
    if key is None:
        key = _stage_key(cfg, stage)
    if chunks is None:
        chunks = enumerate(build_chunk_list(cfg))
    paths = [(index, chunk, partial_path(cfg, chunk, stage)) for index, chunk in chunks]
    return [item for item in paths if read_h5_key(item[2]) != key]


def _format_missing_message(prefix, missing, total):
    lines = [f"{prefix}; missing {len(missing)}/{total} chunks:"]
    for index, key, path in missing[:20]:
        lines.append(f"  chunk {index} key={key} path={path}")
    if len(missing) > 20:
        lines.append(f"  ... {len(missing) - 20} more")
    return "\n".join(lines)


def wait_for_completion(
    config,
    wait_timeout=0,
    stall_timeout=600,
    poll_interval=10,
    stage="lut",
):
    cfg = normalize_config(config)
    chunks = build_chunk_list(cfg)
    total = len(chunks)
    if total == 0:
        print("done 0/0")
        return True

    wait_timeout = float(wait_timeout or 0)
    stall_timeout = float(stall_timeout or 0)
    poll_interval = max(0.01, float(poll_interval))
    started = time.monotonic()
    last_progress = started
    last_done = -1
    last_print = 0.0
    key = _stage_key(cfg, stage)
    pending = list(enumerate(chunks))

    while True:
        missing = _missing_chunks(cfg, pending, stage=stage, key=key)
        pending = [(index, chunk) for index, chunk, _ in missing]
        done = total - len(missing)
        now = time.monotonic()
        if done != last_done:
            last_progress = now
            last_done = done
            print(f"done {done}/{total}")
            last_print = now
        elif now - last_print >= poll_interval:
            print(f"done {done}/{total}")
            last_print = now

        if done == total:
            print(f"all partial {stage} files present")
            return True

        if wait_timeout > 0 and now - started >= wait_timeout:
            raise WaitTimeoutError(
                _format_missing_message("wait timeout reached", missing, total),
                missing,
            )

        if stall_timeout > 0 and now - last_progress >= stall_timeout:
            raise WaitTimeoutError(
                _format_missing_message("stall timeout reached", missing, total),
                missing,
            )

        sleep_for = poll_interval
        if wait_timeout > 0:
            sleep_for = min(sleep_for, max(0.01, wait_timeout - (now - started)))
        if stall_timeout > 0:
            sleep_for = min(sleep_for, max(0.01, stall_timeout - (now - last_progress)))
        time.sleep(sleep_for)


def reduce_and_score(config, do_reduce=True, do_score=False):
    cfg = normalize_config(config)
    lut = None
    score = None
    if not (do_reduce or do_score):
        return lut, score
    graph = ERLGraph.from_npz(graph_path(cfg))
    pts = graph.get_nodes_position(None)
    total = len(build_chunk_list(cfg))
    if do_reduce:
        lut_key = _lut_key(cfg, pts)
        missing = _missing_chunks(cfg, key=lut_key)
        if missing:
            raise FileNotFoundError(
                _format_missing_message(
                    "partial LUTs incomplete or out of date; run the LUT stage first",
                    missing,
                    total,
                )
            )
        lut = combine_segment_lut_tile_zyx(
            cfg["z_range"],
            cfg["y_range"],
            cfg["x_range"],
            lut_output_path_format(cfg),
            key=lut_key,
        )
        write_atomic(
            combined_lut_path(cfg),
            lambda path: write_h5(path, lut, key=_combined_lut_key(cfg, pts)),
        )
        print(f"wrote combined LUT: {combined_lut_path(cfg)} ({len(lut)} nodes)")

    if do_score:
        if lut is None:
            lut = _load_combined_lut(cfg, pts)
        far_counts = None
        far_merge_threshold = cfg["merge_threshold"]
        if cfg["far_merge_volume"] is not None:
            far_merge_threshold = far_volume_threshold(cfg["far_merge_volume"], cfg["resolution"])
        if cfg["far_merge_distance"] > 0:
            run = _far_run(cfg, graph, lut)
            missing = _missing_chunks(cfg, stage="far", key=run.key)
            if missing:
                raise FileNotFoundError(
                    _format_missing_message(
                        "far counts incomplete; run --far first", missing, total
                    )
                )
            far_counts = accumulate_skeleton_counts(
                read_skeleton_counts(partial_far_path(cfg, key), key=run.key)
                for key in build_chunk_list(cfg)
            )
            n_far = int(np.count_nonzero(far_counts[1] > far_merge_threshold))
            print(
                f"far_merge_distance={cfg['far_merge_distance']}: "
                f"{n_far} (skeleton, segment) pairs with > {far_merge_threshold:g} far voxels"
            )
        score = score_graph_with_lut(
            graph,
            lut,
            merge_threshold=cfg["merge_threshold"],
            output_path=cfg["output_path"],
            lut_source=combined_lut_path(cfg),
            far_segment_counts=far_counts,
            far_merge_threshold=far_merge_threshold,
        )
    return lut, score


def build_parser():
    parser = argparse.ArgumentParser(
        description="Map, reduce, and score ERL node LUTs from chunked segmentation files."
    )
    parser.add_argument("--config", required=True, help="YAML file with volume_eval_chunk block")
    parser.add_argument("--init-only", action="store_true", help="build graph and shared vertices, then exit")
    parser.add_argument("--chunk-index", type=int, help="flat chunk index to map")
    parser.add_argument("--chunk-range", default="", help="inclusive chunk range, e.g. 0-15 or 0-3,8")
    parser.add_argument("--parallel", type=int, help="map chunks locally with this many processes")
    parser.add_argument("--local", action="store_true", help="force local multiprocess backend")
    parser.add_argument("--sbatch", action="store_true", help="submit a SLURM array job")
    parser.add_argument("--wait", action="store_true", help="wait until every partial LUT file exists")
    parser.add_argument("--wait-timeout", type=float, default=0, help="max seconds to wait; 0 means no cap")
    parser.add_argument("--stall-timeout", type=float, default=600, help="seconds without progress before failing")
    parser.add_argument("--poll-interval", type=float, default=10, help="seconds between wait progress polls")
    parser.add_argument("--reduce", action="store_true", help="combine all partial LUTs")
    parser.add_argument(
        "--far",
        action="store_true",
        help=(
            "map/wait the far-from-gt stage instead of the LUT stage "
            "(needs far_merge_distance, resolution and a reduced LUT)"
        ),
    )
    parser.add_argument("--score", action="store_true", help="score ERL from gt_graph.npz and seg_lut_all.h5")
    parser.add_argument("overrides", nargs="*", help="config overrides as key=value")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        cfg = build_config(args.config, args.overrides)
        backend = (
            "slurm"
            if args.sbatch
            else "multiprocess"
            if args.local
            else cfg.get("backend", "multiprocess")
        )
        cfg["backend"] = backend

        if args.init_only:
            init_workflow(cfg)
            return 0

        stage = "far" if args.far else "lut"

        if args.sbatch:
            submit_sbatch(cfg, config_path=args.config, stage=stage)
            return 0

        explicit_chunk_indices = []
        if args.chunk_index is not None:
            explicit_chunk_indices.append(args.chunk_index)
        explicit_chunk_indices.extend(_chunk_indices_from_range(args.chunk_range))

        has_high_level_action = any(
            [args.wait, args.reduce, args.score, args.parallel is not None, args.local]
        )
        if (
            not explicit_chunk_indices
            and not has_high_level_action
            and os.environ.get("SLURM_ARRAY_TASK_ID") is not None
        ):
            explicit_chunk_indices.append(int(os.environ["SLURM_ARRAY_TASK_ID"]))

        if explicit_chunk_indices:
            run_chunk_indices(cfg, explicit_chunk_indices, stage=stage)
            if not any([args.wait, args.reduce, args.score]):
                return 0

        if args.parallel is not None or args.local:
            workers = args.parallel if args.parallel is not None else cfg["num_workers"]
            run_chunks_local(cfg, num_workers=workers, stage=stage)
            if not any([args.wait, args.reduce, args.score]):
                return 0

        if args.wait:
            wait_for_completion(
                cfg,
                wait_timeout=args.wait_timeout,
                stall_timeout=args.stall_timeout,
                poll_interval=args.poll_interval,
                stage=stage,
            )
            if not (args.reduce or args.score):
                return 0

        if args.reduce or args.score:
            reduce_and_score(cfg, do_reduce=args.reduce, do_score=args.score)
            return 0

        if backend == "slurm":
            submit_sbatch(cfg, config_path=args.config, stage=stage)
        elif backend == "multiprocess":
            run_chunks_local(cfg, num_workers=cfg["num_workers"], stage=stage)
        else:
            raise ValueError(f"Unknown backend {backend!r}")
        return 0
    except WaitTimeoutError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
