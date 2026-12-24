from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack, nullcontext
from multiprocessing import shared_memory

import numpy as np

from .ids import isin_ids
from .io import read_vol


_PARALLEL_VOLUME_SUFFIXES = (".h5", ".hdf5", ".zip", ".zarr")


def _resolve_dataset_name_h5(fid, dataset):
    if dataset is not None:
        return dataset
    keys = list(fid.keys())
    if not keys:
        raise ValueError("HDF5 file has no datasets")
    return keys[0]


def _resolve_dataset_name_zarr(group, dataset):
    if dataset is not None:
        return dataset
    keys = list(group.keys())
    if not keys:
        raise ValueError("Zarr group has no arrays")
    return keys[0]


class VolumeSource:
    """Random-access 3D volume interface in zyx order."""

    shape: tuple[int, ...]
    dtype: np.dtype

    def read_slab(self, z0: int, z1: int) -> np.ndarray:
        raise NotImplementedError

    def read_block(self, lo, hi) -> np.ndarray:
        """Voxels ``[lo, hi)`` (zyx corners inside the volume)."""
        return self.read_slab(int(lo[0]), int(hi[0]))[
            :, int(lo[1]) : int(hi[1]), int(lo[2]) : int(hi[2])
        ]

    def sample_points(self, points_zyx: np.ndarray) -> np.ndarray:
        if points_zyx.size == 0:
            return np.zeros(0, dtype=self.dtype)
        points_zyx = np.asarray(points_zyx)
        z0 = int(points_zyx[:, 0].min())
        z1 = int(points_zyx[:, 0].max()) + 1
        slab = self.read_slab(z0, z1)
        return slab[
            points_zyx[:, 0] - z0,
            points_zyx[:, 1],
            points_zyx[:, 2],
        ]

    def read_full(self) -> np.ndarray:
        return self.read_slab(0, int(self.shape[0]))

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class ArrayVolumeSource(VolumeSource):
    def __init__(self, array):
        self._array = np.asarray(array)
        if self._array.ndim != 3:
            raise ValueError(f"Expected 3D volume, got shape {self._array.shape}")
        self.shape = self._array.shape
        self.dtype = self._array.dtype

    def read_slab(self, z0, z1):
        return self._array[z0:z1]


class SharedMemoryVolumeSource(VolumeSource):
    def __init__(self, name, shape, dtype):
        self._shm = shared_memory.SharedMemory(name=name)
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self._array = np.ndarray(self.shape, dtype=self.dtype, buffer=self._shm.buf)

    def read_slab(self, z0, z1):
        return self._array[z0:z1]

    def close(self):
        self._shm.close()


class _SharedMemoryVolume:
    def __init__(self, volume):
        array = np.ascontiguousarray(volume)
        if array.ndim != 3:
            raise ValueError(f"Expected 3D volume, got shape {array.shape}")

        self.shape = array.shape
        self.dtype = array.dtype
        self._shm = shared_memory.SharedMemory(create=True, size=array.nbytes)
        self._closed = False
        shm_array = np.ndarray(self.shape, dtype=self.dtype, buffer=self._shm.buf)
        shm_array[...] = array

    @property
    def spec(self):
        return {
            "kind": "shared_memory",
            "name": self._shm.name,
            "shape": self.shape,
            "dtype": self.dtype.str,
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._shm.close()
        self._shm.unlink()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class H5VolumeSource(VolumeSource):
    def __init__(self, path, dataset=None):
        import h5py

        self._h5py = h5py
        # locking=False so reads work on network filesystems where POSIX
        # advisory locking fails with ENOSPC (common on clustered $HOME / $TMPDIR).
        try:
            self._fid = h5py.File(path, "r", locking=False)
        except TypeError:
            self._fid = h5py.File(path, "r")
        self._dataset_name = _resolve_dataset_name_h5(self._fid, dataset)
        self._ds = self._fid[self._dataset_name]
        if self._ds.ndim != 3:
            self._fid.close()
            raise ValueError(f"Expected 3D HDF5 dataset, got shape {self._ds.shape}")
        self.shape = tuple(self._ds.shape)
        self.dtype = self._ds.dtype

    def read_slab(self, z0, z1):
        return np.asarray(self._ds[z0:z1])

    def read_block(self, lo, hi):
        return np.asarray(self._ds[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))])

    def close(self):
        self._fid.close()


class ZarrVolumeSource(VolumeSource):
    def __init__(self, path, dataset=None):
        import zarr

        node = zarr.open(path, mode="r")
        if not hasattr(node, "shape"):  # a group; zarr 2 and 3 name its class differently
            self._group = node
            self._dataset_name = _resolve_dataset_name_zarr(node, dataset)
            self._ds = node[self._dataset_name]
        else:
            self._group = None
            self._dataset_name = None
            self._ds = node
        if self._ds.ndim != 3:
            raise ValueError(f"Expected 3D Zarr array, got shape {self._ds.shape}")
        self.shape = tuple(self._ds.shape)
        self.dtype = self._ds.dtype

    def read_slab(self, z0, z1):
        return np.asarray(self._ds[z0:z1])

    def read_block(self, lo, hi):
        return np.asarray(self._ds[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))])


def open_volume_source(volume, dataset=None) -> VolumeSource:
    if isinstance(volume, VolumeSource):
        return volume
    if isinstance(volume, dict) and volume.get("kind") == "shared_memory":
        return SharedMemoryVolumeSource(
            name=volume["name"],
            shape=volume["shape"],
            dtype=np.dtype(volume["dtype"]),
        )
    if not isinstance(volume, str):
        return ArrayVolumeSource(volume)

    volume_lower = volume.lower()
    if volume_lower.endswith((".h5", ".hdf5")):
        return H5VolumeSource(volume, dataset=dataset)
    if volume_lower.endswith((".zip", ".zarr")):
        return ZarrVolumeSource(volume, dataset=dataset)

    # Fallback for formats that are only supported via read_vol (npy, tif, cloudvolume, etc.).
    return ArrayVolumeSource(read_vol(volume, dataset))


def _is_parallel_volume_path(volume) -> bool:
    return isinstance(volume, str) and volume.lower().endswith(_PARALLEL_VOLUME_SUFFIXES)


def _parallel_volume_context(volume, dataset=None):
    if _is_parallel_volume_path(volume):
        return nullcontext(volume)
    return _SharedMemoryVolume(read_vol(volume, dataset) if isinstance(volume, str) else volume)


def iter_z_chunks(total_z: int, chunk_num: int):
    if chunk_num <= 1:
        yield 0, total_z
        return
    for chunk_id in range(chunk_num):
        z0 = (chunk_id * total_z) // chunk_num
        z1 = ((chunk_id + 1) * total_z) // chunk_num
        if z1 > z0:
            yield z0, z1


def _z_ordered_inside(node_position, shape):
    """Indices of the nodes inside the volume, sorted by z; the others stay segment 0."""
    inside = np.flatnonzero(np.all((node_position >= 0) & (node_position < shape), axis=1))
    if len(inside) < len(node_position):
        print(
            f"{len(node_position) - len(inside)}/{len(node_position)} nodes are outside "
            "the volume and left as segment 0"
        )
    return inside[np.argsort(node_position[inside, 0], kind="mergesort")]


def _mask_z_intersection(z0: int, z1: int, mask_zrange):
    if mask_zrange is None:
        return z0, z1
    if len(mask_zrange) != 2:
        raise ValueError("mask_zrange must be a (z_start, z_end) pair")
    return max(z0, int(mask_zrange[0])), min(z1, int(mask_zrange[1]))


def _filter_mask_segment_ids(mask_segment_chunks, node_lut, dtype):
    if mask_segment_chunks:
        mask_segment_id = np.concatenate(mask_segment_chunks)
        used_segment_ids = np.unique(node_lut)
        return mask_segment_id[isin_ids(mask_segment_id, used_segment_ids)]
    return np.zeros(0, dtype=dtype)


def sample_segment_lut_from_sources(
    segment_source: VolumeSource,
    node_position_zyx,
    mask_source: VolumeSource | None = None,
    chunk_num: int = 1,
    data_type=None,
    mask_zrange: tuple[int, int] | None = None,
):
    node_position = np.asarray(node_position_zyx, dtype=np.int64)
    if node_position.ndim != 2 or node_position.shape[1] != 3:
        raise ValueError("node_position must have shape [N, 3]")
    if data_type is None:
        data_type = segment_source.dtype
    if len(node_position) == 0:
        empty_mask = None if mask_source is None else np.zeros(0, dtype=segment_source.dtype)
        return np.zeros(0, dtype=data_type), empty_mask

    node_lut = np.zeros(len(node_position), dtype=data_type)
    order = _z_ordered_inside(node_position, segment_source.shape)
    z_sorted = node_position[order, 0]
    mask_segment_chunks = [] if mask_source is not None else None

    total_z = int(segment_source.shape[0])
    for z0, z1 in iter_z_chunks(total_z, chunk_num):
        seg_slab = segment_source.read_slab(z0, z1)

        lo = int(np.searchsorted(z_sorted, z0, side="left"))
        hi = int(np.searchsorted(z_sorted, z1, side="left"))
        if hi > lo:
            idx = order[lo:hi]
            pts = node_position[idx]
            node_lut[idx] = seg_slab[
                pts[:, 0] - z0,
                pts[:, 1],
                pts[:, 2],
            ]

        if mask_source is not None:
            mz0, mz1 = _mask_z_intersection(z0, z1, mask_zrange)
            if mz1 > mz0:
                mask_slab = mask_source.read_slab(mz0, mz1)
                seg_sub = seg_slab[mz0 - z0 : mz1 - z0]
                if mask_slab.shape != seg_sub.shape:
                    raise ValueError(
                        f"Mask slab shape {mask_slab.shape} does not match segmentation slab shape {seg_sub.shape}"
                    )
                if np.any(mask_slab):
                    vals = seg_sub[mask_slab > 0]
                    if vals.size > 0:
                        mask_segment_chunks.append(vals)

    if mask_source is None:
        return node_lut, None

    return node_lut, _filter_mask_segment_ids(
        mask_segment_chunks,
        node_lut,
        dtype=segment_source.dtype,
    )


def _sample_segment_lut_chunk(spec):
    seg_volume = spec["seg_volume"]
    seg_dataset = spec.get("seg_dataset")
    mask_volume = spec.get("mask_volume")
    mask_dataset = spec.get("mask_dataset")
    z0, z1 = spec["z0"], spec["z1"]
    node_idx = spec["node_idx"]
    node_pts = spec["node_pts"]
    data_type = spec["data_type"]
    mz0 = spec.get("mz0")
    mz1 = spec.get("mz1")

    with open_volume_source(seg_volume, dataset=seg_dataset) as seg_src:
        seg_slab = seg_src.read_slab(z0, z1)
        if node_pts.size > 0:
            seg_vals = seg_slab[
                node_pts[:, 0] - z0,
                node_pts[:, 1],
                node_pts[:, 2],
            ].astype(data_type, copy=False)
        else:
            seg_vals = np.zeros(0, dtype=data_type)

        mask_vals = None
        if mask_volume is not None and mz0 is not None and mz1 is not None and mz1 > mz0:
            with open_volume_source(mask_volume, dataset=mask_dataset) as mask_src:
                mask_slab = mask_src.read_slab(mz0, mz1)
                seg_sub = seg_slab[mz0 - z0 : mz1 - z0]
                if mask_slab.shape != seg_sub.shape:
                    raise ValueError(
                        f"Mask slab shape {mask_slab.shape} does not match segmentation slab shape {seg_sub.shape}"
                    )
                if np.any(mask_slab):
                    vals = seg_sub[mask_slab > 0]
                    if vals.size > 0:
                        mask_vals = vals

    return node_idx, seg_vals, mask_vals


def _sample_segment_lut_serial(
    segment,
    node_position_zyx,
    mask=None,
    chunk_num: int = 1,
    data_type=None,
    segment_dataset=None,
    mask_dataset=None,
    mask_zrange: tuple[int, int] | None = None,
):
    seg_ctx = open_volume_source(segment, dataset=segment_dataset)
    mask_ctx = nullcontext(None) if mask is None else open_volume_source(mask, dataset=mask_dataset)
    with seg_ctx as seg_source, mask_ctx as mask_source:
        return sample_segment_lut_from_sources(
            seg_source,
            node_position_zyx=node_position_zyx,
            mask_source=mask_source,
            chunk_num=chunk_num,
            data_type=data_type,
            mask_zrange=mask_zrange,
        )


def sample_segment_lut(
    segment,
    node_position_zyx,
    mask=None,
    chunk_num: int = 1,
    data_type=None,
    segment_dataset=None,
    mask_dataset=None,
    num_workers: int = 1,
    mask_zrange: tuple[int, int] | None = None,
):
    if num_workers <= 1:
        return _sample_segment_lut_serial(
            segment,
            node_position_zyx=node_position_zyx,
            mask=mask,
            chunk_num=chunk_num,
            data_type=data_type,
            segment_dataset=segment_dataset,
            mask_dataset=mask_dataset,
            mask_zrange=mask_zrange,
        )

    node_position = np.asarray(node_position_zyx, dtype=np.int64)
    if node_position.ndim != 2 or node_position.shape[1] != 3:
        raise ValueError("node_position must have shape [N, 3]")

    with ExitStack() as stack:
        segment_parallel = stack.enter_context(
            _parallel_volume_context(segment, dataset=segment_dataset)
        )
        mask_parallel = None
        if mask is not None:
            mask_parallel = stack.enter_context(
                _parallel_volume_context(mask, dataset=mask_dataset)
            )

        segment_spec = (
            segment_parallel.spec
            if isinstance(segment_parallel, _SharedMemoryVolume)
            else segment_parallel
        )
        mask_spec = (
            mask_parallel.spec
            if isinstance(mask_parallel, _SharedMemoryVolume)
            else mask_parallel
        )

        with open_volume_source(segment_spec, dataset=segment_dataset) as seg_source:
            volume_shape = tuple(seg_source.shape)
            total_z = int(volume_shape[0])
            segment_dtype = np.dtype(seg_source.dtype)
        data_dtype = segment_dtype if data_type is None else np.dtype(data_type)

        if len(node_position) == 0:
            empty_mask = None if mask is None else np.zeros(0, dtype=segment_dtype)
            return np.zeros(0, dtype=data_dtype), empty_mask

        effective_chunk_num = num_workers if chunk_num <= 1 else chunk_num
        node_lut = np.zeros(len(node_position), dtype=data_dtype)
        order = _z_ordered_inside(node_position, volume_shape)
        z_sorted = node_position[order, 0]
        specs = []

        for z0, z1 in iter_z_chunks(total_z, effective_chunk_num):
            lo = int(np.searchsorted(z_sorted, z0, side="left"))
            hi = int(np.searchsorted(z_sorted, z1, side="left"))
            node_idx = order[lo:hi]
            node_pts = node_position[node_idx]

            mz0 = mz1 = None
            if mask is not None:
                mask_z0, mask_z1 = _mask_z_intersection(z0, z1, mask_zrange)
                if mask_z1 > mask_z0:
                    mz0, mz1 = mask_z0, mask_z1

            specs.append(
                {
                    "seg_volume": segment_spec,
                    "seg_dataset": segment_dataset,
                    "mask_volume": mask_spec,
                    "mask_dataset": mask_dataset,
                    "z0": z0,
                    "z1": z1,
                    "node_idx": node_idx,
                    "node_pts": node_pts,
                    "data_type": data_dtype,
                    "mz0": mz0,
                    "mz1": mz1,
                }
            )

        mask_segment_chunks = [] if mask is not None else None
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            for node_idx, seg_vals, mask_vals in executor.map(_sample_segment_lut_chunk, specs):
                if len(node_idx) > 0:
                    node_lut[node_idx] = seg_vals
                if mask_segment_chunks is not None and mask_vals is not None:
                    mask_segment_chunks.append(mask_vals)

        if mask is None:
            return node_lut, None

        return node_lut, _filter_mask_segment_ids(
            mask_segment_chunks,
            node_lut,
            dtype=segment_dtype,
        )


def _xyz_array(value, name):
    arr = np.asarray(value, dtype=np.int64).reshape(-1)
    if arr.size != 3:
        raise ValueError(f"{name} must have exactly 3 xyz entries, got {value}")
    return arr


def _squeeze_cloudvolume_block(block):
    block = np.asarray(block)
    if block.ndim == 4:
        if block.shape[-1] != 1:
            raise ValueError(
                f"expected a single-channel CloudVolume block, got shape {block.shape}"
            )
        block = block[..., 0]
    if block.ndim != 3:
        raise ValueError(f"expected an xyz block, got shape {block.shape}")
    return block


def sample_cloudvolume_lut(cv, node_zyx, num_workers=16):
    node_zyx = np.asarray(node_zyx)
    if node_zyx.ndim != 2 or node_zyx.shape[1] != 3:
        raise ValueError(f"node_zyx must have shape [N, 3], got {node_zyx.shape}")

    lut = np.zeros(len(node_zyx), dtype=np.uint64)
    if len(node_zyx) == 0:
        return lut

    volume_size = _xyz_array(cv.volume_size, "volume_size")
    chunk_size = _xyz_array(cv.chunk_size, "chunk_size")
    if np.any(volume_size <= 0):
        raise ValueError(f"volume_size entries must be positive, got {volume_size}")
    if np.any(chunk_size <= 0):
        raise ValueError(f"chunk_size entries must be positive, got {chunk_size}")

    xyz = node_zyx[:, ::-1].astype(np.int64, copy=False)
    in_bounds = np.all((xyz >= 0) & (xyz < volume_size), axis=1)
    point_indices = np.flatnonzero(in_bounds)
    out_of_bounds = int(len(node_zyx) - len(point_indices))

    if len(point_indices) == 0:
        print(
            "Sampling 0 in-bounds skeleton nodes; "
            f"{out_of_bounds} out-of-bounds nodes left as segment 0"
        )
        return lut

    chunk_ids = xyz[point_indices] // chunk_size
    unique_chunks, inverse = np.unique(chunk_ids, axis=0, return_inverse=True)

    order = np.argsort(inverse, kind="stable")
    sorted_inverse = inverse[order]
    sorted_point_indices = point_indices[order]
    group_starts = np.r_[0, np.flatnonzero(np.diff(sorted_inverse)) + 1]
    group_ends = np.r_[group_starts[1:], len(sorted_point_indices)]
    groups = [
        sorted_point_indices[start:end] for start, end in zip(group_starts, group_ends)
    ]

    total_chunks = len(unique_chunks)
    print(
        f"Sampling {len(point_indices)}/{len(node_zyx)} in-bounds skeleton nodes "
        f"from {total_chunks} occupied chunks; "
        f"{out_of_bounds} out-of-bounds nodes left as segment 0"
    )

    def fetch_chunk(chunk_index):
        chunk_xyz = unique_chunks[chunk_index]
        indices = groups[chunk_index]
        start_xyz = chunk_xyz * chunk_size
        end_xyz = np.minimum(start_xyz + chunk_size, volume_size)
        block = _squeeze_cloudvolume_block(
            cv[
                int(start_xyz[0]) : int(end_xyz[0]),
                int(start_xyz[1]) : int(end_xyz[1]),
                int(start_xyz[2]) : int(end_xyz[2]),
            ]
        )
        local_xyz = xyz[indices] - start_xyz
        values = block[
            local_xyz[:, 0],
            local_xyz[:, 1],
            local_xyz[:, 2],
        ]
        return indices, np.asarray(values, dtype=np.uint64)

    max_workers = max(1, int(num_workers))
    progress_every = max(1, min(1000, total_chunks // 10 or 1))
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(fetch_chunk, chunk_index)
            for chunk_index in range(total_chunks)
        ]
        for future in as_completed(futures):
            indices, values = future.result()
            lut[indices] = values
            completed += 1
            if completed == total_chunks or completed % progress_every == 0:
                print(f"Fetched {completed}/{total_chunks} occupied chunks")

    return lut
