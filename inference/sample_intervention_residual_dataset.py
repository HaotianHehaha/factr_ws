#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np


CONTROL_DATASETS = {
    "timestamp_us": "control/timestamp_us",
    "step_index": "control/step_index",
    "is_human_intervention": "control/is_human_intervention",
    "policy_chunk_index": "control/policy_chunk_index",
    "policy_action_index": "control/policy_action_index",
    "policy_force_pred": "control/policy_force_pred",
    "policy_q_target": "control/policy_q_target",
    "executed_q_cmd": "control/executed_q_cmd",
    "q_follower": "control/q_follower",
}

FORCE_DATASETS = {
    "timestamp_us": "force_sensor/timestamp_us",
    "wrench_filtered": "force_sensor/wrench_filtered",
}

HDF5_SUFFIXES = {".h5", ".hdf5"}


@dataclass(frozen=True)
class ResolvedInput:
    path: Path
    from_directory: bool


def now_us() -> int:
    return int(time.time() * 1e6)


def require_dataset(h5: h5py.File, path: str) -> h5py.Dataset:
    if path not in h5:
        raise KeyError(f"Missing required dataset: {path}")
    obj = h5[path]
    if not isinstance(obj, h5py.Dataset):
        raise TypeError(f"Expected dataset at {path}, got {type(obj).__name__}")
    return obj


def stack_or_empty(values: list[np.ndarray], shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    if not values:
        return np.zeros((0, *shape), dtype=dtype)
    return np.stack(values, axis=0).astype(dtype, copy=False)


def ema_filter(values: np.ndarray, alpha: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape[0] == 0 or alpha >= 1.0:
        return values.astype(np.float32, copy=True)
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"ema_alpha must be in (0, 1], got {alpha}")

    out = np.empty_like(values, dtype=np.float32)
    out[0] = values[0]
    for idx in range(1, values.shape[0]):
        out[idx] = alpha * values[idx] + (1.0 - alpha) * out[idx - 1]
    return out


def nearest_indices(sorted_timestamp_us: np.ndarray, query_timestamp_us: np.ndarray) -> np.ndarray:
    if sorted_timestamp_us.ndim != 1:
        raise ValueError("sorted_timestamp_us must be 1D")
    if sorted_timestamp_us.size == 0:
        raise ValueError("Cannot align against an empty timestamp array")

    query_timestamp_us = np.asarray(query_timestamp_us, dtype=np.int64)
    insert = np.searchsorted(sorted_timestamp_us, query_timestamp_us)
    prev_idx = np.clip(insert - 1, 0, sorted_timestamp_us.size - 1)
    next_idx = np.clip(insert, 0, sorted_timestamp_us.size - 1)
    prev_delta = np.abs(query_timestamp_us - sorted_timestamp_us[prev_idx])
    next_delta = np.abs(sorted_timestamp_us[next_idx] - query_timestamp_us)
    return np.where(next_delta < prev_delta, next_idx, prev_idx).astype(np.int64)


def history_indices_before_or_at(
    sorted_timestamp_us: np.ndarray,
    query_timestamp_us: int,
    length: int,
) -> tuple[np.ndarray, int]:
    if sorted_timestamp_us.size == 0:
        raise ValueError("Cannot sample force history from an empty timestamp array")
    if length <= 0:
        raise ValueError(f"history length must be positive, got {length}")

    end_idx = int(np.searchsorted(sorted_timestamp_us, int(query_timestamp_us), side="right") - 1)
    raw_indices = np.arange(end_idx - length + 1, end_idx + 1, dtype=np.int64)
    valid = (raw_indices >= 0) & (raw_indices < sorted_timestamp_us.size)
    padded = np.clip(raw_indices, 0, sorted_timestamp_us.size - 1)
    return padded.astype(np.int64), int(valid.sum())


def future_indices_same_chunk(
    chunk_to_indices: dict[int, np.ndarray],
    policy_chunk_index: np.ndarray,
    anchor_idx: int,
    horizon: int,
    start_offset: int,
) -> tuple[np.ndarray, int]:
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if start_offset < 0:
        raise ValueError(f"future_start_offset must be >= 0, got {start_offset}")

    chunk_id = int(policy_chunk_index[anchor_idx])
    indices = chunk_to_indices[chunk_id]
    start_pos = int(np.searchsorted(indices, anchor_idx + start_offset, side="left"))
    selected = indices[start_pos : start_pos + horizon]
    valid_count = int(selected.shape[0])

    if selected.shape[0] == 0:
        selected = np.full((horizon,), indices[-1], dtype=np.int64)
    elif selected.shape[0] < horizon:
        pad = np.full((horizon - selected.shape[0],), selected[-1], dtype=np.int64)
        selected = np.concatenate([selected, pad], axis=0)

    return selected.astype(np.int64, copy=False), valid_count


def read_source_file(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as h5:
        control = {name: np.asarray(require_dataset(h5, ds_path)) for name, ds_path in CONTROL_DATASETS.items()}
        force = {name: np.asarray(require_dataset(h5, ds_path)) for name, ds_path in FORCE_DATASETS.items()}
        source_attrs = {key: h5.attrs[key] for key in h5.attrs.keys()}

    control_len = control["timestamp_us"].shape[0]
    for name, value in control.items():
        if value.shape[0] != control_len:
            raise ValueError(
                f"{path}: control/{name} has length {value.shape[0]}, expected {control_len}"
            )
    if force["timestamp_us"].shape[0] != force["wrench_filtered"].shape[0]:
        raise ValueError(
            f"{path}: force timestamp length {force['timestamp_us'].shape[0]} does not match "
            f"wrench_filtered length {force['wrench_filtered'].shape[0]}"
        )
    if force["wrench_filtered"].ndim != 2 or force["wrench_filtered"].shape[1] != 6:
        raise ValueError(f"{path}: force_sensor/wrench_filtered must have shape [N, 6]")
    for name in ["policy_force_pred"]:
        if control[name].ndim != 2 or control[name].shape[1] != 6:
            raise ValueError(f"{path}: control/{name} must have shape [N, 6]")
    for name in ["policy_q_target", "executed_q_cmd", "q_follower"]:
        if control[name].ndim != 2 or control[name].shape[1] != 7:
            raise ValueError(f"{path}: control/{name} must have shape [N, 7]")

    force_order = np.argsort(force["timestamp_us"], kind="stable")
    force["timestamp_us"] = force["timestamp_us"][force_order].astype(np.int64, copy=False)
    force["wrench_filtered"] = force["wrench_filtered"][force_order].astype(np.float32, copy=False)

    return {
        "control": control,
        "force": force,
        "attrs": source_attrs,
    }


def build_chunk_index_map(policy_chunk_index: np.ndarray) -> dict[int, np.ndarray]:
    chunk_to_indices: dict[int, np.ndarray] = {}
    for chunk_id in np.unique(policy_chunk_index):
        indices = np.flatnonzero(policy_chunk_index == chunk_id).astype(np.int64)
        if indices.size > 0:
            chunk_to_indices[int(chunk_id)] = indices
    return chunk_to_indices


def has_nonfinite(*arrays: np.ndarray) -> bool:
    for array in arrays:
        if not np.isfinite(array).all():
            return True
    return False


def sample_one_file(
    path: Path,
    source_file_index: int,
    t0: int,
    force_history_len: int,
    ema_alpha: float,
    future_start_offset: int,
    allow_nan: bool,
    include_non_intervention: bool,
    non_intervention_stride: int,
    max_non_intervention_ratio: float,
    rng_seed: int,
) -> tuple[dict[str, list[np.ndarray]], dict[str, int]]:
    source = read_source_file(path)
    control = source["control"]
    force = source["force"]

    horizon = 2 * t0
    past_force_error_len = 3 * t0
    control_len = control["timestamp_us"].shape[0]

    chunk_to_indices = build_chunk_index_map(control["policy_chunk_index"])
    aligned_force_idx = nearest_indices(force["timestamp_us"], control["timestamp_us"])
    aligned_force = force["wrench_filtered"][aligned_force_idx]

    is_human_intervention = control["is_human_intervention"].astype(bool)
    human_indices = np.flatnonzero(is_human_intervention).astype(np.int64)
    non_human_indices = np.flatnonzero(~is_human_intervention).astype(np.int64)
    if include_non_intervention:
        non_human_candidates = non_human_indices[::non_intervention_stride]
        if max_non_intervention_ratio > 0.0 and human_indices.size > 0:
            max_non_human = int(np.ceil(max_non_intervention_ratio * human_indices.size))
            if non_human_candidates.size > max_non_human:
                rng = np.random.default_rng(int(rng_seed) + int(source_file_index))
                selected = rng.choice(non_human_candidates, size=max_non_human, replace=False)
                non_human_candidates = np.sort(selected.astype(np.int64))
        anchor_indices = np.sort(np.concatenate([human_indices, non_human_candidates], axis=0)).astype(np.int64)
    else:
        non_human_candidates = np.zeros((0,), dtype=np.int64)
        anchor_indices = human_indices

    out: dict[str, list[np.ndarray]] = {
        "source_file_index": [],
        "anchor_control_index": [],
        "anchor_step_index": [],
        "anchor_timestamp_us": [],
        "anchor_policy_chunk_index": [],
        "anchor_policy_action_index": [],
        "future_control_index": [],
        "future_policy_action_index": [],
        "future_valid_count": [],
        "past_control_index": [],
        "past_valid_count": [],
        "force_history_index": [],
        "force_history_valid_count": [],
        "force_history_timestamp_us": [],
        "force_history_wrench_filtered": [],
        "future_ref_force": [],
        "future_base_action": [],
        "past_force_error": [],
        "past_force_error_raw": [],
        "past_force_error_timestamp_us": [],
        "state": [],
        "delta_action_label": [],
        "is_human_intervention": [],
        "intervention_label": [],
    }

    skipped_nan = 0
    skipped_missing_chunk = 0

    for anchor_idx in anchor_indices:
        anchor_idx_int = int(anchor_idx)
        is_human = bool(is_human_intervention[anchor_idx_int])
        chunk_id = int(control["policy_chunk_index"][anchor_idx_int])
        if chunk_id not in chunk_to_indices:
            skipped_missing_chunk += 1
            continue

        future_idx, future_valid_count = future_indices_same_chunk(
            chunk_to_indices=chunk_to_indices,
            policy_chunk_index=control["policy_chunk_index"],
            anchor_idx=anchor_idx_int,
            horizon=horizon,
            start_offset=future_start_offset,
        )

        past_raw_idx = np.arange(anchor_idx_int - past_force_error_len + 1, anchor_idx_int + 1, dtype=np.int64)
        past_valid = (past_raw_idx >= 0) & (past_raw_idx < control_len)
        past_idx = np.clip(past_raw_idx, 0, control_len - 1).astype(np.int64)
        past_real_force = aligned_force[past_idx]
        past_ref_force = control["policy_force_pred"][past_idx].astype(np.float32, copy=False)
        past_force_error_raw = (past_real_force - past_ref_force).astype(np.float32, copy=False)
        past_force_error = ema_filter(past_force_error_raw, ema_alpha)

        force_history_idx, force_history_valid_count = history_indices_before_or_at(
            sorted_timestamp_us=force["timestamp_us"],
            query_timestamp_us=int(control["timestamp_us"][anchor_idx_int]),
            length=force_history_len,
        )
        force_history = force["wrench_filtered"][force_history_idx].astype(np.float32, copy=False)
        force_history_ts = force["timestamp_us"][force_history_idx].astype(np.int64, copy=False)

        future_ref_force = control["policy_force_pred"][future_idx].astype(np.float32, copy=False)
        future_base_action = control["policy_q_target"][future_idx].astype(np.float32, copy=False)
        if is_human:
            delta_action_label = (
                control["executed_q_cmd"][future_idx].astype(np.float32, copy=False)
                - control["policy_q_target"][future_idx].astype(np.float32, copy=False)
            )
            intervention_label = np.asarray(1.0, dtype=np.float32)
        else:
            delta_action_label = np.zeros((horizon, 7), dtype=np.float32)
            intervention_label = np.asarray(0.0, dtype=np.float32)
        state = control["q_follower"][anchor_idx_int].astype(np.float32, copy=False)

        if not allow_nan and has_nonfinite(
            force_history,
            future_ref_force,
            future_base_action,
            past_force_error,
            state,
            delta_action_label,
        ):
            skipped_nan += 1
            continue

        out["source_file_index"].append(np.asarray(source_file_index, dtype=np.int64))
        out["anchor_control_index"].append(np.asarray(anchor_idx_int, dtype=np.int64))
        out["anchor_step_index"].append(np.asarray(control["step_index"][anchor_idx_int], dtype=np.int64))
        out["anchor_timestamp_us"].append(np.asarray(control["timestamp_us"][anchor_idx_int], dtype=np.int64))
        out["anchor_policy_chunk_index"].append(np.asarray(chunk_id, dtype=np.int64))
        out["anchor_policy_action_index"].append(
            np.asarray(control["policy_action_index"][anchor_idx_int], dtype=np.int64)
        )
        out["future_control_index"].append(future_idx)
        out["future_policy_action_index"].append(control["policy_action_index"][future_idx].astype(np.int64))
        out["future_valid_count"].append(np.asarray(future_valid_count, dtype=np.int64))
        out["past_control_index"].append(past_idx)
        out["past_valid_count"].append(np.asarray(int(past_valid.sum()), dtype=np.int64))
        out["force_history_index"].append(force_history_idx)
        out["force_history_valid_count"].append(np.asarray(force_history_valid_count, dtype=np.int64))
        out["force_history_timestamp_us"].append(force_history_ts)
        out["force_history_wrench_filtered"].append(force_history)
        out["future_ref_force"].append(future_ref_force)
        out["future_base_action"].append(future_base_action)
        out["past_force_error"].append(past_force_error)
        out["past_force_error_raw"].append(past_force_error_raw)
        out["past_force_error_timestamp_us"].append(control["timestamp_us"][past_idx].astype(np.int64))
        out["state"].append(state)
        out["delta_action_label"].append(delta_action_label)
        out["is_human_intervention"].append(np.asarray(is_human, dtype=np.bool_))
        out["intervention_label"].append(intervention_label)

    sampled_labels = out["intervention_label"]
    positive_count = int(sum(int(np.asarray(label).item() > 0.5) for label in sampled_labels))
    negative_count = int(len(sampled_labels) - positive_count)
    stats = {
        "human_candidate_count": int(human_indices.shape[0]),
        "non_human_candidate_count": int(non_human_indices.shape[0]),
        "non_human_selected_count": int(non_human_candidates.shape[0]),
        "anchor_candidate_count": int(anchor_indices.shape[0]),
        "sample_count": int(len(out["state"])),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "skipped_nan": int(skipped_nan),
        "skipped_missing_chunk": int(skipped_missing_chunk),
    }
    return out, stats


def merge_sample_lists(sample_lists: list[dict[str, list[np.ndarray]]]) -> dict[str, list[np.ndarray]]:
    merged: dict[str, list[np.ndarray]] = {}
    for samples in sample_lists:
        for key, values in samples.items():
            merged.setdefault(key, []).extend(values)
    return merged


def finalize_samples(samples: dict[str, list[np.ndarray]], t0: int, force_history_len: int) -> dict[str, np.ndarray]:
    horizon = 2 * t0
    past_force_error_len = 3 * t0
    return {
        "source_file_index": stack_or_empty(samples.get("source_file_index", []), (), np.int64),
        "anchor_control_index": stack_or_empty(samples.get("anchor_control_index", []), (), np.int64),
        "anchor_step_index": stack_or_empty(samples.get("anchor_step_index", []), (), np.int64),
        "anchor_timestamp_us": stack_or_empty(samples.get("anchor_timestamp_us", []), (), np.int64),
        "anchor_policy_chunk_index": stack_or_empty(samples.get("anchor_policy_chunk_index", []), (), np.int64),
        "anchor_policy_action_index": stack_or_empty(samples.get("anchor_policy_action_index", []), (), np.int64),
        "future_control_index": stack_or_empty(samples.get("future_control_index", []), (horizon,), np.int64),
        "future_policy_action_index": stack_or_empty(
            samples.get("future_policy_action_index", []), (horizon,), np.int64
        ),
        "future_valid_count": stack_or_empty(samples.get("future_valid_count", []), (), np.int64),
        "past_control_index": stack_or_empty(samples.get("past_control_index", []), (past_force_error_len,), np.int64),
        "past_valid_count": stack_or_empty(samples.get("past_valid_count", []), (), np.int64),
        "force_history_index": stack_or_empty(samples.get("force_history_index", []), (force_history_len,), np.int64),
        "force_history_valid_count": stack_or_empty(samples.get("force_history_valid_count", []), (), np.int64),
        "force_history_timestamp_us": stack_or_empty(
            samples.get("force_history_timestamp_us", []), (force_history_len,), np.int64
        ),
        "force_history_wrench_filtered": stack_or_empty(
            samples.get("force_history_wrench_filtered", []), (force_history_len, 6), np.float32
        ),
        "future_ref_force": stack_or_empty(samples.get("future_ref_force", []), (horizon, 6), np.float32),
        "future_base_action": stack_or_empty(samples.get("future_base_action", []), (horizon, 7), np.float32),
        "past_force_error": stack_or_empty(
            samples.get("past_force_error", []), (past_force_error_len, 6), np.float32
        ),
        "past_force_error_raw": stack_or_empty(
            samples.get("past_force_error_raw", []), (past_force_error_len, 6), np.float32
        ),
        "past_force_error_timestamp_us": stack_or_empty(
            samples.get("past_force_error_timestamp_us", []), (past_force_error_len,), np.int64
        ),
        "state": stack_or_empty(samples.get("state", []), (7,), np.float32),
        "delta_action_label": stack_or_empty(samples.get("delta_action_label", []), (horizon, 7), np.float32),
        "is_human_intervention": stack_or_empty(samples.get("is_human_intervention", []), (), np.bool_),
        "intervention_label": stack_or_empty(samples.get("intervention_label", []), (), np.float32),
    }


def create_dataset(group: h5py.Group, name: str, data: np.ndarray, compression: str | None) -> h5py.Dataset:
    use_compression = compression if data.size > 0 and data.ndim > 0 else None
    return group.create_dataset(name, data=data, compression=use_compression)


def is_hdf5_path(path: Path) -> bool:
    return path.suffix.lower() in HDF5_SUFFIXES


def find_hdf5_files(directory: Path, recursive: bool) -> list[Path]:
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(
        path.resolve()
        for path in iterator
        if path.is_file() and is_hdf5_path(path)
    )


def resolve_input_paths(raw_paths: list[Path], recursive: bool) -> list[ResolvedInput]:
    resolved: list[ResolvedInput] = []
    seen: set[Path] = set()

    for raw_path in raw_paths:
        path = raw_path.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)

        if path.is_dir():
            hdf5_files = find_hdf5_files(path, recursive=recursive)
            if not hdf5_files:
                raise FileNotFoundError(f"No HDF5 files found in directory: {path}")
            for hdf5_path in hdf5_files:
                if hdf5_path not in seen:
                    resolved.append(ResolvedInput(path=hdf5_path, from_directory=True))
                    seen.add(hdf5_path)
        elif path.is_file():
            if not is_hdf5_path(path):
                raise ValueError(f"Input file does not look like HDF5 by suffix: {path}")
            if path not in seen:
                resolved.append(ResolvedInput(path=path, from_directory=False))
                seen.add(path)
        else:
            raise ValueError(f"Input path is neither a file nor a directory: {path}")

    return resolved


def write_output(
    output_path: Path,
    source_files: list[Path],
    arrays: dict[str, np.ndarray],
    stats: list[dict[str, int]],
    skipped_files: list[dict[str, str]],
    args: argparse.Namespace,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    compression = None if args.compression == "none" else args.compression
    horizon = 2 * args.t0
    past_force_error_len = 3 * args.t0

    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(output_path, "w") as h5:
        h5.attrs["format"] = "factr_intervention_residual_samples/v2"
        h5.attrs["created_at_us"] = now_us()
        h5.attrs["num_source_files"] = len(source_files)
        h5.attrs["num_skipped_files"] = len(skipped_files)
        h5.attrs["num_samples"] = int(arrays["state"].shape[0])
        h5.attrs["t0"] = int(args.t0)
        h5.attrs["horizon"] = int(horizon)
        h5.attrs["past_force_error_len"] = int(past_force_error_len)
        h5.attrs["force_history_len"] = int(args.force_history_len)
        h5.attrs["force_history_seconds"] = float(args.force_history_seconds)
        h5.attrs["ema_alpha"] = float(args.ema_alpha)
        h5.attrs["future_start_offset"] = int(args.future_start_offset)
        h5.attrs["include_non_intervention"] = bool(not args.intervention_only)
        h5.attrs["non_intervention_stride"] = int(args.non_intervention_stride)
        h5.attrs["max_non_intervention_ratio"] = float(args.max_non_intervention_ratio)
        h5.attrs["force_error_definition"] = (
            "nearest(force_sensor/wrench_filtered, control/timestamp_us) - control/policy_force_pred"
        )
        h5.attrs["future_window_definition"] = (
            "control rows from the anchor policy_chunk_index only; tail is repeated when fewer than horizon rows remain"
        )
        h5.attrs["delta_action_label_definition"] = "control/executed_q_cmd - control/policy_q_target"
        h5.attrs["intervention_label_definition"] = (
            "1.0 when control/is_human_intervention is true at the anchor; 0.0 otherwise"
        )
        h5.attrs["non_intervention_delta_action_label_definition"] = (
            "zeros with shape [horizon, 7] for anchors where control/is_human_intervention is false"
        )

        source_group = h5.create_group("source")
        source_group.create_dataset("files", data=[str(path) for path in source_files], dtype=string_dtype)
        source_group.create_dataset("stats_json", data=json.dumps(stats, indent=2), dtype=string_dtype)
        source_group.create_dataset(
            "skipped_files_json",
            data=json.dumps(skipped_files, indent=2),
            dtype=string_dtype,
        )

        anchor_group = h5.create_group("anchor")
        for key in [
            "source_file_index",
            "anchor_control_index",
            "anchor_step_index",
            "anchor_timestamp_us",
            "anchor_policy_chunk_index",
            "anchor_policy_action_index",
            "future_control_index",
            "future_policy_action_index",
            "future_valid_count",
            "past_control_index",
            "past_valid_count",
            "force_history_index",
            "force_history_valid_count",
        ]:
            create_dataset(anchor_group, key.replace("anchor_", ""), arrays[key], compression)

        samples_group = h5.create_group("samples")
        for key in [
            "force_history_timestamp_us",
            "force_history_wrench_filtered",
            "future_ref_force",
            "future_base_action",
            "past_force_error",
            "past_force_error_raw",
            "past_force_error_timestamp_us",
            "state",
            "delta_action_label",
            "is_human_intervention",
            "intervention_label",
        ]:
            create_dataset(samples_group, key, arrays[key], compression)


def default_output_path(raw_input_paths: list[Path], resolved_inputs: list[ResolvedInput], t0: int) -> Path:
    if len(raw_input_paths) == 1 and raw_input_paths[0].expanduser().resolve().is_dir():
        return raw_input_paths[0].expanduser().resolve() / f"residual_samples_t0{t0}.h5"

    if len(resolved_inputs) != 1:
        raise ValueError("--output is required when sampling more than one input file")
    input_path = resolved_inputs[0].path
    return input_path.with_name(f"{input_path.stem}_residual_samples_t0{t0}.h5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample residual MLP training data from factr_inference_intervention_episode HDF5 files. "
            "By default, both human-intervention and non-intervention anchors are sampled. "
            "Non-intervention anchors receive zero delta_action_label and intervention_label=0."
        )
    )
    parser.add_argument(
        "input_path",
        nargs="+",
        type=Path,
        help=(
            "Input intervention episode HDF5 file(s), or directory/directories containing .h5/.hdf5 files. "
            "Directories are scanned recursively by default."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output residual sample HDF5. Defaults to <input>_residual_samples_t0<T0>.h5 for one file, "
            "or <input_dir>/residual_samples_t0<T0>.h5 for one directory."
        ),
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="When an input path is a directory, only scan files directly inside that directory.",
    )
    parser.add_argument(
        "--strict-input",
        action="store_true",
        help="Fail on incompatible HDF5 files found in directories instead of skipping them.",
    )
    parser.add_argument("--t0", type=int, default=3, help="Base step count T0. Horizon is 2*T0.")
    parser.add_argument(
        "--force-history-len",
        type=int,
        default=60,
        help="Number of force_sensor/wrench_filtered frames to keep before each anchor.",
    )
    parser.add_argument(
        "--force-history-seconds",
        type=float,
        default=0.5,
        help="Metadata only: intended force history duration in seconds.",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.2,
        help="Causal EMA alpha for past force error. Use 1.0 to disable smoothing.",
    )
    parser.add_argument(
        "--future-start-offset",
        type=int,
        default=0,
        help="0 starts future windows at the anchor control row; 1 starts at the next row in the same chunk.",
    )
    parser.add_argument(
        "--allow-nan",
        action="store_true",
        help="Keep samples containing NaN/Inf values. By default they are skipped.",
    )
    parser.add_argument(
        "--intervention-only",
        action="store_true",
        help="Only sample anchors where control/is_human_intervention is true. This restores the old behavior.",
    )
    parser.add_argument(
        "--non-intervention-stride",
        type=int,
        default=1,
        help=(
            "Keep every Nth non-intervention anchor before optional ratio capping. "
            "Default 1 keeps all non-intervention anchors."
        ),
    )
    parser.add_argument(
        "--max-non-intervention-ratio",
        type=float,
        default=0.0,
        help=(
            "Optional cap for non-intervention anchors per file, relative to human anchors. "
            "0 disables the cap, so all stride-filtered non-intervention anchors are saved."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used only when --max-non-intervention-ratio subsamples non-intervention anchors.",
    )
    parser.add_argument(
        "--compression",
        choices=["gzip", "lzf", "none"],
        default="gzip",
        help="HDF5 compression for array datasets.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.t0 <= 0:
        raise ValueError(f"--t0 must be positive, got {args.t0}")
    if args.force_history_len <= 0:
        raise ValueError(f"--force-history-len must be positive, got {args.force_history_len}")
    if not 0.0 < args.ema_alpha <= 1.0:
        raise ValueError(f"--ema-alpha must be in (0, 1], got {args.ema_alpha}")
    if args.future_start_offset < 0:
        raise ValueError(f"--future-start-offset must be >= 0, got {args.future_start_offset}")
    if args.non_intervention_stride <= 0:
        raise ValueError(f"--non-intervention-stride must be positive, got {args.non_intervention_stride}")
    if args.max_non_intervention_ratio < 0.0:
        raise ValueError(f"--max-non-intervention-ratio must be >= 0, got {args.max_non_intervention_ratio}")

    resolved_inputs = resolve_input_paths(args.input_path, recursive=not args.no_recursive)
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else default_output_path(args.input_path, resolved_inputs, args.t0)
    )

    filtered_inputs: list[ResolvedInput] = []
    for resolved_input in resolved_inputs:
        if resolved_input.path == output_path:
            if resolved_input.from_directory:
                print(f"Skipping output path found during directory scan: {resolved_input.path}")
                continue
            raise ValueError(f"Output path matches explicit input file: {output_path}")
        filtered_inputs.append(resolved_input)

    if not filtered_inputs:
        raise ValueError("No input HDF5 files remain after filtering the output path")

    print(f"Resolved {len(filtered_inputs)} input HDF5 file(s)")
    if output_path.exists():
        print(f"Output will overwrite existing file: {output_path}")

    sample_lists: list[dict[str, list[np.ndarray]]] = []
    stats: list[dict[str, int]] = []
    sampled_source_files: list[Path] = []
    skipped_files: list[dict[str, str]] = []
    for resolved_input in filtered_inputs:
        input_path = resolved_input.path
        source_file_index = len(sampled_source_files)
        try:
            samples, file_stats = sample_one_file(
                path=input_path,
                source_file_index=source_file_index,
                t0=args.t0,
                force_history_len=args.force_history_len,
                ema_alpha=args.ema_alpha,
                future_start_offset=args.future_start_offset,
                allow_nan=args.allow_nan,
                include_non_intervention=not args.intervention_only,
                non_intervention_stride=args.non_intervention_stride,
                max_non_intervention_ratio=args.max_non_intervention_ratio,
                rng_seed=args.seed,
            )
        except (KeyError, TypeError, ValueError, OSError) as exc:
            if resolved_input.from_directory and not args.strict_input:
                skipped_files.append({"file": str(input_path), "reason": str(exc)})
                print(f"Skipping incompatible HDF5: {input_path} ({exc})")
                continue
            raise

        file_stats["source_file_index"] = source_file_index
        file_stats["source_file"] = str(input_path)
        sampled_source_files.append(input_path)
        sample_lists.append(samples)
        stats.append(file_stats)
        print(
            f"{input_path}: human_candidates={file_stats['human_candidate_count']} "
            f"non_human_selected={file_stats['non_human_selected_count']} "
            f"samples={file_stats['sample_count']} positives={file_stats['positive_count']} "
            f"negatives={file_stats['negative_count']} skipped_nan={file_stats['skipped_nan']}"
        )

    if not sampled_source_files:
        raise ValueError("No compatible intervention HDF5 files were sampled")

    merged = merge_sample_lists(sample_lists)
    arrays = finalize_samples(merged, t0=args.t0, force_history_len=args.force_history_len)
    write_output(output_path, sampled_source_files, arrays, stats, skipped_files, args)

    print(f"Wrote {output_path}")
    print(f"num_source_files={len(sampled_source_files)} skipped_files={len(skipped_files)}")
    print(f"num_samples={arrays['state'].shape[0]}")
    for key in [
        "force_history_wrench_filtered",
        "future_ref_force",
        "future_base_action",
        "past_force_error",
        "state",
        "delta_action_label",
        "intervention_label",
    ]:
        print(f"samples/{key} shape={arrays[key].shape}")


if __name__ == "__main__":
    main()
