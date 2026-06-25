#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


SAMPLE_FIELDS = [
    "force_history_wrench_filtered",
    "future_ref_force",
    "future_base_action",
    "past_force_error",
    "state",
    "delta_action_label",
]

LABEL_FIELDS = [
    "intervention_label",
]


def require_dataset(h5: h5py.File, path: str) -> h5py.Dataset:
    if path not in h5:
        raise KeyError(f"Missing required dataset: {path}")
    obj = h5[path]
    if not isinstance(obj, h5py.Dataset):
        raise TypeError(f"Expected dataset at {path}, got {type(obj).__name__}")
    return obj


def to_list(array: np.ndarray) -> list[Any]:
    return np.asarray(array).tolist()


def safe_std(var: np.ndarray, eps: float) -> np.ndarray:
    return np.sqrt(np.maximum(var, eps * eps))


def load_ee_ft_stats(stats_json_path: Path, ee_ft_key: str | None) -> tuple[str, np.ndarray, np.ndarray]:
    with stats_json_path.open("r", encoding="utf-8") as f:
        stats = json.load(f)

    if ee_ft_key is None:
        keys = [key for key in stats.keys() if key.endswith("_ee_ft")]
        if len(keys) != 1:
            raise ValueError(
                f"Could not auto-select ee_ft stats key from {stats_json_path}. "
                f"Found keys ending with '_ee_ft': {keys}. Pass --ee-ft-key explicitly."
            )
        ee_ft_key = keys[0]

    if ee_ft_key not in stats:
        raise KeyError(f"{ee_ft_key!r} not found in {stats_json_path}")

    entry = stats[ee_ft_key]
    for name in ["mean", "std"]:
        if name not in entry:
            raise KeyError(f"{ee_ft_key!r} in {stats_json_path} is missing {name!r}")

    mean = np.asarray(entry["mean"], dtype=np.float64)
    std = np.asarray(entry["std"], dtype=np.float64)
    if mean.shape != (6,) or std.shape != (6,):
        raise ValueError(f"{ee_ft_key!r} mean/std must have shape [6], got {mean.shape} and {std.shape}")
    return ee_ft_key, mean, std


def stats_over_all_but_last_dim(array: np.ndarray, eps: float) -> dict[str, Any]:
    array = np.asarray(array, dtype=np.float64)
    if array.ndim < 2:
        raise ValueError(f"Expected at least [N, D] array, got shape {array.shape}")
    reduce_axes = tuple(range(array.ndim - 1))
    mean = np.mean(array, axis=reduce_axes)
    var = np.var(array, axis=reduce_axes)
    std = safe_std(var, eps)
    return {
        "mean": to_list(mean),
        "std": to_list(std),
        "var": to_list(var),
        "count": int(np.prod(array.shape[:-1])),
        "shape": [int(array.shape[-1])],
        "reduction_axes": list(range(array.ndim - 1)),
    }


def external_force_history_stats(
    shape: tuple[int, ...],
    ee_ft_key: str,
    ee_ft_mean: np.ndarray,
    ee_ft_std: np.ndarray,
    eps: float,
) -> dict[str, Any]:
    if len(shape) != 2 or shape[-1] != 6:
        raise ValueError(f"force_history_wrench_filtered must have sample tail shape [T, 6], got {shape}")
    history_len = int(shape[0])
    std = np.maximum(ee_ft_std, eps)
    return {
        "normalizer_source": "external_ee_ft_stats",
        "external_key": ee_ft_key,
        "stats": {
            "mean": to_list(ee_ft_mean),
            "std": to_list(std),
            "var": to_list(std ** 2),
            "count": None,
            "shape": [6],
            "reduction_axes": [],
        },
        "broadcast_shape": [history_len, 6],
    }


def field_stats(
    field_name: str,
    array: np.ndarray,
    ee_ft_key: str,
    ee_ft_mean: np.ndarray,
    ee_ft_std: np.ndarray,
    eps: float,
) -> dict[str, Any]:
    if field_name == "force_history_wrench_filtered":
        return external_force_history_stats(
            shape=tuple(array.shape[1:]),
            ee_ft_key=ee_ft_key,
            ee_ft_mean=ee_ft_mean,
            ee_ft_std=ee_ft_std,
            eps=eps,
        )

    return {
        "normalizer_source": "sample_dataset",
        "stats": stats_over_all_but_last_dim(array, eps),
    }


def binary_label_stats(array: np.ndarray) -> dict[str, Any]:
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return {
            "type": "binary_label",
            "count": 0,
            "positive_count": 0,
            "negative_count": 0,
            "positive_fraction": None,
            "mean": None,
        }
    positive = array >= 0.5
    positive_count = int(np.count_nonzero(positive))
    negative_count = int(array.size - positive_count)
    return {
        "type": "binary_label",
        "count": int(array.size),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_fraction": float(positive_count / array.size),
        "mean": float(np.mean(array)),
    }


def compute_stats(
    sample_h5_path: Path,
    ee_ft_stats_json: Path,
    ee_ft_key: str | None,
    eps: float,
) -> dict[str, Any]:
    resolved_ee_ft_key, ee_ft_mean, ee_ft_std = load_ee_ft_stats(ee_ft_stats_json, ee_ft_key)

    with h5py.File(sample_h5_path, "r") as h5:
        sample_format = h5.attrs.get("format", "")
        num_samples = int(h5.attrs.get("num_samples", require_dataset(h5, "samples/state").shape[0]))
        t0 = int(h5.attrs.get("t0", -1))
        horizon = int(h5.attrs.get("horizon", -1))
        arrays = {
            field: np.asarray(require_dataset(h5, f"samples/{field}"), dtype=np.float64)
            for field in SAMPLE_FIELDS
        }
        label_arrays = {
            field: np.asarray(h5[f"samples/{field}"], dtype=np.float64)
            for field in LABEL_FIELDS
            if f"samples/{field}" in h5
        }

    sample_stats: dict[str, Any] = {}
    for field in SAMPLE_FIELDS:
        sample_stats[field] = field_stats(
            field_name=field,
            array=arrays[field],
            ee_ft_key=resolved_ee_ft_key,
            ee_ft_mean=ee_ft_mean,
            ee_ft_std=ee_ft_std,
            eps=eps,
        )
    for field, array in label_arrays.items():
        sample_stats[field] = binary_label_stats(array)

    return {
        "format": "factr_intervention_residual_sample_stats/v1",
        "sample_h5": str(sample_h5_path),
        "sample_format": str(sample_format),
        "num_samples": num_samples,
        "t0": t0,
        "horizon": horizon,
        "eps": eps,
        "external_stats": {
            "ee_ft_stats_json": str(ee_ft_stats_json),
            "ee_ft_key": resolved_ee_ft_key,
        },
        "sample_fields": SAMPLE_FIELDS,
        "label_fields": list(label_arrays.keys()),
        "samples": sample_stats,
    }


def default_output_path(sample_h5_path: Path) -> Path:
    return sample_h5_path.with_name(f"{sample_h5_path.stem}_stats.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute normalization stats for residual sample HDF5. "
            "force_history_wrench_filtered uses external *_ee_ft mean/std; other sample fields are estimated over "
            "all axes except the last feature dimension."
        )
    )
    parser.add_argument("sample_h5", type=Path, help="Residual sample HDF5 from sample_intervention_residual_dataset.py.")
    parser.add_argument(
        "--ee-ft-stats-json",
        type=Path,
        required=True,
        help="LeRobot stats JSON containing an *_ee_ft entry with mean/std.",
    )
    parser.add_argument(
        "--ee-ft-key",
        type=str,
        default=None,
        help="Stats key to use, e.g. peel_cucumber_mix_ee_ft. Auto-selected if exactly one *_ee_ft key exists.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output stats JSON. Defaults to <sample_h5_stem>_stats.json in the sample HDF5 directory.",
    )
    parser.add_argument("--eps", type=float, default=1e-6, help="Minimum std value used in normalization stats.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_h5 = args.sample_h5.expanduser().resolve()
    ee_ft_stats_json = args.ee_ft_stats_json.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else default_output_path(sample_h5)

    if args.eps <= 0.0:
        raise ValueError(f"--eps must be positive, got {args.eps}")
    if not sample_h5.exists():
        raise FileNotFoundError(sample_h5)
    if not ee_ft_stats_json.exists():
        raise FileNotFoundError(ee_ft_stats_json)

    stats = compute_stats(
        sample_h5_path=sample_h5,
        ee_ft_stats_json=ee_ft_stats_json,
        ee_ft_key=args.ee_ft_key,
        eps=float(args.eps),
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")

    print(f"Wrote {output}")
    print(
        f"num_samples={stats['num_samples']} sample_fields={len(stats['sample_fields'])} "
        f"label_fields={len(stats['label_fields'])}"
    )
    print(f"ee_ft_stats={stats['external_stats']['ee_ft_key']}")


if __name__ == "__main__":
    main()
