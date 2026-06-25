#!/usr/bin/env python3
"""Compute offline force-correction RMSE for recorded comparison HDF5 files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
FT_CORRECTION_DIR = ROOT / "data_collection_final" / "ft_correction"
if str(FT_CORRECTION_DIR) not in sys.path:
    sys.path.insert(0, str(FT_CORRECTION_DIR))

from ft_correction.data import NormalizationStats  # noqa: E402
from ft_correction.models import build_model  # noqa: E402


DEFAULT_H5_PATH = Path(
    "/home/hanyu/Code/factr_ws/data_collection_final/runs/force_prediction_comparison/"
    "force_prediction_comparison_20260624_223322.h5"
)
AXES = ("Fx", "Fy", "Fz")
SUPPORTED_INPUT_KEYS = {
    "follower/q",
    "follower/dq",
    "command/q_cmd",
    "command/q_error",
}


def _read_wrench(h5: h5py.File, dataset: str) -> np.ndarray:
    if dataset not in h5:
        raise KeyError(f"Missing HDF5 dataset /{dataset}")
    values = np.asarray(h5[dataset], dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError(f"Expected /{dataset} shape [N, 6], got {values.shape}")
    return values


def _read_2d(h5: h5py.File, dataset: str) -> np.ndarray:
    if dataset not in h5:
        raise KeyError(f"Missing HDF5 dataset /{dataset}")
    values = np.asarray(h5[dataset], dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"Expected /{dataset} to be 2D, got {values.shape}")
    return values


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, but CUDA is unavailable")
    return device


def _output_json_path(h5_path: Path) -> Path:
    return h5_path.with_name(f"{h5_path.stem}_rmse.json")


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_to_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    return value


def _axis_rmse(
    prediction_or_reading: np.ndarray,
    ground_truth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if prediction_or_reading.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: {prediction_or_reading.shape} vs {ground_truth.shape}"
        )

    rmse = np.empty(3, dtype=np.float64)
    valid_counts = np.empty(3, dtype=np.int64)
    for axis in range(3):
        valid = (
            np.isfinite(prediction_or_reading[:, axis])
            & np.isfinite(ground_truth[:, axis])
        )
        valid_counts[axis] = int(np.count_nonzero(valid))
        if valid_counts[axis] == 0:
            raise ValueError(f"No finite samples available for {AXES[axis]}")
        error = prediction_or_reading[valid, axis] - ground_truth[valid, axis]
        rmse[axis] = np.sqrt(np.mean(np.square(error)))
    return rmse, valid_counts


def _reduction_percent(original_rmse: np.ndarray, corrected_rmse: np.ndarray) -> np.ndarray:
    return np.where(
        original_rmse > 0.0,
        (1.0 - corrected_rmse / original_rmse) * 100.0,
        np.nan,
    )


def _rmse_result(
    *,
    name: str,
    original: np.ndarray,
    corrected: np.ndarray,
    ground_truth: np.ndarray,
    sample_offset: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    original_rmse, original_counts = _axis_rmse(original[:, :3], ground_truth[:, :3])
    corrected_rmse, corrected_counts = _axis_rmse(corrected[:, :3], ground_truth[:, :3])
    result = {
        "name": name,
        "sample_count": int(original.shape[0]),
        "sample_offset": int(sample_offset),
        "axes": list(AXES),
        "original_rmse_n": original_rmse,
        "corrected_rmse_n": corrected_rmse,
        "reduction_percent": _reduction_percent(original_rmse, corrected_rmse),
        "mean_original_rmse_n": float(np.mean(original_rmse)),
        "mean_corrected_rmse_n": float(np.mean(corrected_rmse)),
        "mean_reduction_percent": float(
            np.mean(_reduction_percent(original_rmse, corrected_rmse))
        ),
        "valid_counts": {
            "original": original_counts,
            "corrected": corrected_counts,
        },
    }
    if extra:
        result.update(extra)
    return result


def _load_recording(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as h5:
        schema = str(h5.attrs.get("schema", ""))
        original = _read_wrench(h5, "wrench/original_wrist_filtered")
        ground_truth = _read_wrench(h5, "wrench/external_ground_truth_filtered")
        corrected = (
            _read_wrench(h5, "wrench/corrected_wrist")
            if "wrench/corrected_wrist" in h5
            else None
        )
        timestamp_us = np.asarray(h5["time/timestamp_us"], dtype=np.int64)
        attrs = dict(h5.attrs.items())

        features: dict[str, np.ndarray] = {}
        for key in SUPPORTED_INPUT_KEYS:
            if key in h5:
                features[key] = _read_2d(h5, key)

    n = original.shape[0]
    if ground_truth.shape[0] != n:
        raise ValueError("Original and ground-truth wrench lengths do not match")
    if corrected is not None and corrected.shape[0] != n:
        raise ValueError("Corrected wrench length does not match original")
    if timestamp_us.shape[0] != n:
        raise ValueError("time/timestamp_us length does not match wrench length")
    for key, values in features.items():
        if values.shape[0] != n:
            raise ValueError(f"/{key} length {values.shape[0]} does not match {n}")

    return {
        "schema": schema,
        "attrs": attrs,
        "timestamp_us": timestamp_us,
        "original": original,
        "corrected": corrected,
        "ground_truth": ground_truth,
        "features": features,
    }


def _features_from_recording(recording: dict[str, Any], input_keys: list[str]) -> np.ndarray:
    features = recording["features"]
    missing = [key for key in input_keys if key not in features]
    if missing:
        raise KeyError(
            "Recording does not contain required model inputs "
            f"{missing}. New v2 recordings should include q/dq/q_cmd/q_error."
        )
    return np.concatenate(
        [np.asarray(features[key], dtype=np.float32) for key in input_keys],
        axis=1,
    )


def _load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[
    torch.nn.Module,
    int,
    list[str],
    NormalizationStats,
    dict[str, Any],
    dict[str, Any],
]:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    for key in ("model_state_dict", "model_cfg", "data_cfg", "stats"):
        if key not in checkpoint:
            raise KeyError(f"Checkpoint {checkpoint_path} is missing {key!r}")

    model_cfg = dict(checkpoint["model_cfg"])
    data_cfg = dict(checkpoint["data_cfg"])
    history = int(data_cfg["history"])
    input_keys = [str(key) for key in data_cfg["input_keys"]]
    stats = NormalizationStats.from_dict(checkpoint["stats"])
    model = build_model(model_cfg, history=history).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, history, input_keys, stats, model_cfg, data_cfg


def _predict_checkpoint(
    *,
    checkpoint_path: Path,
    recording: dict[str, Any],
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    model, history, input_keys, stats, model_cfg, data_cfg = _load_checkpoint(
        checkpoint_path,
        device,
    )
    if history <= 0:
        raise ValueError(f"Invalid checkpoint history {history} in {checkpoint_path}")

    original = recording["original"]
    ground_truth = recording["ground_truth"]
    n = original.shape[0]
    if n < history:
        raise ValueError(
            f"Recording has only {n} samples, but {checkpoint_path} requires H={history}"
        )

    features = _features_from_recording(recording, input_keys)
    if features.shape[1] != stats.input_mean.size:
        raise ValueError(
            f"Feature dimension {features.shape[1]} does not match checkpoint "
            f"normalization dimension {stats.input_mean.size}: {checkpoint_path}"
        )

    output_dim = int(model_cfg.get("output_dim", stats.target_mean.size))
    if output_dim != 6 or stats.target_mean.size != 6 or stats.target_std.size != 6:
        raise ValueError(f"Checkpoint must predict a six-axis wrench: {checkpoint_path}")

    eval_indices = np.arange(history - 1, n, dtype=np.int64)
    predictions = np.empty((eval_indices.shape[0], 6), dtype=np.float64)
    batch_size = max(1, int(batch_size))

    for start in range(0, eval_indices.shape[0], batch_size):
        batch_indices = eval_indices[start : start + batch_size]
        windows = np.stack(
            [features[idx - history + 1 : idx + 1] for idx in batch_indices],
            axis=0,
        ).astype(np.float32, copy=False)
        input_mean = stats.input_mean[None, None, :]
        input_std = stats.input_std[None, None, :]
        windows = (windows - input_mean) / input_std
        model_input = torch.from_numpy(windows).to(device)
        with torch.inference_mode():
            prediction_norm = model(model_input)
        prediction_norm_np = prediction_norm.detach().cpu().numpy()
        target_mean = stats.target_mean[None, :]
        target_std = stats.target_std[None, :]
        prediction = prediction_norm_np * target_std + target_mean
        predictions[start : start + batch_indices.shape[0]] = prediction

    original_eval = original[eval_indices]
    ground_truth_eval = ground_truth[eval_indices]
    corrected_eval = original_eval - predictions
    return _rmse_result(
        name=checkpoint_path.parent.name,
        original=original_eval,
        corrected=corrected_eval,
        ground_truth=ground_truth_eval,
        sample_offset=history - 1,
        extra={
            "checkpoint": str(checkpoint_path),
            "model_type": str(model_cfg.get("type", "unknown")),
            "history": int(history),
            "input_keys": input_keys,
            "target_key": str(data_cfg.get("target_key", "")),
            "skipped_initial_samples": int(history - 1),
        },
    )


def _print_result(title: str, result: dict[str, Any]) -> None:
    print(title)
    print(
        f"{'Axis':<6}{'Original RMSE (N)':>20}"
        f"{'Corrected RMSE (N)':>22}{'Reduction':>14}"
    )
    print("-" * 62)
    for axis, original, corrected, reduction in zip(
        AXES,
        result["original_rmse_n"],
        result["corrected_rmse_n"],
        result["reduction_percent"],
        strict=True,
    ):
        print(f"{axis:<6}{original:>20.6f}{corrected:>22.6f}{reduction:>13.2f}%")
    print(
        f"{'mean':<6}{result['mean_original_rmse_n']:>20.6f}"
        f"{result['mean_corrected_rmse_n']:>22.6f}"
        f"{result['mean_reduction_percent']:>13.2f}%"
    )
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute XYZ RMSE for recorded wrist readings and optionally evaluate "
            "one or more force-prediction checkpoints offline."
        )
    )
    parser.add_argument("h5_path", nargs="?", type=Path, default=DEFAULT_H5_PATH)
    parser.add_argument(
        "--model",
        action="append",
        type=Path,
        default=[],
        help="Path to a model checkpoint. Can be repeated.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=Path,
        default=[],
        help="One or more model checkpoint paths.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON output path. Default: <h5_stem>_rmse.json next to the HDF5.",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    h5_path = args.h5_path.expanduser().resolve()
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)

    model_paths = [*args.model, *args.models]
    model_paths = [path.expanduser().resolve() for path in model_paths]
    for model_path in model_paths:
        if not model_path.exists():
            raise FileNotFoundError(model_path)

    recording = _load_recording(h5_path)
    original = recording["original"]
    ground_truth = recording["ground_truth"]
    corrected = recording["corrected"]

    results: dict[str, Any] = {
        "h5_path": str(h5_path),
        "schema": recording["schema"],
        "sample_count": int(original.shape[0]),
        "axes": list(AXES),
        "baseline": {},
        "models": [],
    }

    if corrected is not None:
        recorded_result = _rmse_result(
            name="recorded_corrected_wrist",
            original=original,
            corrected=corrected,
            ground_truth=ground_truth,
        )
        results["baseline"]["recorded_corrected_wrist"] = recorded_result
        _print_result("Recorded corrected_wrist", recorded_result)
    else:
        original_rmse, original_counts = _axis_rmse(original[:, :3], ground_truth[:, :3])
        results["baseline"]["original_wrist_reading"] = {
            "sample_count": int(original.shape[0]),
            "axes": list(AXES),
            "original_rmse_n": original_rmse,
            "valid_counts": original_counts,
            "mean_original_rmse_n": float(np.mean(original_rmse)),
        }

    if model_paths:
        device = _resolve_device(str(args.device))
        for model_path in model_paths:
            model_result = _predict_checkpoint(
                checkpoint_path=model_path,
                recording=recording,
                device=device,
                batch_size=int(args.batch_size),
            )
            results["models"].append(model_result)
            _print_result(f"Offline model: {model_path}", model_result)

    output_path = (args.output or _output_json_path(h5_path)).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(_to_jsonable(results), file, indent=2)
        file.write("\n")
    print(f"Wrote JSON: {output_path}")


if __name__ == "__main__":
    main()
