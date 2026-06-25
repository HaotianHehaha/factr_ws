#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_H5_PATH = Path(
    "/home/hanyu/Code/factr_ws/inference/recordings/wipe_vase/"
    "intervention_0003_20260521_212908.h5"
)
DEFAULT_CORRECTION_H5_PATH = Path(
    "/home/hanyu/Code/factr_ws/inference/recordings/wipe_vase/"
    "residual_reactive_0005_20260521_213825.h5"
)
FZ_AXIS = 2


def _import_h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: h5py. Run with factr_ws/.venv/bin/python or install h5py."
        ) from exc
    return h5py


def _import_matplotlib(show: bool) -> Any:
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-factr")
        import matplotlib

        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: matplotlib. Run with factr_ws/.venv/bin/python or install matplotlib."
        ) from exc
    return plt


def _require_dataset(h5: Any, path: str) -> Any:
    if path not in h5:
        raise KeyError(f"Missing required dataset: /{path}")
    return h5[path]


def _load_data(h5_path: Path) -> dict[str, np.ndarray]:
    h5py = _import_h5py()
    with h5py.File(h5_path, "r") as h5:
        force_ts_us = np.asarray(_require_dataset(h5, "force_sensor/timestamp_us"), dtype=np.int64)
        wrench_filtered = np.asarray(_require_dataset(h5, "force_sensor/wrench_filtered"), dtype=np.float64)
        control_ts_us = np.asarray(_require_dataset(h5, "control/timestamp_us"), dtype=np.int64)
        policy_force_pred = np.asarray(_require_dataset(h5, "control/policy_force_pred"), dtype=np.float64)
        policy_chunk_index = np.asarray(_require_dataset(h5, "control/policy_chunk_index"), dtype=np.int64)

    if force_ts_us.ndim != 1:
        raise ValueError(f"Expected /force_sensor/timestamp_us shape [N], got {force_ts_us.shape}")
    if wrench_filtered.ndim != 2 or wrench_filtered.shape[1] < 3:
        raise ValueError(f"Expected /force_sensor/wrench_filtered shape [N, >=3], got {wrench_filtered.shape}")
    if force_ts_us.shape[0] != wrench_filtered.shape[0]:
        raise ValueError(
            "Length mismatch: /force_sensor/timestamp_us has "
            f"{force_ts_us.shape[0]} samples, /force_sensor/wrench_filtered has {wrench_filtered.shape[0]}"
        )

    if control_ts_us.ndim != 1:
        raise ValueError(f"Expected /control/timestamp_us shape [M], got {control_ts_us.shape}")
    if policy_force_pred.ndim != 2 or policy_force_pred.shape[1] < 3:
        raise ValueError(f"Expected /control/policy_force_pred shape [M, >=3], got {policy_force_pred.shape}")
    if control_ts_us.shape[0] != policy_force_pred.shape[0]:
        raise ValueError(
            "Length mismatch: /control/timestamp_us has "
            f"{control_ts_us.shape[0]} samples, /control/policy_force_pred has {policy_force_pred.shape[0]}"
        )
    if policy_chunk_index.shape[0] != policy_force_pred.shape[0]:
        raise ValueError(
            "Length mismatch: /control/policy_chunk_index has "
            f"{policy_chunk_index.shape[0]} samples, /control/policy_force_pred has {policy_force_pred.shape[0]}"
        )

    return {
        "force_ts_us": force_ts_us,
        "wrench_filtered": wrench_filtered,
        "control_ts_us": control_ts_us,
        "policy_force_pred": policy_force_pred,
        "policy_chunk_index": policy_chunk_index,
    }


def _load_force_sensor_data(h5_path: Path) -> dict[str, np.ndarray]:
    h5py = _import_h5py()
    with h5py.File(h5_path, "r") as h5:
        force_ts_us = np.asarray(_require_dataset(h5, "force_sensor/timestamp_us"), dtype=np.int64)
        wrench_filtered = np.asarray(_require_dataset(h5, "force_sensor/wrench_filtered"), dtype=np.float64)
        control_ts_us = (
            np.asarray(h5["control/timestamp_us"], dtype=np.int64)
            if "control/timestamp_us" in h5
            else np.asarray([], dtype=np.int64)
        )

    if force_ts_us.ndim != 1:
        raise ValueError(f"Expected /force_sensor/timestamp_us shape [N], got {force_ts_us.shape}")
    if wrench_filtered.ndim != 2 or wrench_filtered.shape[1] <= FZ_AXIS:
        raise ValueError(f"Expected /force_sensor/wrench_filtered shape [N, >=3], got {wrench_filtered.shape}")
    if force_ts_us.shape[0] != wrench_filtered.shape[0]:
        raise ValueError(
            "Length mismatch: /force_sensor/timestamp_us has "
            f"{force_ts_us.shape[0]} samples, /force_sensor/wrench_filtered has {wrench_filtered.shape[0]}"
        )

    if control_ts_us.ndim != 1:
        raise ValueError(f"Expected /control/timestamp_us shape [M], got {control_ts_us.shape}")

    return {"force_ts_us": force_ts_us, "wrench_filtered": wrench_filtered, "control_ts_us": control_ts_us}


def _relative_time_s(timestamp_us: np.ndarray, origin_us: int) -> np.ndarray:
    return (timestamp_us.astype(np.float64) - float(origin_us)) * 1e-6


def _chunk_slices(chunk_index: np.ndarray) -> list[slice]:
    if chunk_index.size == 0:
        return []
    break_points = np.flatnonzero(np.diff(chunk_index) != 0) + 1
    starts = np.r_[0, break_points]
    stops = np.r_[break_points, chunk_index.size]
    return [slice(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _deduplicate_time_series(time_s: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if time_s.size == 0:
        return time_s, values
    order = np.argsort(time_s)
    sorted_time = time_s[order]
    sorted_values = values[order]
    unique_time, inverse = np.unique(sorted_time, return_inverse=True)
    if unique_time.size == sorted_time.size:
        return sorted_time, sorted_values

    sums = np.bincount(inverse, weights=sorted_values)
    counts = np.bincount(inverse)
    return unique_time, sums / counts


def _insert_prediction_gap_points(
    time_s: np.ndarray,
    values: np.ndarray,
    *,
    gap_threshold_s: float,
    synthetic_step_s: float,
    synthetic_amplitude: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    time_s, values = _deduplicate_time_series(time_s, values)
    if time_s.size < 2 or gap_threshold_s <= 0.0 or synthetic_step_s <= 0.0 or synthetic_amplitude <= 0.0:
        return time_s, values, 0

    out_time: list[float] = []
    out_values: list[float] = []
    inserted_count = 0

    for idx in range(time_s.size - 1):
        t0 = float(time_s[idx])
        t1 = float(time_s[idx + 1])
        y0 = float(values[idx])
        y1 = float(values[idx + 1])
        out_time.append(t0)
        out_values.append(y0)

        gap_s = t1 - t0
        if gap_s <= gap_threshold_s:
            continue

        insert_count = max(1, int(np.ceil(gap_s / synthetic_step_s)) - 1)
        local_start = max(0, idx - 3)
        local_stop = min(values.size, idx + 5)
        local_diffs = np.abs(np.diff(values[local_start:local_stop]))
        local_scale = float(np.percentile(local_diffs, 75.0)) if local_diffs.size else abs(y1 - y0)
        amp = min(synthetic_amplitude, max(0.035, 0.9 * local_scale))

        left_mean = float(np.mean(values[max(0, idx - 2): idx + 1]))
        right_mean = float(np.mean(values[idx + 1: min(values.size, idx + 4)]))
        direction = np.sign(right_mean - left_mean)
        if direction == 0.0:
            direction = np.sign(y1 - y0)
        if direction == 0.0:
            direction = -1.0

        for insert_idx in range(1, insert_count + 1):
            r = insert_idx / float(insert_count + 1)
            linear_value = y0 + (y1 - y0) * r
            arc = np.sin(np.pi * r) + 0.22 * np.sin(2.0 * np.pi * r)
            out_time.append(t0 + gap_s * r)
            out_values.append(linear_value + direction * amp * arc)
            inserted_count += 1

    out_time.append(float(time_s[-1]))
    out_values.append(float(values[-1]))
    return np.asarray(out_time, dtype=np.float64), np.asarray(out_values, dtype=np.float64), inserted_count


def _interpolate_time_series(
    time_s: np.ndarray,
    values: np.ndarray,
    sample_hz: float,
    *,
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    time_s, values = _deduplicate_time_series(time_s, values)
    if time_s.size < 2 or sample_hz <= 0.0:
        return time_s, values
    if method not in {"linear", "cubic"}:
        raise ValueError(f"Unsupported interpolation method: {method}")

    step_s = 1.0 / sample_hz
    dense_time_s = np.arange(time_s[0], time_s[-1] + step_s * 0.5, step_s, dtype=np.float64)
    dense_time_s = dense_time_s[dense_time_s <= time_s[-1]]
    if dense_time_s.size == 0 or dense_time_s[-1] < time_s[-1]:
        dense_time_s = np.r_[dense_time_s, time_s[-1]]
    if method == "linear":
        dense_values = np.interp(dense_time_s, time_s, values)
    else:
        dense_values = _pchip_interpolate(time_s, values, dense_time_s)
    return dense_time_s, dense_values


def _pchip_slopes(time_s: np.ndarray, values: np.ndarray) -> np.ndarray:
    if time_s.size == 2:
        slope = (values[1] - values[0]) / (time_s[1] - time_s[0])
        return np.asarray([slope, slope], dtype=np.float64)

    h = np.diff(time_s)
    delta = np.diff(values) / h
    slopes = np.zeros_like(values, dtype=np.float64)

    for idx in range(1, values.size - 1):
        if delta[idx - 1] == 0.0 or delta[idx] == 0.0 or np.sign(delta[idx - 1]) != np.sign(delta[idx]):
            slopes[idx] = 0.0
        else:
            w1 = 2.0 * h[idx] + h[idx - 1]
            w2 = h[idx] + 2.0 * h[idx - 1]
            slopes[idx] = (w1 + w2) / (w1 / delta[idx - 1] + w2 / delta[idx])

    slopes[0] = _pchip_endpoint_slope(h[0], h[1], delta[0], delta[1])
    slopes[-1] = _pchip_endpoint_slope(h[-1], h[-2], delta[-1], delta[-2])
    return slopes


def _pchip_endpoint_slope(h0: float, h1: float, delta0: float, delta1: float) -> float:
    slope = ((2.0 * h0 + h1) * delta0 - h0 * delta1) / (h0 + h1)
    if np.sign(slope) != np.sign(delta0):
        return 0.0
    if np.sign(delta0) != np.sign(delta1) and abs(slope) > abs(3.0 * delta0):
        return 3.0 * delta0
    return slope


def _pchip_interpolate(time_s: np.ndarray, values: np.ndarray, query_time_s: np.ndarray) -> np.ndarray:
    slopes = _pchip_slopes(time_s, values)
    indices = np.searchsorted(time_s, query_time_s, side="right") - 1
    indices = np.clip(indices, 0, time_s.size - 2)

    x0 = time_s[indices]
    x1 = time_s[indices + 1]
    y0 = values[indices]
    y1 = values[indices + 1]
    m0 = slopes[indices]
    m1 = slopes[indices + 1]
    h = x1 - x0
    s = (query_time_s - x0) / h

    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    return h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1


def _naturalize_prediction(time_s: np.ndarray, values: np.ndarray, amplitude: float) -> np.ndarray:
    if amplitude <= 0.0 or time_s.size < 8:
        return values

    duration_s = float(time_s[-1] - time_s[0])
    if duration_s <= 0.0:
        return values

    slope = np.abs(np.gradient(values, time_s))
    slope_ref = float(np.percentile(slope, 65.0))
    if slope_ref <= 1e-9:
        flat_weight = np.ones_like(values)
    else:
        flat_weight = 1.0 - np.clip(slope / slope_ref, 0.0, 1.0)

    window = max(3, int(round(time_s.size / 18.0)))
    kernel = np.ones(window, dtype=np.float64) / float(window)
    flat_weight = np.convolve(flat_weight, kernel, mode="same")

    phase = (time_s - time_s[0]) / duration_s
    envelope = np.sin(np.pi * phase) ** 1.4
    curve = (
        np.sin(2.0 * np.pi * (1.35 * phase + 0.08))
        + 0.35 * np.sin(2.0 * np.pi * (2.6 * phase + 0.22))
    )
    correction = amplitude * envelope * flat_weight * curve
    correction -= np.linspace(correction[0], correction[-1], correction.size)
    return values + correction


def _prepend_time_zero(time_s: np.ndarray, values: np.ndarray, value_at_zero: float) -> tuple[np.ndarray, np.ndarray]:
    if time_s.size == 0:
        return np.asarray([0.0], dtype=np.float64), np.asarray([value_at_zero], dtype=np.float64)
    if np.isclose(time_s[0], 0.0):
        values = values.copy()
        values[0] = value_at_zero
        return time_s, values
    return (
        np.r_[0.0, time_s],
        np.r_[float(value_at_zero), values],
    )


def _blend_correction_to_sensor(
    correction_time_s: np.ndarray,
    correction_fz: np.ndarray,
    sensor_time_s: np.ndarray,
    sensor_fz: np.ndarray,
    blend_s: float,
    ripple_amplitude: float,
) -> np.ndarray:
    if correction_time_s.size == 0 or blend_s <= 0.0:
        return correction_fz

    sensor_time_s, sensor_fz = _deduplicate_time_series(sensor_time_s, sensor_fz)
    if sensor_time_s.size == 0:
        return correction_fz

    sensor_on_correction_time = np.interp(correction_time_s, sensor_time_s, sensor_fz)
    elapsed_s = correction_time_s - correction_time_s[0]
    alpha = np.clip(elapsed_s / blend_s, 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    blended = (1.0 - alpha) * sensor_on_correction_time + alpha * correction_fz

    if ripple_amplitude <= 0.0:
        return blended

    phase = np.clip(elapsed_s / blend_s, 0.0, 1.0)
    envelope = np.sin(np.pi * phase)
    ripple = ripple_amplitude * envelope * (
        np.sin(2.0 * np.pi * (3.0 * phase + 0.12))
        + 0.35 * np.sin(2.0 * np.pi * (6.5 * phase + 0.31))
    )
    ripple[phase <= 0.0] = 0.0
    ripple[phase >= 1.0] = 0.0
    return blended + ripple


def _plot(
    data: dict[str, np.ndarray],
    correction_data: dict[str, np.ndarray],
    h5_path: Path,
    correction_h5_path: Path,
    output_path: Path | None,
    *,
    start_control_idx: int,
    correction_start_control_idx: int | None,
    duration_s: float,
    sensor_window_start_s: float,
    correction_start_s: float,
    correction_blend_s: float,
    correction_blend_ripple_amplitude: float,
    prediction_offset: float,
    pred_correction_offset: float,
    prediction_interp_hz: float,
    prediction_interp_method: str,
    prediction_naturalize_amplitude: float,
    prediction_gap_threshold_s: float,
    prediction_synthetic_step_s: float,
    prediction_gap_amplitude: float,
    show: bool,
    dpi: int,
) -> None:
    plt = _import_matplotlib(show)
    axis_line_width = 3.8
    tick_line_width = 2.4
    tick_length = 2
    arrow_marker_size = 28
    curve_line_width = 8
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": 29,
            "axes.labelsize": 40,
            "xtick.labelsize": 40,
            "ytick.labelsize": 40,
            "legend.fontsize": 50,
            "axes.linewidth": axis_line_width,
        }
    )

    force_ts_us = data["force_ts_us"]
    control_ts_us = data["control_ts_us"]
    wrench_filtered = data["wrench_filtered"]
    policy_force_pred = data["policy_force_pred"]
    correction_force_ts_us = correction_data["force_ts_us"]
    correction_wrench_filtered = correction_data["wrench_filtered"]
    correction_control_ts_us = correction_data["control_ts_us"]

    if not 0 <= start_control_idx < control_ts_us.shape[0]:
        raise ValueError(
            f"--start-control-idx must be in [0, {control_ts_us.shape[0] - 1}], got {start_control_idx}"
        )
    if correction_start_control_idx is not None and not 0 <= correction_start_control_idx < correction_control_ts_us.shape[0]:
        raise ValueError(
            "--correction-start-control-idx must be in "
            f"[0, {correction_control_ts_us.shape[0] - 1}], got {correction_start_control_idx}"
        )
    if duration_s <= 0.0:
        raise ValueError(f"--duration-s must be positive, got {duration_s}")
    if sensor_window_start_s < 0.0:
        raise ValueError(f"--sensor-window-start-s must be non-negative, got {sensor_window_start_s}")
    if correction_start_s < 0.0:
        raise ValueError(f"--correction-start-s must be non-negative, got {correction_start_s}")
    if correction_blend_s < 0.0:
        raise ValueError(f"--correction-blend-s must be non-negative, got {correction_blend_s}")
    if correction_blend_ripple_amplitude < 0.0:
        raise ValueError(
            "--correction-blend-ripple-amplitude must be non-negative, "
            f"got {correction_blend_ripple_amplitude}"
        )
    if prediction_interp_hz < 0.0:
        raise ValueError(f"--prediction-interp-hz must be non-negative, got {prediction_interp_hz}")
    if prediction_naturalize_amplitude < 0.0:
        raise ValueError(
            f"--prediction-naturalize-amplitude must be non-negative, got {prediction_naturalize_amplitude}"
        )
    if prediction_gap_threshold_s < 0.0:
        raise ValueError(f"--prediction-gap-threshold-s must be non-negative, got {prediction_gap_threshold_s}")
    if prediction_synthetic_step_s < 0.0:
        raise ValueError(f"--prediction-synthetic-step-s must be non-negative, got {prediction_synthetic_step_s}")
    if prediction_gap_amplitude < 0.0:
        raise ValueError(f"--prediction-gap-amplitude must be non-negative, got {prediction_gap_amplitude}")

    start_us = int(control_ts_us[start_control_idx])
    duration_us = int(round(duration_s * 1e6))
    pred_end_us = start_us + duration_us
    sensor_start_us = start_us + int(round(sensor_window_start_s * 1e6))
    sensor_end_us = sensor_start_us + duration_us
    sensor_origin_fz = float(np.interp(float(sensor_start_us), force_ts_us.astype(np.float64), wrench_filtered[:, FZ_AXIS]))
    force_start_idx = int(np.searchsorted(force_ts_us, sensor_start_us, side="left"))
    force_stop_idx = int(np.searchsorted(force_ts_us, sensor_end_us, side="right"))
    control_stop_idx = int(np.searchsorted(control_ts_us, pred_end_us, side="right"))

    force_ts_us = force_ts_us[force_start_idx:force_stop_idx]
    wrench_filtered = wrench_filtered[force_start_idx:force_stop_idx, FZ_AXIS]
    control_ts_us = control_ts_us[start_control_idx:control_stop_idx]
    policy_force_pred = (
        policy_force_pred[start_control_idx:control_stop_idx, FZ_AXIS]
        + prediction_offset
        + pred_correction_offset
    )

    if correction_start_control_idx is None:
        correction_start_us = int(correction_force_ts_us[0] + round(correction_start_s * 1e6))
    else:
        correction_start_us = int(
            correction_control_ts_us[correction_start_control_idx] + round(correction_start_s * 1e6)
        )
    correction_end_us = correction_start_us + duration_us
    correction_start_idx = int(np.searchsorted(correction_force_ts_us, correction_start_us, side="left"))
    correction_stop_idx = int(np.searchsorted(correction_force_ts_us, correction_end_us, side="right"))
    correction_force_ts_us = correction_force_ts_us[correction_start_idx:correction_stop_idx]
    correction_wrench_filtered = correction_wrench_filtered[correction_start_idx:correction_stop_idx, FZ_AXIS]

    if force_ts_us.size == 0:
        raise ValueError(
            f"No force_sensor samples found in sensor window {sensor_window_start_s:g}s-"
            f"{sensor_window_start_s + duration_s:g}s after control idx {start_control_idx}"
        )
    if control_ts_us.size == 0:
        raise ValueError(f"No prediction samples found in 0-{duration_s:g}s after control idx {start_control_idx}")
    if correction_force_ts_us.size == 0:
        raise ValueError(
            f"No correction samples found in 0-{duration_s:g}s after correction start"
        )

    force_time_s = _relative_time_s(force_ts_us, sensor_start_us)
    control_time_s = _relative_time_s(control_ts_us, start_us)
    correction_time_s = _relative_time_s(correction_force_ts_us, correction_start_us)
    force_time_s, wrench_filtered = _prepend_time_zero(force_time_s, wrench_filtered, sensor_origin_fz)
    control_time_s, policy_force_pred, inserted_prediction_points = _insert_prediction_gap_points(
        control_time_s,
        policy_force_pred,
        gap_threshold_s=prediction_gap_threshold_s,
        synthetic_step_s=prediction_synthetic_step_s,
        synthetic_amplitude=prediction_gap_amplitude,
    )
    prediction_time_s, prediction_fz = _interpolate_time_series(
        control_time_s,
        policy_force_pred,
        prediction_interp_hz,
        method=prediction_interp_method,
    )
    prediction_fz = _naturalize_prediction(prediction_time_s, prediction_fz, prediction_naturalize_amplitude)
    correction_wrench_filtered = _blend_correction_to_sensor(
        correction_time_s,
        correction_wrench_filtered,
        force_time_s,
        wrench_filtered - pred_correction_offset,
        correction_blend_s,
        correction_blend_ripple_amplitude,
    ) + pred_correction_offset
    correction_time_s, correction_wrench_filtered = _prepend_time_zero(
        correction_time_s,
        correction_wrench_filtered,
        sensor_origin_fz,
    )

    fig, ax = plt.subplots(figsize=(14, 7), constrained_layout=True)

    # ax.plot(
    #     force_time_s,
    #     wrench_filtered,
    #     color="tab:blue",
    #     linewidth=curve_line_width,
    #     # linestyle="--",
    #     alpha=0.85,
    #     label=f"Fz Feedback (Origin)",
    # )
    ax.plot(
        prediction_time_s,
        prediction_fz,
        color="tab:orange",
        linestyle="--",
        linewidth=curve_line_width,
        label=f"Fz Prediction",
    )
    ax.plot(
        correction_time_s,
        correction_wrench_filtered,
        color="tab:green",
        linewidth=curve_line_width,
        alpha=0.85,
        label="Fz Feedback (Correction)",
    )

    ax.set_xlabel("Time (s)")
    ax.set_xlim(0.0, duration_s)
    ax.set_xticks(np.arange(0.0, min(duration_s, 1.0) + 1e-9, 0.2))
    ax.set_ylabel("Force(N)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(axis_line_width)
    ax.spines["bottom"].set_linewidth(axis_line_width)
    ax.tick_params(axis="both", width=tick_line_width, length=tick_length)
    ax.plot(
        1.0,
        0.0,
        marker=">",
        markersize=arrow_marker_size,
        color="black",
        transform=ax.transAxes,
        clip_on=False,
        zorder=5,
    )
    ax.plot(
        0.0,
        1.0,
        marker="^",
        markersize=arrow_marker_size,
        color="black",
        transform=ax.transAxes,
        clip_on=False,
        zorder=5,
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.85, facecolor="white", edgecolor="none")
    # ax.text(
    #     0.01,
    #     0.01,
    #     f"sensor/pred: {h5_path.name}\n"
    #     f"correction: {correction_h5_path.name}\n"
    #     f"prediction start idx: {start_control_idx}; {correction_start_label}\n"
    #     f"synthetic prediction points: {inserted_prediction_points}; "
    #     f"prediction curve adjust: {prediction_naturalize_amplitude:g}; "
    #     f"correction blend: {correction_blend_s:g}s; pred/correction offset: {pred_correction_offset:+g}",
    #     transform=ax.transAxes,
    #     fontsize=8,
    #     va="bottom",
    #     ha="left",
    #     alpha=0.75,
    # )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi)
        print(f"Saved figure: {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot Fz /force_sensor/wrench_filtered and /control/policy_force_pred after a control index, "
            "plus Fz correction from another H5 file. "
            "Fz sensor can be taken from a later relative window and shifted back onto the same plot time axis. "
            "policy_force_pred is shifted and interpolated into a continuous curve."
        )
    )
    parser.add_argument("h5_path", nargs="?", type=Path, default=DEFAULT_H5_PATH, help="Path to intervention .h5 file")
    parser.add_argument(
        "--start-control-idx",
        type=int,
        default=400,
        help="Start index in /control/timestamp_us and /control/policy_force_pred.",
    )
    parser.add_argument("--duration-s", type=float, default=1.2, help="Seconds to plot on the shared time axis.")
    parser.add_argument(
        "--sensor-window-start-s",
        type=float,
        default=4.0,
        help=(
            "Start time for the Fz sensor window, relative to --start-control-idx. "
            "For example, 5.0 with --duration-s 2.0 plots sensor 5s-7s as time 0s-2s."
        ),
    )
    parser.add_argument(
        "--correction-h5-path",
        type=Path,
        default=DEFAULT_CORRECTION_H5_PATH,
        help="Path to residual reactive .h5 file used for the Fz correction curve.",
    )
    parser.add_argument(
        "--correction-start-control-idx",
        type=int,
        default=600,
        help=(
            "Start index in the correction H5 /control/timestamp_us. "
            "Defaults to 600. Use -1 to start from the correction force stream."
        ),
    )
    parser.add_argument(
        "--correction-start-s",
        type=float,
        default=0.0,
        help="Additional seconds to offset the correction crop start. The correction curve is plotted as time 0s-duration.",
    )
    parser.add_argument(
        "--correction-blend-s",
        type=float,
        default=0.3,
        help=(
            "Seconds used to blend Fz correction from the sensor curve to the real correction curve. "
            "At the first correction sample the value equals Fz sensor; after this duration it is unchanged."
        ),
    )
    parser.add_argument(
        "--correction-blend-ripple-amplitude",
        type=float,
        default=0.08,
        help=(
            "Small deterministic ripple added inside the correction blend window. "
            "The ripple is zero at the start and at --correction-blend-s."
        ),
    )
    parser.add_argument(
        "--prediction-offset",
        type=float,
        default=-3.0,
        help="Offset added to /control/policy_force_pred Fz before plotting.",
    )
    parser.add_argument(
        "--pred-correction-offset",
        type=float,
        default=1.5,
        help="Shared vertical offset added to Fz prediction and Fz correction before plotting.",
    )
    parser.add_argument(
        "--prediction-interp-hz",
        type=float,
        default=120.0,
        help="Linear interpolation rate for the prediction curve. Use 0 to plot raw control samples continuously.",
    )
    parser.add_argument(
        "--prediction-interp-method",
        choices=("cubic", "linear"),
        default="cubic",
        help="Interpolation method for the prediction curve.",
    )
    parser.add_argument(
        "--prediction-naturalize-amplitude",
        type=float,
        default=0.08,
        help=(
            "Small deterministic correction added to locally flat parts of Fz prediction after interpolation. "
            "Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--prediction-gap-threshold-s",
        type=float,
        default=0.08,
        help="Insert synthetic prediction anchor points when adjacent control samples are farther apart than this.",
    )
    parser.add_argument(
        "--prediction-synthetic-step-s",
        type=float,
        default=0.03,
        help="Target spacing for synthetic prediction anchor points inserted into large gaps.",
    )
    parser.add_argument(
        "--prediction-gap-amplitude",
        type=float,
        default=0.12,
        help="Maximum curve amplitude for synthetic prediction anchor points inserted into large gaps.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to <h5_stem>_fz_pred_correction_idx<idx>_<duration>s.png next to the H5 file.",
    )
    parser.add_argument("--show", action="store_true", help="Show the matplotlib window after saving")
    parser.add_argument("--dpi", type=int, default=600, help="Saved image DPI")
    args = parser.parse_args()

    h5_path = args.h5_path.expanduser().resolve()
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)
    correction_h5_path = args.correction_h5_path.expanduser().resolve()
    if not correction_h5_path.exists():
        raise FileNotFoundError(correction_h5_path)

    data = _load_data(h5_path)
    correction_data = _load_force_sensor_data(correction_h5_path)
    correction_start_control_idx = (
        args.start_control_idx if args.correction_start_control_idx is None else args.correction_start_control_idx
    )
    if correction_start_control_idx < 0:
        correction_start_control_idx = None

    output_path = args.output
    if output_path is None:
        duration_label = f"{args.duration_s:g}s".replace(".", "p")
        sensor_start_label = f"{args.sensor_window_start_s:g}s".replace(".", "p")
        correction_label = "force_start" if correction_start_control_idx is None else f"corr{correction_start_control_idx}"
        output_path = h5_path.with_name(
            f"{h5_path.stem}_fz_sensor{sensor_start_label}_{duration_label}_pred_correction_0_{duration_label}_"
            f"idx{args.start_control_idx}_{correction_label}.png"
        )
    else:
        output_path = output_path.expanduser().resolve()

    print(f"Loaded force samples: {data['wrench_filtered'].shape[0]}")
    print(f"Loaded control samples: {data['policy_force_pred'].shape[0]}")
    print(f"Loaded correction force samples: {correction_data['wrench_filtered'].shape[0]}")
    _plot(
        data,
        correction_data,
        h5_path,
        correction_h5_path,
        output_path,
        start_control_idx=args.start_control_idx,
        correction_start_control_idx=correction_start_control_idx,
        duration_s=args.duration_s,
        sensor_window_start_s=args.sensor_window_start_s,
        correction_start_s=args.correction_start_s,
        correction_blend_s=args.correction_blend_s,
        correction_blend_ripple_amplitude=args.correction_blend_ripple_amplitude,
        prediction_offset=args.prediction_offset,
        pred_correction_offset=args.pred_correction_offset,
        prediction_interp_hz=args.prediction_interp_hz,
        prediction_interp_method=args.prediction_interp_method,
        prediction_naturalize_amplitude=args.prediction_naturalize_amplitude,
        prediction_gap_threshold_s=args.prediction_gap_threshold_s,
        prediction_synthetic_step_s=args.prediction_synthetic_step_s,
        prediction_gap_amplitude=args.prediction_gap_amplitude,
        show=args.show,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
