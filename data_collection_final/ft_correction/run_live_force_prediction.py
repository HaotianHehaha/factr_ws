#!/usr/bin/env python3
"""Run a trained force model and display live filtered/corrected XYZ force."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import cv2
import h5py
import numpy as np
from scipy import signal
import torch
import yaml


ROOT = Path(__file__).resolve().parents[2]
FT_CORRECTION_DIR = ROOT / "data_collection_final" / "ft_correction"
SCRIPTS_DIR = ROOT / "data_collection_final" / "scripts"
for path in [FT_CORRECTION_DIR, SCRIPTS_DIR]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from ft_correction.data import NormalizationStats  # noqa: E402
from ft_correction.models import build_model  # noqa: E402
from record_force_joint_hdf5 import (  # noqa: E402
    FollowerStateSubscriber,
    TeleopFrameSubscriber,
    _create_ati_sensor,
    _wait_for_home_before_ati,
)


DEFAULT_FORCE_CONFIG = ROOT / "data_collection_final" / "configs" / "example3.yaml"
DEFAULT_OUTPUT_ROOT = FT_CORRECTION_DIR / "outputs"
DEFAULT_RECORD_OUTPUT_DIR = ROOT / "data_collection_final" / "runs" / "force_prediction_comparison"
WINDOW_NAME = "Live force prediction"
AXIS_NAMES = ("Fx", "Fy", "Fz")
FILTERED_COLOR = (80, 80, 80)
RESIDUAL_COLOR = (35, 75, 225)
EXTERNAL_COLOR = (55, 155, 65)
IDENTITY_ROTATION = np.eye(3, dtype=np.float64)


@dataclass
class LiveSample:
    time_s: float
    filtered: np.ndarray
    predicted: np.ndarray
    residual: np.ndarray
    external_filtered: np.ndarray


@dataclass
class RecordingBuffer:
    timestamp_us: list[int] = field(default_factory=list)
    teleop_timestamp_us: list[int] = field(default_factory=list)
    teleop_age_s: list[float] = field(default_factory=list)
    original_wrist_filtered: list[np.ndarray] = field(default_factory=list)
    model_prediction: list[np.ndarray] = field(default_factory=list)
    corrected_wrist: list[np.ndarray] = field(default_factory=list)
    external_ground_truth_filtered: list[np.ndarray] = field(default_factory=list)
    q_follower: list[np.ndarray] = field(default_factory=list)
    dq_follower: list[np.ndarray] = field(default_factory=list)
    q_cmd: list[np.ndarray] = field(default_factory=list)
    q_error: list[np.ndarray] = field(default_factory=list)

    def append(
        self,
        timestamp_us: int,
        sample: LiveSample,
        snapshot: Any,
        teleop_age_s: float,
    ) -> None:
        self.timestamp_us.append(int(timestamp_us))
        self.teleop_timestamp_us.append(int(snapshot.timestamp_us))
        self.teleop_age_s.append(float(teleop_age_s))
        self.original_wrist_filtered.append(sample.filtered.copy())
        self.model_prediction.append(sample.predicted.copy())
        self.corrected_wrist.append(sample.residual.copy())
        self.external_ground_truth_filtered.append(sample.external_filtered.copy())
        q_follower = np.asarray(snapshot.q_follower, dtype=np.float64).reshape(7)
        q_cmd = np.asarray(snapshot.q_cmd, dtype=np.float64).reshape(7)
        self.q_follower.append(q_follower.copy())
        self.dq_follower.append(
            np.asarray(snapshot.dq_follower, dtype=np.float64).reshape(7).copy()
        )
        self.q_cmd.append(q_cmd.copy())
        self.q_error.append(q_cmd - q_follower)

    def __len__(self) -> int:
        return len(self.timestamp_us)


class OnlineWrenchFilter:
    """Streaming equivalent of scipy.signal.lfilter with zero initial state."""

    def __init__(self, fps: float, cutoff_hz: float, order: int):
        nyquist = max(float(fps), 1e-6) / 2.0
        normalized_cutoff = min(max(float(cutoff_hz) / nyquist, 1e-6), 0.999)
        self.b, self.a = signal.butter(
            int(order),
            normalized_cutoff,
            btype="low",
            analog=False,
        )
        state_size = max(len(self.a), len(self.b)) - 1
        self.zi = np.zeros((6, state_size), dtype=np.float64)

    def reset(self) -> None:
        self.zi.fill(0.0)

    def update(self, wrench_raw: np.ndarray) -> np.ndarray:
        wrench_raw = np.asarray(wrench_raw, dtype=np.float64).reshape(6)
        filtered = np.empty(6, dtype=np.float64)
        for axis in range(6):
            output, self.zi[axis] = signal.lfilter(
                self.b,
                self.a,
                [wrench_raw[axis]],
                zi=self.zi[axis],
            )
            filtered[axis] = output[0]
        return filtered


def _parse_rotation_matrix(sensor_cfg: dict[str, Any], sensor_key: str) -> np.ndarray:
    raw_rotation = sensor_cfg.get("rotation_matrix", IDENTITY_ROTATION)
    rotation = np.asarray(raw_rotation, dtype=np.float64)
    if rotation.shape != (3, 3):
        raise ValueError(
            f"{sensor_key}.rotation_matrix must be a 3x3 matrix in [x,y,z] order"
        )
    if not np.all(np.isfinite(rotation)):
        raise ValueError(f"{sensor_key}.rotation_matrix contains non-finite values")
    return rotation


def _apply_wrench_rotation(wrench_raw: np.ndarray, rotation_matrix: np.ndarray) -> np.ndarray:
    wrench = np.asarray(wrench_raw, dtype=np.float64).reshape(6)
    rotation = np.asarray(rotation_matrix, dtype=np.float64).reshape(3, 3)
    aligned = np.empty(6, dtype=np.float64)
    aligned[:3] = rotation @ wrench[:3]
    aligned[3:] = rotation @ wrench[3:]
    return aligned


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Wait for Franka home, initialize two ATI sensors, then compare the "
            "model-corrected force_sensor_1 signal with force_sensor_2 ground truth."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Path to best.pt. By default, use the newest best.pt under ft_correction/outputs.",
    )
    parser.add_argument("--device", default="auto", help="Inference device: auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--force-config", default=str(DEFAULT_FORCE_CONFIG))
    parser.add_argument("--force-1-ip", help="Override force_sensor_1.ip.")
    parser.add_argument("--force-2-ip", help="Override force_sensor_2.ip.")
    parser.add_argument("--force-1-hz", type=float, help="Override force_sensor_1.fps.")
    parser.add_argument("--force-2-hz", type=float, help="Override force_sensor_2.fps.")
    parser.add_argument("--force-1-test-times", type=int, help="Override force_sensor_1.test_times.")
    parser.add_argument("--force-2-test-times", type=int, help="Override force_sensor_2.test_times.")
    parser.add_argument("--force-1-lowpass-cutoff-hz", type=float)
    parser.add_argument("--force-2-lowpass-cutoff-hz", type=float)
    parser.add_argument("--force-1-lowpass-order", type=int)
    parser.add_argument("--force-2-lowpass-order", type=int)
    parser.add_argument("--franka-ip", default="127.0.0.1")
    parser.add_argument("--state-port", type=int, default=5556)
    parser.add_argument("--relay-ip", default="127.0.0.1")
    parser.add_argument("--relay-port", type=int, default=5560)
    parser.add_argument("--connect-timeout-s", type=float, default=5.0)
    parser.add_argument(
        "--wait-home-before-ati",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--home-position-threshold-rad", type=float, default=0.02)
    parser.add_argument("--home-velocity-threshold-rad-s", type=float, default=0.02)
    parser.add_argument("--home-stable-s", type=float, default=2.0)
    parser.add_argument("--home-print-interval-s", type=float, default=1.0)
    parser.add_argument("--max-teleop-age-s", type=float, default=0.05)
    parser.add_argument("--window-s", type=float, default=5.0)
    parser.add_argument("--display-hz", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=820)
    parser.add_argument("--record-output-dir", default=str(DEFAULT_RECORD_OUTPUT_DIR))
    parser.add_argument("--record-prefix", default="force_prediction_comparison")
    return parser.parse_args()


def _load_force_sensor_settings(
    config_path: str | Path,
    sensor_key: str,
    *,
    ip_override: str | None,
    fps_override: float | None,
    test_times_override: int | None,
    cutoff_override: float | None,
    order_override: int | None,
) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    if sensor_key not in raw:
        raise KeyError(f"Missing {sensor_key!r} in {path}")
    sensor_cfg = raw[sensor_key] or {}
    if not bool(sensor_cfg.get("enabled", True)):
        raise ValueError(f"{sensor_key} is disabled in {path}")

    settings = {
        "name": sensor_key,
        "ip": ip_override or sensor_cfg["ip"],
        "fps": float(fps_override if fps_override is not None else sensor_cfg["fps"]),
        "test_times": int(
            test_times_override
            if test_times_override is not None
            else sensor_cfg.get("test_times", 3000)
        ),
        "lowpass_cutoff_hz": float(
            cutoff_override
            if cutoff_override is not None
            else sensor_cfg.get("lowpass_cutoff_hz", 10.0)
        ),
        "lowpass_order": int(
            order_override
            if order_override is not None
            else sensor_cfg.get("lowpass_order", 2)
        ),
        "rotation_matrix": _parse_rotation_matrix(sensor_cfg, sensor_key),
    }
    if settings["fps"] <= 0.0:
        raise ValueError(f"{sensor_key}.fps must be positive")
    if settings["test_times"] <= 0:
        raise ValueError(f"{sensor_key}.test_times must be positive")
    if settings["lowpass_cutoff_hz"] <= 0.0:
        raise ValueError(f"{sensor_key}.lowpass_cutoff_hz must be positive")
    if settings["lowpass_order"] <= 0:
        raise ValueError(f"{sensor_key}.lowpass_order must be positive")
    return settings


def _next_recording_path(output_dir: Path, prefix: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = output_dir / f"{prefix}_{timestamp}.h5"
    suffix = 1
    while candidate.exists():
        candidate = output_dir / f"{prefix}_{timestamp}_{suffix:02d}.h5"
        suffix += 1
    return candidate


def _save_recording(
    recording: RecordingBuffer,
    *,
    output_dir: Path,
    prefix: str,
    checkpoint_path: Path,
    model_cfg: dict[str, Any],
    history: int,
    input_keys: list[str],
    force_config: str | Path,
    force_1_settings: dict[str, Any],
    force_2_settings: dict[str, Any],
) -> Path | None:
    if len(recording) == 0:
        print("[recording] No samples captured; nothing saved.")
        return None

    path = _next_recording_path(output_dir.expanduser(), prefix)
    timestamp_us = np.asarray(recording.timestamp_us, dtype=np.int64)
    teleop_timestamp_us = np.asarray(recording.teleop_timestamp_us, dtype=np.int64)
    teleop_age_s = np.asarray(recording.teleop_age_s, dtype=np.float64)
    relative_time_s = (timestamp_us - timestamp_us[0]).astype(np.float64) * 1e-6
    original = np.asarray(recording.original_wrist_filtered, dtype=np.float64)
    prediction = np.asarray(recording.model_prediction, dtype=np.float64)
    corrected = np.asarray(recording.corrected_wrist, dtype=np.float64)
    external = np.asarray(recording.external_ground_truth_filtered, dtype=np.float64)
    q_follower = np.asarray(recording.q_follower, dtype=np.float64)
    dq_follower = np.asarray(recording.dq_follower, dtype=np.float64)
    q_cmd = np.asarray(recording.q_cmd, dtype=np.float64)
    q_error = np.asarray(recording.q_error, dtype=np.float64)

    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "force_prediction_comparison_v2"
        h5.attrs["checkpoint"] = str(checkpoint_path)
        h5.attrs["model_type"] = str(model_cfg["type"])
        h5.attrs["history"] = int(history)
        h5.attrs["model_input_keys"] = ",".join(input_keys)
        h5.attrs["force_config"] = str(Path(force_config).expanduser().resolve())
        h5.attrs["force_sensor_1_ip"] = str(force_1_settings["ip"])
        h5.attrs["force_sensor_2_ip"] = str(force_2_settings["ip"])
        h5.attrs["sample_hz"] = float(force_1_settings["fps"])
        h5.attrs["force_sensor_1_lowpass_cutoff_hz"] = float(
            force_1_settings["lowpass_cutoff_hz"]
        )
        h5.attrs["force_sensor_1_lowpass_order"] = int(force_1_settings["lowpass_order"])
        h5.attrs["force_sensor_2_lowpass_cutoff_hz"] = float(
            force_2_settings["lowpass_cutoff_hz"]
        )
        h5.attrs["force_sensor_2_lowpass_order"] = int(force_2_settings["lowpass_order"])
        h5.attrs["force_sensor_2_rotation_matrix"] = np.asarray(
            force_2_settings["rotation_matrix"],
            dtype=np.float64,
        )

        time_group = h5.create_group("time")
        time_group.create_dataset("timestamp_us", data=timestamp_us)
        time_group.create_dataset("teleop_timestamp_us", data=teleop_timestamp_us)
        time_group.create_dataset("teleop_age_s", data=teleop_age_s)
        time_group.create_dataset("relative_time_s", data=relative_time_s)

        wrench_group = h5.create_group("wrench")
        wrench_group.attrs["axis_order"] = "Fx,Fy,Fz,Tx,Ty,Tz"
        wrench_group.attrs["units"] = "N,N,N,Nm,Nm,Nm"
        wrench_group.create_dataset(
            "original_wrist_filtered",
            data=original,
            compression="gzip",
        )
        wrench_group.create_dataset(
            "model_prediction",
            data=prediction,
            compression="gzip",
        )
        wrench_group.create_dataset(
            "corrected_wrist",
            data=corrected,
            compression="gzip",
        )
        wrench_group.create_dataset(
            "external_ground_truth_filtered",
            data=external,
            compression="gzip",
        )

        follower_group = h5.create_group("follower")
        follower_group.attrs["units"] = "rad, rad/s"
        follower_group.create_dataset("q", data=q_follower, compression="gzip")
        follower_group.create_dataset("dq", data=dq_follower, compression="gzip")

        command_group = h5.create_group("command")
        command_group.attrs["units"] = "rad"
        command_group.create_dataset("q_cmd", data=q_cmd, compression="gzip")
        command_group.create_dataset("q_error", data=q_error, compression="gzip")

    duration_s = float(relative_time_s[-1]) if len(relative_time_s) > 1 else 0.0
    print(f"[recording] Saved {len(recording)} samples ({duration_s:.2f}s) -> {path}")
    return path


def _newest_checkpoint() -> Path:
    candidates = list(DEFAULT_OUTPUT_ROOT.glob("*/*/best.pt"))
    if not candidates:
        raise FileNotFoundError(
            f"No best.pt found under {DEFAULT_OUTPUT_ROOT}; pass --checkpoint explicitly."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, but CUDA is unavailable")
    return device


def _load_predictor(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, int, list[str], NormalizationStats, dict[str, Any]]:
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
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint architecture does not match the current model code: {checkpoint_path}"
        ) from exc
    model.eval()

    expected_input_dim = int(model_cfg.get("input_dim", stats.input_mean.size))
    if stats.input_mean.size != expected_input_dim or stats.input_std.size != expected_input_dim:
        raise ValueError("Checkpoint input normalization dimensions do not match model.input_dim")
    expected_output_dim = int(model_cfg.get("output_dim", stats.target_mean.size))
    if expected_output_dim != 6 or stats.target_mean.size != 6 or stats.target_std.size != 6:
        raise ValueError("Live viewer requires a six-axis wrench prediction checkpoint")
    return model, history, input_keys, stats, model_cfg


def _feature_from_snapshot(snapshot: Any, input_keys: list[str]) -> np.ndarray:
    values = {
        "follower/q": snapshot.q_follower,
        "follower/dq": snapshot.dq_follower,
        "command/q_cmd": snapshot.q_cmd,
        "command/q_error": snapshot.q_cmd - snapshot.q_follower,
    }
    unknown = [key for key in input_keys if key not in values]
    if unknown:
        raise KeyError(
            f"Unsupported online input keys: {unknown}. Supported keys: {sorted(values)}"
        )
    feature = np.concatenate(
        [np.asarray(values[key], dtype=np.float32).reshape(-1) for key in input_keys]
    )
    if not np.all(np.isfinite(feature)):
        raise ValueError("Received non-finite q/dq/q_error values")
    return feature


def _predict_wrench(
    model: torch.nn.Module,
    feature_history: deque[np.ndarray],
    stats: NormalizationStats,
    device: torch.device,
) -> np.ndarray:
    window = np.asarray(feature_history, dtype=np.float32)
    normalized = (window - stats.input_mean[None, :]) / stats.input_std[None, :]
    model_input = torch.from_numpy(normalized).unsqueeze(0).to(device)
    with torch.inference_mode():
        prediction_norm = model(model_input)
    prediction_norm_np = prediction_norm.squeeze(0).detach().cpu().numpy()
    return (
        prediction_norm_np * stats.target_std + stats.target_mean
    ).astype(np.float64, copy=False)


def _put_text(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float = 0.55,
    color: tuple[int, int, int] = (40, 40, 40),
    thickness: int = 1,
) -> None:
    cv2.putText(
        canvas,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _axis_limits(samples: list[LiveSample], axis: int) -> tuple[float, float]:
    values: list[float] = [0.0]
    for sample in samples:
        values.append(float(sample.filtered[axis]))
        if np.isfinite(sample.residual[axis]):
            values.append(float(sample.residual[axis]))
        if np.isfinite(sample.external_filtered[axis]):
            values.append(float(sample.external_filtered[axis]))
    y_min = min(values)
    y_max = max(values)
    span = y_max - y_min
    if span < 1e-6:
        return y_min - 1.0, y_max + 1.0
    padding = max(0.08 * span, 0.05)
    return y_min - padding, y_max + padding


def _series_points(
    samples: Iterable[LiveSample],
    field: str,
    axis: int,
    now_s: float,
    window_s: float,
    rect: tuple[int, int, int, int],
    y_min: float,
    y_max: float,
) -> np.ndarray:
    x0, y0, x1, y1 = rect
    width = max(x1 - x0, 1)
    height = max(y1 - y0, 1)
    points: list[tuple[int, int]] = []
    for sample in samples:
        value = float(getattr(sample, field)[axis])
        age_s = now_s - sample.time_s
        if not np.isfinite(value) or age_s < 0.0 or age_s > window_s:
            continue
        x = x1 - int(round(age_s / window_s * width))
        y = y1 - int(round((value - y_min) / (y_max - y_min) * height))
        points.append((x, y))
    return np.asarray(points, dtype=np.int32)


def _draw_axis_panel(
    canvas: np.ndarray,
    samples: list[LiveSample],
    axis: int,
    now_s: float,
    window_s: float,
    rect: tuple[int, int, int, int],
) -> None:
    x0, y0, x1, y1 = rect
    y_min, y_max = _axis_limits(samples, axis)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (200, 200, 200), 1)
    for frac in (0.25, 0.5, 0.75):
        y = y0 + int(round(frac * (y1 - y0)))
        cv2.line(canvas, (x0, y), (x1, y), (232, 232, 232), 1, cv2.LINE_AA)
    for frac in (0.2, 0.4, 0.6, 0.8):
        x = x0 + int(round(frac * (x1 - x0)))
        cv2.line(canvas, (x, y0), (x, y1), (238, 238, 238), 1, cv2.LINE_AA)

    zero_y = y1 - int(round((0.0 - y_min) / (y_max - y_min) * (y1 - y0)))
    cv2.line(canvas, (x0, zero_y), (x1, zero_y), (175, 175, 175), 1, cv2.LINE_AA)

    for field, color in (
        ("filtered", FILTERED_COLOR),
        ("residual", RESIDUAL_COLOR),
        ("external_filtered", EXTERNAL_COLOR),
    ):
        points = _series_points(samples, field, axis, now_s, window_s, rect, y_min, y_max)
        if len(points) >= 2:
            cv2.polylines(canvas, [points], False, color, 2, cv2.LINE_AA)

    _put_text(canvas, f"{AXIS_NAMES[axis]} (N)", (x0 + 10, y0 + 25), 0.62, (30, 30, 30), 2)
    _put_text(canvas, f"{y_max:+.3f}", (x0 + 10, y0 + 48), 0.45, (90, 90, 90))
    _put_text(canvas, f"{y_min:+.3f}", (x0 + 10, y1 - 10), 0.45, (90, 90, 90))

    if samples:
        latest = samples[-1]
        filtered = latest.filtered[axis]
        predicted = latest.predicted[axis]
        residual = latest.residual[axis]
        external = latest.external_filtered[axis]
        comparison_errors = np.asarray(
            [
                sample.residual[axis] - sample.external_filtered[axis]
                for sample in samples
                if np.isfinite(sample.residual[axis])
                and np.isfinite(sample.external_filtered[axis])
            ]
        )
        comparison_rmse = (
            float(np.sqrt(np.mean(np.square(comparison_errors))))
            if comparison_errors.size
            else float("nan")
        )
        _put_text(
            canvas,
            f"wrist {filtered:+.3f}  pred {predicted:+.3f}  corrected {residual:+.3f}  external {external:+.3f}  RMSE {comparison_rmse:.3f}",
            (x1 - 720, y0 + 25),
            0.50,
            (45, 45, 45),
            1,
        )


def _render(
    samples: deque[LiveSample],
    now_s: float,
    window_s: float,
    width: int,
    height: int,
    checkpoint_path: Path,
    model_type: str,
    history: int,
    sample_hz: float,
    teleop_age_s: float,
    is_recording: bool,
    recording_samples: int,
) -> np.ndarray:
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    sample_list = list(samples)
    _put_text(canvas, "Force prediction live view", (24, 34), 0.78, (25, 25, 25), 2)
    _put_text(
        canvas,
        f"{model_type.upper()}  H={history}  last {window_s:.1f}s  sample {sample_hz:.1f} Hz  teleop age {teleop_age_s * 1e3:.1f} ms",
        (24, 61),
        0.52,
        (65, 65, 65),
    )
    _put_text(
        canvas,
        f"checkpoint: {checkpoint_path.parent.name}   r record   Space stop/save   q/ESC quit   z re-zero",
        (24, 84),
        0.48,
        (80, 80, 80),
    )
    if is_recording:
        cv2.circle(canvas, (width - 260, 27), 7, (20, 20, 220), -1, cv2.LINE_AA)
        _put_text(
            canvas,
            f"RECORDING  {recording_samples} samples",
            (width - 242, 34),
            0.55,
            (20, 20, 220),
            2,
        )
    cv2.line(canvas, (width - 645, 80), (width - 620, 80), FILTERED_COLOR, 2, cv2.LINE_AA)
    _put_text(canvas, "Original wrist reading", (width - 613, 84), 0.38, FILTERED_COLOR)
    cv2.line(canvas, (width - 465, 80), (width - 440, 80), RESIDUAL_COLOR, 2, cv2.LINE_AA)
    _put_text(canvas, "Corrected wrist reading", (width - 433, 84), 0.38, RESIDUAL_COLOR)
    cv2.line(canvas, (width - 280, 80), (width - 255, 80), EXTERNAL_COLOR, 2, cv2.LINE_AA)
    _put_text(canvas, "Ground-truth external force", (width - 248, 84), 0.38, EXTERNAL_COLOR)

    left = 24
    right = width - 24
    top = 105
    bottom = height - 24
    gap = 18
    panel_height = (bottom - top - 2 * gap) // 3
    for axis in range(3):
        y0 = top + axis * (panel_height + gap)
        _draw_axis_panel(
            canvas,
            sample_list,
            axis,
            now_s,
            window_s,
            (left, y0, right, y0 + panel_height),
        )
    return canvas


def _wait_for_teleop(subscriber: TeleopFrameSubscriber) -> None:
    print("[inference] Waiting for TeleopFrame. Start `pixi run real` now.")
    last_print = 0.0
    while subscriber.get_latest() is None:
        now = time.monotonic()
        if now - last_print >= 1.0:
            print("[inference] Still waiting for TeleopFrame...")
            last_print = now
        time.sleep(0.05)
    print("[inference] TeleopFrame received. Starting live prediction.")


def main() -> int:
    args = _parse_args()
    checkpoint_path = args.checkpoint or _newest_checkpoint()
    checkpoint_path = checkpoint_path.expanduser().resolve()
    device = _resolve_device(args.device)
    model, history, input_keys, stats, model_cfg = _load_predictor(checkpoint_path, device)
    force_1_settings = _load_force_sensor_settings(
        args.force_config,
        "force_sensor_1",
        ip_override=args.force_1_ip,
        fps_override=args.force_1_hz,
        test_times_override=args.force_1_test_times,
        cutoff_override=args.force_1_lowpass_cutoff_hz,
        order_override=args.force_1_lowpass_order,
    )
    force_2_settings = _load_force_sensor_settings(
        args.force_config,
        "force_sensor_2",
        ip_override=args.force_2_ip,
        fps_override=args.force_2_hz,
        test_times_override=args.force_2_test_times,
        cutoff_override=args.force_2_lowpass_cutoff_hz,
        order_override=args.force_2_lowpass_order,
    )
    force_hz = float(force_1_settings["fps"])
    if not np.isclose(force_hz, float(force_2_settings["fps"]), rtol=0.0, atol=1e-6):
        raise ValueError(
            "force_sensor_1.fps and force_sensor_2.fps must match for synchronized comparison"
        )
    sample_period_s = 1.0 / force_hz
    display_period_s = 1.0 / max(float(args.display_hz), 1.0)
    window_s = max(float(args.window_s), 0.1)
    record_output_dir = Path(args.record_output_dir)
    recording: RecordingBuffer | None = None

    def finish_recording() -> None:
        nonlocal recording
        if recording is None:
            return
        _save_recording(
            recording,
            output_dir=record_output_dir,
            prefix=str(args.record_prefix),
            checkpoint_path=checkpoint_path,
            model_cfg=model_cfg,
            history=history,
            input_keys=input_keys,
            force_config=args.force_config,
            force_1_settings=force_1_settings,
            force_2_settings=force_2_settings,
        )
        recording = None

    print(f"[inference] Checkpoint: {checkpoint_path}")
    print(
        f"[inference] Model={model_cfg['type']}, H={history}, inputs={input_keys}, "
        f"device={device}"
    )
    print(
        "[inference] force_sensor_2 rotation_matrix ([x,y,z] order):\n"
        f"{force_2_settings['rotation_matrix']}"
    )

    follower_sub = FollowerStateSubscriber(args.franka_ip, args.state_port)
    teleop_sub: TeleopFrameSubscriber | None = None
    sensor_1 = None
    sensor_2 = None
    print(f"[inference] FollowerState SUB connected to {follower_sub.address}")
    try:
        if not follower_sub.wait_for_state(float(args.connect_timeout_s)):
            raise TimeoutError(
                f"No FollowerState within {args.connect_timeout_s:.1f}s. "
                "Is `pixi run run-franka-server` running?"
            )
        if args.wait_home_before_ati:
            _wait_for_home_before_ati(
                follower_sub,
                position_threshold_rad=float(args.home_position_threshold_rad),
                velocity_threshold_rad_s=float(args.home_velocity_threshold_rad_s),
                stable_s=float(args.home_stable_s),
                print_interval_s=float(args.home_print_interval_s),
            )

        print(
            f"[inference] Initializing force_sensor_1 ATI at {force_1_settings['ip']} "
            f"({force_hz:.1f} Hz, bias samples={force_1_settings['test_times']}). "
            "Keep the sensor unloaded."
        )
        sensor_1 = _create_ati_sensor(
            force_1_settings["ip"], force_1_settings["test_times"]
        )
        print("[inference] force_sensor_1 initialized and zeroed.")
        print(
            f"[inference] Initializing force_sensor_2 ATI at {force_2_settings['ip']} "
            f"({force_hz:.1f} Hz, bias samples={force_2_settings['test_times']}). "
            "Keep the sensor unloaded."
        )
        sensor_2 = _create_ati_sensor(
            force_2_settings["ip"], force_2_settings["test_times"]
        )
        print("[inference] force_sensor_2 initialized and zeroed.")

        teleop_sub = TeleopFrameSubscriber(args.relay_ip, args.relay_port)
        print(f"[inference] TeleopFrame SUB connected to {teleop_sub.address}")
        _wait_for_teleop(teleop_sub)

        wrench_filter_1 = OnlineWrenchFilter(
            fps=force_hz,
            cutoff_hz=force_1_settings["lowpass_cutoff_hz"],
            order=force_1_settings["lowpass_order"],
        )
        wrench_filter_2 = OnlineWrenchFilter(
            fps=force_hz,
            cutoff_hz=force_2_settings["lowpass_cutoff_hz"],
            order=force_2_settings["lowpass_order"],
        )
        feature_history: deque[np.ndarray] = deque(maxlen=history)
        samples: deque[LiveSample] = deque()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        start_perf_s = time.perf_counter()
        next_sample_s = start_perf_s
        next_display_s = start_perf_s
        sample_count = 0
        last_teleop_age_s = float("nan")

        while True:
            now_perf_s = time.perf_counter()
            if now_perf_s >= next_sample_s:
                sample_wall_us = int(time.time() * 1e6)
                measurement_1 = sensor_1.get_ft_data()
                measurement_2 = sensor_2.get_ft_data()
                if measurement_1 is None:
                    raise RuntimeError("force_sensor_1 ATI returned no measurement")
                if measurement_2 is None:
                    raise RuntimeError("force_sensor_2 ATI returned no measurement")
                wrench_raw_1, stamp_s = measurement_1
                wrench_raw_2, _ = measurement_2
                wrench_filtered = wrench_filter_1.update(wrench_raw_1)
                wrench_raw_2_aligned = _apply_wrench_rotation(
                    wrench_raw_2,
                    force_2_settings["rotation_matrix"],
                )
                external_filtered = wrench_filter_2.update(wrench_raw_2_aligned)
                snapshot = teleop_sub.get_latest()
                if snapshot is None:
                    raise RuntimeError("TeleopFrame unavailable during inference")
                last_teleop_age_s = time.monotonic() - snapshot.recv_monotonic_s
                feature_history.append(_feature_from_snapshot(snapshot, input_keys))

                prediction = np.full(6, np.nan, dtype=np.float64)
                residual = np.full(6, np.nan, dtype=np.float64)
                if len(feature_history) == history:
                    prediction = _predict_wrench(model, feature_history, stats, device)
                    residual = wrench_filtered - prediction

                rel_s = float(stamp_s - start_perf_s)
                live_sample = LiveSample(
                    rel_s,
                    wrench_filtered,
                    prediction,
                    residual,
                    external_filtered,
                )
                samples.append(live_sample)
                if recording is not None:
                    recording.append(
                        sample_wall_us,
                        live_sample,
                        snapshot,
                        last_teleop_age_s,
                    )
                cutoff_s = rel_s - window_s
                while samples and samples[0].time_s < cutoff_s:
                    samples.popleft()
                sample_count += 1

                next_sample_s += sample_period_s
                if next_sample_s < now_perf_s - sample_period_s:
                    next_sample_s = now_perf_s + sample_period_s

            if now_perf_s >= next_display_s:
                now_rel_s = now_perf_s - start_perf_s
                elapsed_s = max(now_rel_s, 1e-6)
                frame = _render(
                    samples=samples,
                    now_s=now_rel_s,
                    window_s=window_s,
                    width=int(args.width),
                    height=int(args.height),
                    checkpoint_path=checkpoint_path,
                    model_type=str(model_cfg["type"]),
                    history=history,
                    sample_hz=sample_count / elapsed_s,
                    teleop_age_s=last_teleop_age_s,
                    is_recording=recording is not None,
                    recording_samples=0 if recording is None else len(recording),
                )
                if last_teleop_age_s > float(args.max_teleop_age_s):
                    _put_text(
                        frame,
                        "WARNING: stale TeleopFrame",
                        (int(args.width) - 600, 34),
                        0.55,
                        (20, 20, 220),
                        2,
                    )
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    finish_recording()
                    break
                if key == ord("r"):
                    if recording is not None:
                        print("[recording] Already recording. Press Space to stop and save.")
                    elif len(feature_history) < history:
                        print(
                            f"[recording] Model warmup incomplete: "
                            f"{len(feature_history)}/{history} samples."
                        )
                    else:
                        recording = RecordingBuffer()
                        print("[recording] Started. Press Space to stop and save.")
                if key == ord(" "):
                    if recording is None:
                        print("[recording] Not recording. Press 'r' to start.")
                    else:
                        finish_recording()
                if key == ord("z"):
                    if recording is not None:
                        print("[inference] Stop recording before re-zeroing.")
                    else:
                        print("[inference] Re-zeroing both ATI sensors. Keep them unloaded and still.")
                        sensor_1.update_bias()
                        sensor_2.update_bias()
                        wrench_filter_1.reset()
                        wrench_filter_2.reset()
                        feature_history.clear()
                        samples.clear()
                        start_perf_s = time.perf_counter()
                        next_sample_s = start_perf_s
                        next_display_s = start_perf_s
                        sample_count = 0
                        continue

                next_display_s += display_period_s
                if next_display_s < now_perf_s - display_period_s:
                    next_display_s = now_perf_s + display_period_s

            sleep_until_s = min(next_sample_s, next_display_s)
            time.sleep(max(0.0002, min(0.003, sleep_until_s - time.perf_counter())))
    except KeyboardInterrupt:
        pass
    finally:
        finish_recording()
        if sensor_1 is not None:
            sensor_1.close()
        if sensor_2 is not None:
            sensor_2.close()
        if teleop_sub is not None:
            teleop_sub.close()
        follower_sub.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
