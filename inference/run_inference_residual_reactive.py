#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import os
import select
import signal
import sys
import termios
import threading
import time
import traceback
import tty
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "factr_teleoperator" / "src", ROOT / "residual_model"]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from inference.genie_policy import GeniePolicy
from inference.ik_bridge import MuJoCoIKBridge
from inference.runtime import ObservationAdapter, RobotClient, SensorSuite, clip_joint_delta


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def resolve_path(path_value: str | Path | None, base_dir: Path) -> Path | None:
    if path_value is None:
        return None
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def now_us() -> int:
    return int(time.time() * 1e6)


def _import_h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "h5py is required for residual reactive recording. Install h5py or set recording.enabled: false."
        ) from exc
    return h5py


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for camera recording. Install cv2 or set recording.camera_output_size: null."
        ) from exc
    return cv2


def _next_episode_index(output_dir: Path, prefix: str) -> int:
    max_index = -1
    for path in output_dir.glob(f"{prefix}_*.h5"):
        remainder = path.stem[len(prefix) + 1 :] if path.stem.startswith(f"{prefix}_") else ""
        index_str = remainder.split("_", 1)[0]
        try:
            max_index = max(max_index, int(index_str))
        except ValueError:
            continue
    return max_index + 1


def _next_episode_path(output_dir: Path, prefix: str, index: int) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"{prefix}_{index:04d}_{timestamp}.h5"


def _stack_or_empty(values: list[np.ndarray], trailing_shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    if not values:
        return np.zeros((0, *trailing_shape), dtype=dtype)
    return np.stack(values, axis=0).astype(dtype, copy=False)


def _pad_chunks(chunks: list[np.ndarray], width: int) -> tuple[np.ndarray, np.ndarray]:
    if not chunks:
        return np.zeros((0, 0, width), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    lengths = np.asarray([chunk.shape[0] for chunk in chunks], dtype=np.int32)
    max_len = int(lengths.max(initial=0))
    out = np.full((len(chunks), max_len, width), np.nan, dtype=np.float32)
    for idx, chunk in enumerate(chunks):
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1, width)
        out[idx, : chunk.shape[0]] = chunk
    return out, lengths


def _parse_camera_output_size(value: Any) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"recording.camera_output_size must be [width, height] or null, got {value!r}")


def _parse_camera_names(value: Any) -> list[str]:
    if value is None:
        return ["side_1"]
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(name) for name in value]
    raise ValueError(f"recording.camera_names must be a string or list of strings, got {value!r}")


def _delete_saved_file(path: Path) -> bool:
    try:
        path.unlink()
    except FileNotFoundError:
        return True
    except OSError as exc:
        print(f"Failed to delete {path}: {exc}")
        return False
    return True


def _tail_or_pad_rows(rows: np.ndarray, target_len: int, width: int) -> np.ndarray:
    target_len = int(target_len)
    rows = np.asarray(rows, dtype=np.float32).reshape(-1, width)
    if target_len <= 0:
        return np.zeros((0, width), dtype=np.float32)
    if rows.shape[0] == 0:
        return np.zeros((target_len, width), dtype=np.float32)
    if rows.shape[0] >= target_len:
        return rows[-target_len:].astype(np.float32, copy=False)
    pad = np.repeat(rows[:1], target_len - rows.shape[0], axis=0)
    return np.concatenate([pad, rows], axis=0).astype(np.float32, copy=False)


def _slice_and_pad_rows(rows: np.ndarray, start_idx: int, target_len: int, width: int) -> np.ndarray:
    target_len = int(target_len)
    rows = np.asarray(rows, dtype=np.float32).reshape(-1, width)
    if target_len <= 0:
        return np.zeros((0, width), dtype=np.float32)
    if rows.shape[0] == 0:
        return np.zeros((target_len, width), dtype=np.float32)

    start_idx = int(start_idx)
    if start_idx >= rows.shape[0]:
        chunk = rows[-1:]
    else:
        chunk = rows[start_idx : min(start_idx + target_len, rows.shape[0])]

    if chunk.shape[0] >= target_len:
        return chunk[:target_len].astype(np.float32, copy=False)
    pad = np.repeat(chunk[-1:], target_len - chunk.shape[0], axis=0)
    return np.concatenate([chunk, pad], axis=0).astype(np.float32, copy=False)


class KeyboardController:
    def __init__(self) -> None:
        self._fd: int | None = None
        self._orig_attrs: list[Any] | None = None
        self.enabled = False

        if not sys.stdin.isatty():
            return

        try:
            self._fd = sys.stdin.fileno()
            self._orig_attrs = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            self.enabled = True
        except Exception as exc:
            print(f"Keyboard control disabled: {exc}")
            self.close()

    def poll(self) -> str:
        if not self.enabled or self._fd is None:
            return ""

        chunks: list[str] = []
        while True:
            readable, _, _ = select.select([self._fd], [], [], 0.0)
            if not readable:
                break
            data = os.read(self._fd, 32)
            if not data:
                break
            chunks.append(data.decode("utf-8", errors="ignore"))
        return "".join(chunks)

    def close(self) -> None:
        if self._fd is not None and self._orig_attrs is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._orig_attrs)
            except Exception:
                pass
        self._fd = None
        self._orig_attrs = None
        self.enabled = False


class ForceEpisodeRecorder:
    def __init__(self, sensors: Any):
        self.sensors = sensors
        self._thread: threading.Thread | None = None
        self._running = False
        self._lock = threading.Lock()
        self._last_rel_s = -1.0
        self._timestamp_us: list[int] = []
        self._relative_time_s: list[float] = []
        self._wrench_raw: list[np.ndarray] = []

    def start_episode(self) -> None:
        with self._lock:
            self._last_rel_s = -1.0
            self._timestamp_us.clear()
            self._relative_time_s.clear()
            self._wrench_raw.clear()
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="force-episode-recorder")
        self._thread.start()

    def stop_episode(self) -> dict[str, np.ndarray]:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            timestamp_us = np.asarray(self._timestamp_us, dtype=np.int64)
            relative_time_s = np.asarray(self._relative_time_s, dtype=np.float64)
            raw = (
                np.stack(self._wrench_raw, axis=0).astype(np.float32, copy=False)
                if self._wrench_raw
                else np.zeros((0, 6), dtype=np.float32)
            )
        filtered = self.sensors._filter_wrench_samples(raw) if raw.size else np.zeros((0, 6), dtype=np.float32)
        return {
            "timestamp_us": timestamp_us,
            "relative_time_s": relative_time_s,
            "wrench_raw": raw,
            "wrench_filtered": filtered,
        }

    def _poll_loop(self) -> None:
        interval_s = 1.0 / max(float(getattr(self.sensors, "force_sampling_hz", 120.0)), 1e-6)
        poll_interval_s = max(0.001, min(0.01, interval_s / 2.0))
        while self._running:
            self._poll_once()
            time.sleep(poll_interval_s)

    def _poll_once(self) -> None:
        sampler = getattr(self.sensors, "ft_sampler", None)
        if sampler is None:
            return

        data = sampler.get_data()
        new_samples: list[tuple[float, np.ndarray]] = []
        with self._lock:
            last_rel_s = self._last_rel_s
        for key, values in data.items():
            rel_s = float(key)
            if rel_s > last_rel_s:
                new_samples.append((rel_s, np.asarray(values, dtype=np.float32).reshape(6)))
        if not new_samples:
            return

        new_samples.sort(key=lambda item: item[0])
        perf_to_wall_us = time.time() * 1e6 - time.perf_counter() * 1e6
        init_time = sampler.init_time
        with self._lock:
            for rel_s, wrench in new_samples:
                if init_time is None:
                    sample_timestamp_us = now_us()
                else:
                    sample_timestamp_us = int(perf_to_wall_us + (init_time + rel_s) * 1e6)
                self._timestamp_us.append(sample_timestamp_us)
                self._relative_time_s.append(rel_s)
                self._wrench_raw.append(wrench)
                self._last_rel_s = rel_s


class CameraEpisodeRecorder:
    def __init__(
        self,
        sensors: Any,
        *,
        camera_names: list[str],
        fps: float | None = None,
        output_size: tuple[int, int] | None = (256, 192),
    ):
        self.sensors = sensors
        self.camera_names = list(camera_names)
        self.fps = None if fps is None else float(fps)
        self.output_size = output_size
        self._cv2 = _import_cv2() if output_size is not None else None
        self._thread: threading.Thread | None = None
        self._running = False
        self._lock = threading.Lock()
        self._timestamps_us: dict[str, list[int]] = {}
        self._frames: dict[str, list[np.ndarray]] = {}

    def start_episode(self) -> None:
        with self._lock:
            self._timestamps_us = {name: [] for name in self.camera_names}
            self._frames = {name: [] for name in self.camera_names}
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="camera-episode-recorder")
        self._thread.start()

    def stop_episode(self) -> dict[str, dict[str, np.ndarray]]:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        cameras: dict[str, dict[str, np.ndarray]] = {}
        with self._lock:
            for camera_name in self.camera_names:
                timestamps = np.asarray(self._timestamps_us.get(camera_name, []), dtype=np.int64)
                frame_list = self._frames.get(camera_name, [])
                if frame_list:
                    frames = np.stack(frame_list, axis=0).astype(np.uint8, copy=False)
                else:
                    frames = np.zeros((0, 0, 0, 3), dtype=np.uint8)
                cameras[camera_name] = {
                    "timestamp_us": timestamps,
                    "frames": frames,
                }
        return cameras

    def _poll_loop(self) -> None:
        if self.fps is not None:
            target_fps = self.fps
        else:
            fps_values = []
            for camera_name in self.camera_names:
                cfg = self.sensors.camera_configs.get(camera_name, {})
                fps_values.append(float(cfg.get("fps", 30.0)))
            target_fps = max(fps_values) if fps_values else 30.0
        interval_s = 1.0 / max(target_fps, 1e-6)

        while self._running:
            loop_start = time.monotonic()
            for camera_name in self.camera_names:
                self._capture_camera(camera_name)
            elapsed = time.monotonic() - loop_start
            time.sleep(max(0.0, interval_s - elapsed))

    def _capture_camera(self, camera_name: str) -> None:
        cap = self.sensors.cap.get(camera_name)
        if cap is None:
            return
        frame = cap.read()
        if frame is None:
            return

        crop_cfg = self.sensors.image_crops.get(camera_name)
        frame = self.sensors._apply_crop(frame, crop_cfg)
        if frame.ndim == 2:
            frame = np.repeat(frame[..., None], 3, axis=2)
        if frame.ndim == 3 and frame.shape[2] >= 3:
            frame = frame[..., :3][..., ::-1]
        else:
            return
        if self.output_size is not None:
            frame = self._cv2.resize(frame, self.output_size)

        frame_rgb = np.ascontiguousarray(frame, dtype=np.uint8)
        timestamp_us = now_us()
        with self._lock:
            if camera_name not in self._frames:
                return
            self._timestamps_us[camera_name].append(timestamp_us)
            self._frames[camera_name].append(frame_rgb)


class ResidualReactiveEpisodeBuffer:
    def __init__(self) -> None:
        self.policy_observation_timestamp_us: list[int] = []
        self.policy_inference_timestamp_us: list[int] = []
        self.policy_action_chunks: list[np.ndarray] = []
        self.policy_force_chunks: list[np.ndarray] = []

        self.control_timestamp_us: list[int] = []
        self.control_step_index: list[int] = []
        self.control_policy_chunk_index: list[int] = []
        self.control_policy_action_index: list[int] = []
        self.control_policy_action_pose7: list[np.ndarray] = []
        self.control_policy_force_pred: list[np.ndarray] = []
        self.control_force_feedback_actual: list[np.ndarray] = []
        self.control_force_error_actual_minus_pred: list[np.ndarray] = []
        self.control_base_q_target: list[np.ndarray] = []
        self.control_residual_delta_q: list[np.ndarray] = []
        self.control_q_cmd: list[np.ndarray] = []
        self.control_q_follower: list[np.ndarray] = []
        self.control_ee_pose: list[np.ndarray] = []
        self.control_ik_success: list[bool] = []
        self.control_position_error: list[float] = []
        self.control_rotation_error: list[float] = []
        self.control_residual_gate_raw_prob: list[float] = []
        self.control_residual_gate_filtered_prob: list[float] = []
        self.control_residual_gate_enabled: list[bool] = []

    def record_policy_chunk(
        self,
        observation_timestamp_us: int,
        inference_timestamp_us: int,
        action_chunk: np.ndarray,
        force_chunk: np.ndarray,
    ) -> int:
        chunk_index = len(self.policy_action_chunks)
        self.policy_observation_timestamp_us.append(int(observation_timestamp_us))
        self.policy_inference_timestamp_us.append(int(inference_timestamp_us))
        self.policy_action_chunks.append(np.asarray(action_chunk, dtype=np.float32).reshape(-1, 8).copy())
        self.policy_force_chunks.append(np.asarray(force_chunk, dtype=np.float32).reshape(-1, 6).copy())
        return chunk_index

    def record_control_step(
        self,
        *,
        timestamp_us: int,
        step_index: int,
        policy_chunk_index: int,
        policy_action_index: int,
        policy_action_pose7: np.ndarray,
        policy_force_pred: np.ndarray,
        force_feedback_actual: np.ndarray,
        force_error_actual_minus_pred: np.ndarray,
        base_q_target: np.ndarray,
        residual_delta_q: np.ndarray,
        q_cmd: np.ndarray,
        q_follower: np.ndarray,
        ee_pose: np.ndarray,
        ik_success: bool,
        position_error: float,
        rotation_error: float,
        residual_gate_info: Any | None,
    ) -> None:
        self.control_timestamp_us.append(int(timestamp_us))
        self.control_step_index.append(int(step_index))
        self.control_policy_chunk_index.append(int(policy_chunk_index))
        self.control_policy_action_index.append(int(policy_action_index))
        self.control_policy_action_pose7.append(np.asarray(policy_action_pose7, dtype=np.float32).reshape(8).copy())
        self.control_policy_force_pred.append(np.asarray(policy_force_pred, dtype=np.float32).reshape(6).copy())
        self.control_force_feedback_actual.append(
            np.asarray(force_feedback_actual, dtype=np.float32).reshape(6).copy()
        )
        self.control_force_error_actual_minus_pred.append(
            np.asarray(force_error_actual_minus_pred, dtype=np.float32).reshape(6).copy()
        )
        self.control_base_q_target.append(np.asarray(base_q_target, dtype=np.float32).reshape(7).copy())
        self.control_residual_delta_q.append(np.asarray(residual_delta_q, dtype=np.float32).reshape(7).copy())
        self.control_q_cmd.append(np.asarray(q_cmd, dtype=np.float32).reshape(7).copy())
        self.control_q_follower.append(np.asarray(q_follower, dtype=np.float32).reshape(7).copy())
        self.control_ee_pose.append(np.asarray(ee_pose, dtype=np.float32).reshape(4, 4).copy())
        self.control_ik_success.append(bool(ik_success))
        self.control_position_error.append(float(position_error))
        self.control_rotation_error.append(float(rotation_error))
        if residual_gate_info is None:
            self.control_residual_gate_raw_prob.append(float("nan"))
            self.control_residual_gate_filtered_prob.append(float("nan"))
            self.control_residual_gate_enabled.append(False)
        else:
            self.control_residual_gate_raw_prob.append(float(residual_gate_info.raw_prob))
            self.control_residual_gate_filtered_prob.append(float(residual_gate_info.filtered_prob))
            self.control_residual_gate_enabled.append(bool(residual_gate_info.enabled))


class ResidualReactiveH5Writer:
    def __init__(self, output_dir: Path, prefix: str, config_text: str, config_path: Path, config: dict[str, Any]):
        self.output_dir = output_dir
        self.prefix = prefix
        self.config_text = config_text
        self.config_path = config_path
        self.config = config
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.next_index = _next_episode_index(self.output_dir, self.prefix)

    def save(
        self,
        *,
        episode_idx: int,
        total_steps: int,
        episode_time_s: float,
        cameras: dict[str, dict[str, np.ndarray]],
        force_sensor: dict[str, np.ndarray],
        episode: ResidualReactiveEpisodeBuffer,
        error_message: str = "",
    ) -> Path:
        h5py = _import_h5py()
        path = _next_episode_path(self.output_dir, self.prefix, self.next_index)
        self.next_index += 1
        save_start_time = time.perf_counter()

        action_chunks, chunk_len = _pad_chunks(episode.policy_action_chunks, 8)
        force_chunks, force_chunk_len = _pad_chunks(episode.policy_force_chunks, 6)
        control_timestamp_us = np.asarray(episode.control_timestamp_us, dtype=np.int64)

        with h5py.File(path, "w") as h5:
            h5.attrs["format"] = "factr_residual_reactive_episode/v1"
            h5.attrs["saved_at_us"] = now_us()
            h5.attrs["episode_idx"] = int(episode_idx)
            h5.attrs["total_steps"] = int(total_steps)
            h5.attrs["episode_time_s"] = float(episode_time_s)
            h5.attrs["config_path"] = str(self.config_path)
            h5.attrs["task_name"] = str(self.config.get("genie", {}).get("domain_name", ""))
            h5.attrs["prompt"] = str(self.config.get("genie", {}).get("prompt", ""))
            h5.attrs["error_message"] = str(error_message)

            string_dtype = h5py.string_dtype(encoding="utf-8")
            h5.create_dataset("config_yaml", data=self.config_text, dtype=string_dtype)

            cameras_group = h5.create_group("cameras")
            for camera_name, camera_data in cameras.items():
                camera_group = cameras_group.create_group(camera_name)
                camera_group.create_dataset("timestamp_us", data=camera_data["timestamp_us"])
                frames = camera_data["frames"]
                print(f"Writing camera {camera_name}: {frames.shape}")
                camera_group.create_dataset("frames", data=frames, compression=None)

            policy_group = h5.create_group("policy")
            policy_group.create_dataset(
                "observation_timestamp_us",
                data=np.asarray(episode.policy_observation_timestamp_us, dtype=np.int64),
            )
            policy_group.create_dataset(
                "inference_timestamp_us",
                data=np.asarray(episode.policy_inference_timestamp_us, dtype=np.int64),
            )
            policy_group.create_dataset("action_chunk_pose7", data=action_chunks, compression="gzip")
            policy_group.create_dataset("force_chunk_pred", data=force_chunks, compression="gzip")
            policy_group.create_dataset("chunk_len", data=chunk_len)
            policy_group.create_dataset("force_chunk_len", data=force_chunk_len)
            policy_group.create_dataset(
                "prompt",
                data=str(self.config.get("genie", {}).get("prompt", "")),
                dtype=string_dtype,
            )

            control_group = h5.create_group("control")
            control_group.create_dataset("timestamp_us", data=control_timestamp_us)
            control_group.create_dataset("step_index", data=np.asarray(episode.control_step_index, dtype=np.int64))
            control_group.create_dataset(
                "policy_chunk_index",
                data=np.asarray(episode.control_policy_chunk_index, dtype=np.int64),
            )
            control_group.create_dataset(
                "policy_action_index",
                data=np.asarray(episode.control_policy_action_index, dtype=np.int64),
            )
            control_group.create_dataset(
                "policy_action_pose7",
                data=_stack_or_empty(episode.control_policy_action_pose7, (8,), np.float32),
                compression="gzip",
            )
            control_policy_force_pred = _stack_or_empty(episode.control_policy_force_pred, (6,), np.float32)
            control_group.create_dataset(
                "policy_force_pred",
                data=control_policy_force_pred,
                compression="gzip",
            )
            control_group.create_dataset(
                "force_feedback_pred",
                data=control_policy_force_pred,
                compression="gzip",
            )
            control_group.create_dataset(
                "force_feedback_actual",
                data=_stack_or_empty(episode.control_force_feedback_actual, (6,), np.float32),
                compression="gzip",
            )
            control_group.create_dataset(
                "force_error_actual_minus_pred",
                data=_stack_or_empty(episode.control_force_error_actual_minus_pred, (6,), np.float32),
                compression="gzip",
            )
            control_group.create_dataset(
                "base_q_target",
                data=_stack_or_empty(episode.control_base_q_target, (7,), np.float32),
                compression="gzip",
            )
            control_group.create_dataset(
                "residual_delta_q",
                data=_stack_or_empty(episode.control_residual_delta_q, (7,), np.float32),
                compression="gzip",
            )
            control_group.create_dataset(
                "q_cmd",
                data=_stack_or_empty(episode.control_q_cmd, (7,), np.float32),
                compression="gzip",
            )
            control_group.create_dataset(
                "q_follower",
                data=_stack_or_empty(episode.control_q_follower, (7,), np.float32),
                compression="gzip",
            )
            control_group.create_dataset(
                "ee_pose",
                data=_stack_or_empty(episode.control_ee_pose, (4, 4), np.float32),
                compression="gzip",
            )
            control_group.create_dataset("ik_success", data=np.asarray(episode.control_ik_success, dtype=np.bool_))
            control_group.create_dataset(
                "position_error",
                data=np.asarray(episode.control_position_error, dtype=np.float32),
            )
            control_group.create_dataset(
                "rotation_error",
                data=np.asarray(episode.control_rotation_error, dtype=np.float32),
            )
            control_group.create_dataset(
                "residual_gate_raw_prob",
                data=np.asarray(episode.control_residual_gate_raw_prob, dtype=np.float32),
            )
            control_group.create_dataset(
                "residual_gate_filtered_prob",
                data=np.asarray(episode.control_residual_gate_filtered_prob, dtype=np.float32),
            )
            control_group.create_dataset(
                "residual_gate_enabled",
                data=np.asarray(episode.control_residual_gate_enabled, dtype=np.bool_),
            )

            force_group = h5.create_group("force_sensor")
            force_group.create_dataset("timestamp_us", data=force_sensor["timestamp_us"])
            force_group.create_dataset("relative_time_s", data=force_sensor["relative_time_s"])
            force_group.create_dataset("wrench_raw", data=force_sensor["wrench_raw"], compression="gzip")
            force_group.create_dataset("wrench_filtered", data=force_sensor["wrench_filtered"], compression="gzip")

        elapsed = time.perf_counter() - save_start_time
        print(f"Finished writing residual reactive recording {path} in {elapsed:.1f}s")
        return path


class ResidualCorrectionModel:
    def __init__(
        self,
        *,
        config_path: Path,
        checkpoint_path: Path,
        device_cfg: str,
        normalize_eps: float | None = None,
        horizon_override: int | None = None,
        force_history_len_override: int | None = None,
        past_force_error_len_override: int | None = None,
    ) -> None:
        try:
            import torch
            from residual_model.models import build_model
            from residual_model.normalizer import SampleNormalizer
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Residual reactive inference requires torch and residual_model dependencies in the active Python "
                "environment. Run this script with /home/hanyu/Code/factr_ws/.venv/bin/python."
            ) from exc

        self.torch = torch
        self.config_path = Path(config_path).expanduser().resolve()
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not self.config_path.exists():
            raise FileNotFoundError(self.config_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(self.checkpoint_path)

        cfg = load_yaml(self.config_path)
        self.config = cfg
        self.config_dir = self.config_path.parent
        data_cfg = cfg.get("data", {})
        model_cfg = cfg.get("model", {})
        if not model_cfg:
            raise ValueError(f"Residual config missing model section: {self.config_path}")

        stats_path = resolve_path(data_cfg.get("stats_json"), self.config_dir)
        if stats_path is None:
            raise ValueError(f"Residual config missing data.stats_json: {self.config_path}")
        self.stats_path = stats_path
        eps = float(normalize_eps if normalize_eps is not None else data_cfg.get("normalize_eps", 1e-6))
        self.normalizer = SampleNormalizer.from_json(self.stats_path, eps=eps)

        stats = getattr(self.normalizer, "stats", {})
        sample_stats = stats.get("samples", {})
        force_history_stats = sample_stats.get("force_history_wrench_filtered", {})
        force_history_broadcast = force_history_stats.get("broadcast_shape") or []

        self.horizon = int(horizon_override or stats.get("horizon") or 6)
        self.force_history_len = int(
            force_history_len_override
            or (force_history_broadcast[0] if len(force_history_broadcast) == 2 else 0)
            or int(model_cfg.get("ft_encoder", {}).get("input_dim", 360)) // 6
        )
        self.past_force_error_len = int(past_force_error_len_override or (3 * int(stats.get("t0", 3))) or 9)
        self.state_dim = 7
        self.force_dim = 6
        self.q_dim = 7

        self.other_input_dim = (
            self.horizon * self.force_dim
            + self.horizon * self.q_dim
            + self.past_force_error_len * self.force_dim
            + self.state_dim
        )
        self.output_dim = self.horizon * self.q_dim

        if device_cfg == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_cfg)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Residual config requested {self.device}, but torch.cuda.is_available() is false")

        self.model = build_model(model_cfg, other_input_dim=self.other_input_dim, output_dim=self.output_dim)
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def predict_delta_q(
        self,
        *,
        force_history: np.ndarray,
        future_ref_force: np.ndarray,
        future_base_action: np.ndarray,
        past_force_error: np.ndarray,
        state: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        force_history = np.asarray(force_history, dtype=np.float32).reshape(
            self.force_history_len,
            self.force_dim,
        )
        future_ref_force = np.asarray(future_ref_force, dtype=np.float32).reshape(self.horizon, self.force_dim)
        future_base_action = np.asarray(future_base_action, dtype=np.float32).reshape(self.horizon, self.q_dim)
        past_force_error = np.asarray(past_force_error, dtype=np.float32).reshape(
            self.past_force_error_len,
            self.force_dim,
        )
        state = np.asarray(state, dtype=np.float32).reshape(self.state_dim)

        force_history_n = self.normalizer.normalize("force_history_wrench_filtered", force_history)
        other_parts = [
            self.normalizer.normalize("future_ref_force", future_ref_force).reshape(-1),
            self.normalizer.normalize("future_base_action", future_base_action).reshape(-1),
            self.normalizer.normalize("past_force_error", past_force_error).reshape(-1),
            self.normalizer.normalize("state", state).reshape(-1),
        ]
        other_input = np.concatenate(other_parts, axis=0).astype(np.float32, copy=False)
        if other_input.shape[0] != self.other_input_dim:
            raise ValueError(f"Residual other_input dim mismatch: {other_input.shape[0]} vs {self.other_input_dim}")

        torch = self.torch
        force_tensor = torch.from_numpy(force_history_n[None]).to(self.device)
        other_tensor = torch.from_numpy(other_input[None]).to(self.device)
        with torch.inference_mode():
            outputs = self.model(force_tensor, other_tensor)
            if isinstance(outputs, dict):
                delta_n_tensor = outputs["delta"]
                gate_prob = float(torch.sigmoid(outputs["gate_logit"]).detach().cpu().reshape(-1)[0])
            else:
                delta_n_tensor = outputs
                gate_prob = 1.0
            pred_n = delta_n_tensor.detach().cpu().numpy().reshape(self.horizon, self.q_dim)
        delta_q = self.normalizer.unnormalize("delta_action_label", pred_n).astype(np.float32, copy=False)
        return delta_q, gate_prob


@dataclass
class FutureQChunk:
    q_targets: np.ndarray
    ik_success: np.ndarray
    position_error: np.ndarray
    rotation_error: np.ndarray


@dataclass
class ResidualGateInfo:
    raw_prob: float
    filtered_prob: float
    enabled: bool
    gate_value: float


class GenieResidualReactiveInferenceRunner:
    def __init__(self, config: dict[str, Any], config_path: str | Path):
        self.config = config
        self.config_path = Path(config_path).resolve()
        self.config_dir = self.config_path.parent

        self.franka_cfg = config.get("franka", {})
        self.genie_cfg = config.get("genie", {})
        self.inference_cfg = config.get("inference", {})
        self.robot_cfg = config.get("robot", {})
        self.ik_cfg = config.get("ik", {})
        self.sensors_cfg = config.get("sensors", {})
        self.force_compare_cfg = config.get("force_compare", {})
        self.residual_cfg = config.get("residual", {})
        self.recording_cfg = config.get("recording", {})

        self.max_steps = int(self.inference_cfg.get("max_steps", 500))
        self.num_episodes = int(self.inference_cfg.get("num_episodes", 1))
        self.control_hz = float(self.inference_cfg.get("control_hz", self.franka_cfg.get("hz", 10)))
        self.action_execution_mode = str(self.inference_cfg.get("action_execution_mode", "full"))
        self.action_execution_steps = int(self.inference_cfg.get("action_execution_steps", 3))
        self.use_ft_data = bool(self.inference_cfg.get("use_ft_data", True))
        max_joint_delta = self.inference_cfg.get("max_joint_delta", 0.08)
        self.max_joint_delta = None if max_joint_delta is None else float(max_joint_delta)
        self.reset_before_start = bool(self.franka_cfg.get("reset_before_start", True))
        self.reset_duration_s = float(self.robot_cfg.get("reset_duration_s", 3.0))
        self.warmup_seconds = float(self.robot_cfg.get("warmup_seconds", 0.5))
        self.camera_order = list(self.genie_cfg.get("camera_order", ["wrist", "side_1", "side_2"]))
        self.action_dim = int(self.genie_cfg.get("action_dim", 8))
        if self.action_dim < 8:
            raise ValueError(f"Expected Genie action_dim >= 8, got {self.action_dim}")
        if self.action_execution_mode == "ensemble":
            raise ValueError("Residual reactive inference does not support action_execution_mode=ensemble")

        self.force_response_key = str(self.force_compare_cfg.get("response_force_key", "force"))
        self.feedback_reduce = str(self.force_compare_cfg.get("feedback_reduce", "mean")).lower()
        self.reactive_step = max(
            1,
            int(self.force_compare_cfg.get("reactive_step", self.residual_cfg.get("execution_steps", 3))),
        )
        self.reactive_force_error_ema_alpha = float(
            self.force_compare_cfg.get("reactive_force_error_ema_alpha", 0.2)
        )
        if not 0.0 < self.reactive_force_error_ema_alpha <= 1.0:
            raise ValueError("force_compare.reactive_force_error_ema_alpha must be in the range (0, 1]")
        self.reactive_force_error_threshold_n = abs(
            float(self.force_compare_cfg.get("reactive_force_error_threshold_n", 0.5))
        )
        self.reactive_actual_fz_threshold_n = abs(
            float(self.force_compare_cfg.get("reactive_actual_fz_threshold_n", 1.0))
        )
        self.force_samples_per_step = max(
            1,
            int(round(float(self.sensors_cfg.get("force_sampling_hz", 120.0)) / max(self.control_hz, 1e-6))),
        )

        self.recording_enabled = bool(self.recording_cfg.get("enabled", True))
        self.recording_camera_names = _parse_camera_names(self.recording_cfg.get("camera_names", ["side_1"]))
        self.camera_recording_fps = self.recording_cfg.get("camera_fps")
        self.camera_output_size = _parse_camera_output_size(
            self.recording_cfg.get("camera_output_size", [256, 192])
        )
        self.h5_writer: ResidualReactiveH5Writer | None = None
        if self.recording_enabled:
            domain_name = str(self.genie_cfg.get("domain_name") or self.config_path.stem)
            output_default = ROOT / "inference" / "recordings" / domain_name
            output_dir = resolve_path(self.recording_cfg.get("output_dir", output_default), self.config_dir)
            if output_dir is None:
                raise ValueError("recording.output_dir could not be resolved")
            config_text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
            self.h5_writer = ResidualReactiveH5Writer(
                output_dir=output_dir,
                prefix=str(self.recording_cfg.get("prefix", "residual_reactive")),
                config_text=config_text,
                config_path=self.config_path,
                config=config,
            )

        self.residual_enabled = bool(self.residual_cfg.get("enabled", True))
        self.residual_model: ResidualCorrectionModel | None = None
        self.residual_delta_clip_rad = abs(float(self.residual_cfg.get("delta_clip_rad", 0.08)))
        self.residual_apply_scale = float(self.residual_cfg.get("apply_scale", 1.0))
        self.residual_gate_cfg = self.residual_cfg.get("gate", {})
        self.residual_gate_low_pass_alpha = float(self.residual_gate_cfg.get("low_pass_alpha", 0.2))
        if not 0.0 < self.residual_gate_low_pass_alpha <= 1.0:
            raise ValueError("residual.gate.low_pass_alpha must be in the range (0, 1]")
        self.residual_gate_enable_threshold = float(self.residual_gate_cfg.get("enable_threshold", 0.7))
        self.residual_gate_disable_threshold = float(self.residual_gate_cfg.get("disable_threshold", 0.3))
        if self.residual_gate_disable_threshold >= self.residual_gate_enable_threshold:
            raise ValueError("residual.gate.disable_threshold must be smaller than enable_threshold")
        self.residual_gate_mode = str(self.residual_gate_cfg.get("mode", "binary")).lower()
        if self.residual_gate_mode != "binary":
            raise ValueError("Only residual.gate.mode=binary is supported in this first implementation")
        if self.residual_enabled:
            residual_config_path = resolve_path(self.residual_cfg.get("config_path"), self.config_dir)
            residual_checkpoint_path = resolve_path(self.residual_cfg.get("checkpoint_path"), self.config_dir)
            if residual_config_path is None:
                raise ValueError("residual.config_path is required when residual.enabled is true")
            if residual_checkpoint_path is None:
                raise ValueError("residual.checkpoint_path is required when residual.enabled is true")
            self.residual_model = ResidualCorrectionModel(
                config_path=residual_config_path,
                checkpoint_path=residual_checkpoint_path,
                device_cfg=str(self.residual_cfg.get("device", "auto")),
                normalize_eps=(
                    float(self.residual_cfg["normalize_eps"]) if "normalize_eps" in self.residual_cfg else None
                ),
                horizon_override=(
                    int(self.residual_cfg["horizon"]) if "horizon" in self.residual_cfg else None
                ),
                force_history_len_override=(
                    int(self.residual_cfg["force_history_len"])
                    if "force_history_len" in self.residual_cfg
                    else None
                ),
                past_force_error_len_override=(
                    int(self.residual_cfg["past_force_error_len"])
                    if "past_force_error_len" in self.residual_cfg
                    else None
                ),
            )
            if self.reactive_step > self.residual_model.horizon:
                raise ValueError(
                    f"force_compare.reactive_step={self.reactive_step} exceeds residual horizon "
                    f"{self.residual_model.horizon}"
                )

        self.stop_requested = False
        self.end_episode_requested = False
        self.last_q_target: np.ndarray | None = None
        self._reactive_fz_error_ema: float | None = None
        self._residual_gate_prob_lpf: float | None = None
        self._residual_gate_enabled = False
        self._past_force_error_rows: list[np.ndarray] = []
        self.keyboard = KeyboardController()

        teleop_config_default = ROOT / "factr_teleoperator" / "src" / "factr_teleop" / "configs" / "franka_real.yaml"
        teleop_config_path = resolve_path(self.robot_cfg.get("teleop_config_path", teleop_config_default), self.config_dir)
        if teleop_config_path is None:
            raise ValueError("robot.teleop_config_path is required")

        xml_default = ROOT / "factr_teleoperator" / "franka_fr3" / "fr3_with_hand.xml"
        xml_path = resolve_path(self.ik_cfg.get("xml_path", xml_default), self.config_dir)
        if xml_path is None:
            raise ValueError("ik.xml_path is required")

        self.sensors = SensorSuite(
            camera_order=self.camera_order,
            camera_configs=self.sensors_cfg.get("realsense_cameras"),
            ati_config=self.sensors_cfg.get("ati_config"),
            image_crops=self.sensors_cfg.get("image_crop"),
            force_sampling_hz=float(self.sensors_cfg.get("force_sampling_hz", 120.0)),
            force_cutoff_hz=float(self.sensors_cfg.get("force_cutoff_hz", 10.0)),
            force_lowpass_order=int(self.sensors_cfg.get("force_lowpass_order", 2)),
            force_chunk_size=int(self.sensors_cfg.get("force_chunk_size", 60)),
            display_image=bool(self.sensors_cfg.get("display_image", False)),
        )
        self.robot = RobotClient(
            teleop_config_path=teleop_config_path,
            control_hz=self.control_hz,
            reset_joint_positions=self.robot_cfg.get("reset_joint_positions"),
            disconnect_timeout_s=float(self.robot_cfg.get("disconnect_timeout_s", 1.0)),
            initial_gripper_state=float(self.robot_cfg.get("initial_gripper_state", 0.0)),
            open_threshold=float(self.robot_cfg.get("open_threshold", 0.6)),
            close_threshold=float(self.robot_cfg.get("close_threshold", 0.4)),
            open_if_above_threshold=bool(self.robot_cfg.get("open_if_above_threshold", True)),
        )
        self.robot.wait_for_state(timeout_s=float(self.robot_cfg.get("wait_for_state_timeout_s", 10.0)))
        self.adapter = ObservationAdapter()
        self.ik = MuJoCoIKBridge(
            xml_path=str(xml_path),
            frame_type=self.ik_cfg.get("frame_type", "body"),
            frame_name=self.ik_cfg.get("frame_name", "hand"),
            keyframe=self.ik_cfg.get("keyframe"),
            joint_names=self.ik_cfg.get("joint_names"),
            max_iters=int(self.ik_cfg.get("max_iters", 80)),
            damping=float(self.ik_cfg.get("damping", 0.03)),
            step_size=float(self.ik_cfg.get("step_size", 0.7)),
            position_tolerance=float(self.ik_cfg.get("position_tolerance", 0.003)),
            rotation_tolerance=float(self.ik_cfg.get("rotation_tolerance", 0.08)),
            position_weight=float(self.ik_cfg.get("position_weight", 1.0)),
            rotation_weight=float(self.ik_cfg.get("rotation_weight", 0.35)),
        )
        self.policy = GeniePolicy(config, config_base_dir=self.config_dir)

    def request_stop(self) -> None:
        self.stop_requested = True

    def request_next_episode(self) -> None:
        self.end_episode_requested = True

    def _poll_keyboard(self) -> None:
        if not self.keyboard.enabled:
            return

        for ch in self.keyboard.poll():
            key = ch.lower()
            if key == "n":
                if not self.end_episode_requested:
                    print("Keyboard: ending current episode after current window.")
                self.request_next_episode()
            elif key == "q":
                if not self.stop_requested:
                    print("Keyboard: stopping after current window.")
                self.request_stop()

    def _confirm_keep_saved_episode(self, path: Path) -> bool:
        prompt = f"Keep saved episode {path}? [y/n]: "

        keyboard = getattr(self, "keyboard", None)
        if keyboard is not None and getattr(keyboard, "enabled", False):
            keyboard.poll()
            print(prompt, end="", flush=True)
            while True:
                for ch in keyboard.poll():
                    key = ch.lower()
                    if key == "y":
                        print("y")
                        return True
                    if key == "n":
                        print("n")
                        return False
                time.sleep(0.05)

        if sys.stdin.isatty():
            while True:
                answer = input(prompt).strip().lower()
                if answer in {"y", "yes"}:
                    return True
                if answer in {"n", "no"}:
                    return False
                print("Please answer y or n.")

        print(f"No interactive terminal available; keeping saved episode {path}")
        return True

    def _build_policy_observation(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        robot_obs = self.robot.get_observation()
        images = self.sensors.get_images()
        state = self.adapter.build_state(robot_obs)
        genie_obs = self.policy.prepare_observation(state=state, images=images)
        if self.use_ft_data:
            genie_obs["ee_ft"] = self.sensors.get_wrench_filtered_chunk()
        return robot_obs.q.copy(), genie_obs

    def _normalize_action_chunk(self, actions: np.ndarray) -> np.ndarray:
        actions = np.array(actions, dtype=np.float32, copy=True)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[1] < 8:
            raise ValueError(f"Expected Genie action chunk dim >= 8, got {actions.shape}")
        if actions.shape[1] > 8:
            actions = actions[:, :8].copy()
        return actions

    def _normalize_predicted_force_chunk(self, response: dict[str, Any], expected_steps: int) -> np.ndarray:
        if self.force_response_key not in response:
            available = ", ".join(sorted(response.keys()))
            raise KeyError(f"Policy response missing force key {self.force_response_key!r}. Available keys: {available}")

        predicted_force = np.asarray(response[self.force_response_key], dtype=np.float32)
        if predicted_force.ndim == 1:
            if predicted_force.size == 6:
                predicted_force = predicted_force[None, :]
            elif predicted_force.size % 6 == 0:
                predicted_force = predicted_force.reshape(-1, 6)
            else:
                raise ValueError(f"Expected predicted force to be reshapeable to [N, 6], got {predicted_force.shape}")
        if predicted_force.ndim != 2 or predicted_force.shape[1] != 6:
            raise ValueError(f"Expected predicted force chunk to have shape [N, 6], got {predicted_force.shape}")
        if predicted_force.shape[0] > expected_steps:
            predicted_force = predicted_force[:expected_steps]
        if predicted_force.shape[0] != expected_steps:
            raise ValueError(f"Expected predicted force chunk to have {expected_steps} steps, got {predicted_force.shape[0]}")
        return predicted_force.astype(np.float32, copy=False)

    def _resample_feedback_force_history(self, history: np.ndarray, target_steps: int) -> np.ndarray:
        if target_steps <= 0:
            return np.zeros((0, 6), dtype=np.float32)

        history = np.asarray(history, dtype=np.float32).reshape(-1, 6)
        if history.size == 0:
            return np.zeros((target_steps, 6), dtype=np.float32)
        if history.shape[0] == 1:
            return np.repeat(history, target_steps, axis=0).astype(np.float32, copy=False)

        edges = np.linspace(0, history.shape[0], target_steps + 1)
        reduced: list[np.ndarray] = []
        for idx in range(target_steps):
            start = int(np.floor(edges[idx]))
            end = int(np.floor(edges[idx + 1]))
            end = min(max(end, start + 1), history.shape[0])
            start = min(start, history.shape[0] - 1)
            segment = history[start:end]

            if segment.size == 0:
                sample = history[min(start, history.shape[0] - 1)]
            elif self.feedback_reduce == "last":
                sample = segment[-1]
            elif self.feedback_reduce == "median":
                sample = np.median(segment, axis=0)
            else:
                sample = segment.mean(axis=0)

            reduced.append(np.asarray(sample, dtype=np.float32).reshape(6))

        return np.stack(reduced, axis=0).astype(np.float32, copy=False)

    def _solve_future_q_chunk(self, action_chunk: np.ndarray, start_idx: int, horizon: int) -> FutureQChunk:
        action_chunk = np.asarray(action_chunk, dtype=np.float32).reshape(-1, 8)
        horizon = int(horizon)
        robot_obs = self.robot.get_observation()
        q_seed = robot_obs.q.copy() if self.last_q_target is None else self.last_q_target.copy()
        q_reference = robot_obs.q.copy()

        q_targets: list[np.ndarray] = []
        ik_success: list[bool] = []
        position_error: list[float] = []
        rotation_error: list[float] = []
        valid_count = max(0, min(horizon, action_chunk.shape[0] - int(start_idx)))

        for offset in range(valid_count):
            target_pose7 = action_chunk[int(start_idx) + offset, :7]
            ik_result = self.ik.solve(target_pose7, q_seed)
            if ik_result.success:
                q_target = ik_result.q_target
            else:
                q_target = q_reference.copy()
            q_target = clip_joint_delta(q_target, q_reference, self.max_joint_delta)
            q_targets.append(q_target.astype(np.float32, copy=False))
            ik_success.append(bool(ik_result.success))
            position_error.append(float(ik_result.position_error))
            rotation_error.append(float(ik_result.rotation_error))
            q_seed = q_target.astype(np.float32, copy=False)
            q_reference = q_target.astype(np.float32, copy=False)

        if not q_targets:
            q_targets.append(q_reference.astype(np.float32, copy=False))
            ik_success.append(False)
            position_error.append(float("nan"))
            rotation_error.append(float("nan"))

        while len(q_targets) < horizon:
            q_targets.append(q_targets[-1].copy())
            ik_success.append(ik_success[-1])
            position_error.append(position_error[-1])
            rotation_error.append(rotation_error[-1])

        return FutureQChunk(
            q_targets=np.stack(q_targets, axis=0).astype(np.float32, copy=False),
            ik_success=np.asarray(ik_success, dtype=np.bool_),
            position_error=np.asarray(position_error, dtype=np.float32),
            rotation_error=np.asarray(rotation_error, dtype=np.float32),
        )

    def _execute_joint_target(
        self,
        *,
        base_q_target: np.ndarray,
        residual_delta_q: np.ndarray,
        action: np.ndarray,
    ) -> tuple[np.ndarray, Any]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        target_gripper = float(action[7])
        robot_obs = self.robot.get_observation()
        q_cmd = np.asarray(base_q_target, dtype=np.float32).reshape(7) + np.asarray(
            residual_delta_q,
            dtype=np.float32,
        ).reshape(7)
        q_cmd = clip_joint_delta(q_cmd, robot_obs.q, self.max_joint_delta)
        self.robot.send_joint_command(q_cmd)
        self.robot.update_gripper_state(target_gripper)
        self.last_q_target = q_cmd.astype(np.float32, copy=False)

        sleep_s = max(0.0, 1.0 / self.control_hz - 0.004)
        time.sleep(sleep_s)
        return q_cmd.astype(np.float32, copy=False), robot_obs

    def _reset_robot_if_needed(self) -> None:
        if not self.reset_before_start:
            return
        q_reset = self.robot.get_default_reset_joint_positions()
        if q_reset is None:
            print("Reset skipped: no robot.reset_joint_positions or initial_match_joint_pos configured")
            return
        print("Moving robot to reset joint positions...")
        self.robot.move_to_joint_positions(q_reset, duration_s=self.reset_duration_s)

    def _update_force_error_history(self, force_error_chunk_actual_minus_ref: np.ndarray) -> None:
        force_error_chunk_actual_minus_ref = np.asarray(force_error_chunk_actual_minus_ref, dtype=np.float32).reshape(-1, 6)
        for row in force_error_chunk_actual_minus_ref:
            self._past_force_error_rows.append(row.astype(np.float32, copy=True))
        max_rows = 512
        if len(self._past_force_error_rows) > max_rows:
            self._past_force_error_rows = self._past_force_error_rows[-max_rows:]

    def _past_force_error_for_residual(self) -> np.ndarray:
        if self.residual_model is None:
            return np.zeros((0, 6), dtype=np.float32)
        if not self._past_force_error_rows:
            return np.zeros((self.residual_model.past_force_error_len, 6), dtype=np.float32)
        rows = np.stack(self._past_force_error_rows, axis=0).astype(np.float32, copy=False)
        return _tail_or_pad_rows(rows, self.residual_model.past_force_error_len, 6)

    def _force_history_for_residual(self) -> np.ndarray:
        if self.residual_model is None:
            return np.zeros((0, 6), dtype=np.float32)
        history = self.sensors.get_wrench_filtered_history()
        return _tail_or_pad_rows(history, self.residual_model.force_history_len, 6)

    def _update_force_error_metrics(
        self,
        *,
        force_error_actual_minus_ref: np.ndarray,
        feedback_force_chunk: np.ndarray,
    ) -> tuple[float, float]:
        force_error_actual_minus_ref = np.asarray(force_error_actual_minus_ref, dtype=np.float32).reshape(-1, 6)
        feedback_force_chunk = np.asarray(feedback_force_chunk, dtype=np.float32).reshape(-1, 6)
        if force_error_actual_minus_ref.size == 0 or feedback_force_chunk.size == 0:
            return float("nan"), float("nan")

        force_error_fz = float(force_error_actual_minus_ref[-1, 2])
        actual_fz = float(feedback_force_chunk[-1, 2])
        if self._reactive_fz_error_ema is None:
            self._reactive_fz_error_ema = force_error_fz
        else:
            alpha = self.reactive_force_error_ema_alpha
            self._reactive_fz_error_ema = alpha * force_error_fz + (1.0 - alpha) * self._reactive_fz_error_ema

        return float(self._reactive_fz_error_ema), actual_fz

    def _update_residual_gate(self, raw_prob: float) -> ResidualGateInfo:
        raw_prob = float(np.clip(raw_prob, 0.0, 1.0))
        if self._residual_gate_prob_lpf is None:
            self._residual_gate_prob_lpf = raw_prob
        else:
            alpha = self.residual_gate_low_pass_alpha
            self._residual_gate_prob_lpf = alpha * raw_prob + (1.0 - alpha) * self._residual_gate_prob_lpf

        if self._residual_gate_prob_lpf > self.residual_gate_enable_threshold:
            self._residual_gate_enabled = True
        elif self._residual_gate_prob_lpf < self.residual_gate_disable_threshold:
            self._residual_gate_enabled = False

        gate_value = 1.0 if self._residual_gate_enabled else 0.0
        return ResidualGateInfo(
            raw_prob=raw_prob,
            filtered_prob=float(self._residual_gate_prob_lpf),
            enabled=bool(self._residual_gate_enabled),
            gate_value=gate_value,
        )

    def _predict_residual_for_future(
        self,
        *,
        action_chunk: np.ndarray,
        predicted_force_chunk: np.ndarray,
        start_idx: int,
    ) -> tuple[FutureQChunk, np.ndarray, ResidualGateInfo]:
        if self.residual_model is None:
            raise RuntimeError("Residual model is not enabled")

        future_q = self._solve_future_q_chunk(action_chunk, start_idx, self.residual_model.horizon)
        future_ref_force = _slice_and_pad_rows(
            predicted_force_chunk,
            start_idx=start_idx,
            target_len=self.residual_model.horizon,
            width=6,
        )
        force_history = self._force_history_for_residual()
        past_force_error = self._past_force_error_for_residual()
        state = self.robot.get_observation().q.astype(np.float32, copy=False)

        delta_q, gate_prob = self.residual_model.predict_delta_q(
            force_history=force_history,
            future_ref_force=future_ref_force,
            future_base_action=future_q.q_targets,
            past_force_error=past_force_error,
            state=state,
        )
        delta_q *= self.residual_apply_scale
        if self.residual_delta_clip_rad > 0.0:
            delta_q = np.clip(delta_q, -self.residual_delta_clip_rad, self.residual_delta_clip_rad)
        gate_info = self._update_residual_gate(gate_prob)
        delta_q = delta_q * gate_info.gate_value
        return future_q, delta_q.astype(np.float32, copy=False), gate_info

    def run_episode(self, episode_idx: int) -> dict[str, Any]:
        print("\n" + "=" * 50)
        print(f"Residual Reactive Episode {episode_idx + 1}")
        print("=" * 50)

        self._reset_robot_if_needed()
        self.robot.warmup_current_state(duration_s=self.warmup_seconds)
        self.sensors.clear_ft_buffer()
        self.policy.reset()
        self.last_q_target = None
        self._reactive_fz_error_ema = None
        self._residual_gate_prob_lpf = None
        self._residual_gate_enabled = False
        self._past_force_error_rows.clear()
        self.end_episode_requested = False

        step = 0
        ik_failures = 0
        residual_calls = 0
        residual_triggered = 0
        position_errors: list[float] = []
        rotation_errors: list[float] = []
        force_error_chunks: list[np.ndarray] = []
        residual_norms: list[float] = []
        residual_gate_probs: list[float] = []
        residual_gate_filtered_probs: list[float] = []
        residual_gate_enabled_calls = 0
        episode_start_time = time.perf_counter()
        episode = ResidualReactiveEpisodeBuffer()
        force_recorder: ForceEpisodeRecorder | None = None
        camera_recorder: CameraEpisodeRecorder | None = None
        saved_recording_path: Path | None = None
        error_message = ""

        if self.recording_enabled and self.h5_writer is not None:
            force_recorder = ForceEpisodeRecorder(self.sensors)
            camera_recorder = CameraEpisodeRecorder(
                self.sensors,
                camera_names=self.recording_camera_names,
                fps=self.camera_recording_fps,
                output_size=self.camera_output_size,
            )
            force_recorder.start_episode()
            camera_recorder.start_episode()

        try:
            while step < self.max_steps and not self.stop_requested and not self.end_episode_requested:
                self._poll_keyboard()
                if self.stop_requested or self.end_episode_requested:
                    break

                if not self.robot.is_connected():
                    raise RuntimeError("Lost connection to franka_server")

                _, genie_obs = self._build_policy_observation()
                observation_timestamp_us = now_us()
                response = self.policy.infer_with_response(genie_obs, self.use_ft_data)
                action_chunk = self._normalize_action_chunk(response["actions"])
                predicted_force_chunk = self._normalize_predicted_force_chunk(response, action_chunk.shape[0])
                inference_timestamp_us = now_us()
                policy_chunk_index = episode.record_policy_chunk(
                    observation_timestamp_us=observation_timestamp_us,
                    inference_timestamp_us=inference_timestamp_us,
                    action_chunk=action_chunk,
                    force_chunk=predicted_force_chunk,
                )

                if self.action_execution_mode == "full":
                    num_actions = action_chunk.shape[0]
                elif self.action_execution_mode == "partial":
                    num_actions = min(self.action_execution_steps, action_chunk.shape[0])
                else:
                    raise ValueError(f"Unknown action_execution_mode: {self.action_execution_mode}")

                action_idx = 0
                executed_steps = 0
                pending_start_idx: int | None = None
                pending_future_q: FutureQChunk | None = None
                pending_delta_q: np.ndarray | None = None
                pending_gate_info: ResidualGateInfo | None = None
                last_force_info: tuple[float, float] = (float("nan"), float("nan"))
                last_gate_info: ResidualGateInfo | None = None

                while action_idx < num_actions:
                    self._poll_keyboard()
                    if self.stop_requested or self.end_episode_requested or step >= self.max_steps:
                        break

                    window_len = min(self.reactive_step, num_actions - action_idx, self.max_steps - step)
                    if window_len <= 0:
                        break

                    if (
                        pending_start_idx == action_idx
                        and pending_future_q is not None
                        and pending_delta_q is not None
                    ):
                        future_q = pending_future_q
                        residual_delta_window = pending_delta_q[:window_len]
                        current_gate_info = pending_gate_info
                    else:
                        future_q = self._solve_future_q_chunk(action_chunk, action_idx, window_len)
                        residual_delta_window = np.zeros((window_len, 7), dtype=np.float32)
                        current_gate_info = None

                    window_executed_steps = 0
                    window_records: list[dict[str, Any]] = []
                    for offset in range(window_len):
                        self._poll_keyboard()
                        if self.stop_requested or self.end_episode_requested or step >= self.max_steps:
                            break

                        action = action_chunk[action_idx + offset]
                        command_timestamp_us = now_us()
                        q_cmd, robot_obs = self._execute_joint_target(
                            base_q_target=future_q.q_targets[offset],
                            residual_delta_q=residual_delta_window[offset],
                            action=action,
                        )

                        ik_success = bool(future_q.ik_success[offset])
                        position_error = float(future_q.position_error[offset])
                        rotation_error = float(future_q.rotation_error[offset])
                        window_records.append(
                            {
                                "timestamp_us": command_timestamp_us,
                                "step_index": step,
                                "policy_action_index": action_idx + offset,
                                "policy_action_pose7": action.copy(),
                                "policy_force_pred": predicted_force_chunk[
                                    min(action_idx + offset, predicted_force_chunk.shape[0] - 1)
                                ].copy(),
                                "base_q_target": future_q.q_targets[offset].copy(),
                                "residual_delta_q": residual_delta_window[offset].copy(),
                                "q_cmd": q_cmd.copy(),
                                "q_follower": robot_obs.q.copy(),
                                "ee_pose": robot_obs.ee_pose_matrix.copy(),
                                "ik_success": ik_success,
                                "position_error": position_error,
                                "rotation_error": rotation_error,
                                "residual_gate_info": current_gate_info,
                            }
                        )

                        if not ik_success:
                            ik_failures += 1
                        position_errors.append(position_error)
                        rotation_errors.append(rotation_error)
                        if np.any(np.abs(residual_delta_window[offset]) > 0.0):
                            residual_norms.append(float(np.linalg.norm(residual_delta_window[offset])))
                        step += 1
                        executed_steps += 1
                        window_executed_steps += 1

                    if window_executed_steps == 0:
                        break

                    feedback_history = self.sensors.get_wrench_filtered_history()[
                        -int(window_executed_steps * self.force_samples_per_step) :
                    ]
                    feedback_force_chunk = self._resample_feedback_force_history(
                        feedback_history,
                        window_executed_steps,
                    )
                    predicted_force_window = predicted_force_chunk[action_idx : action_idx + window_executed_steps]
                    force_error_actual_minus_ref = feedback_force_chunk - predicted_force_window
                    self._update_force_error_history(force_error_actual_minus_ref)
                    force_error_chunks.append(force_error_actual_minus_ref.astype(np.float32, copy=False))

                    for record_idx, record in enumerate(window_records):
                        episode.record_control_step(
                            timestamp_us=record["timestamp_us"],
                            step_index=record["step_index"],
                            policy_chunk_index=policy_chunk_index,
                            policy_action_index=record["policy_action_index"],
                            policy_action_pose7=record["policy_action_pose7"],
                            policy_force_pred=record["policy_force_pred"],
                            force_feedback_actual=feedback_force_chunk[record_idx],
                            force_error_actual_minus_pred=force_error_actual_minus_ref[record_idx],
                            base_q_target=record["base_q_target"],
                            residual_delta_q=record["residual_delta_q"],
                            q_cmd=record["q_cmd"],
                            q_follower=record["q_follower"],
                            ee_pose=record["ee_pose"],
                            ik_success=record["ik_success"],
                            position_error=record["position_error"],
                            rotation_error=record["rotation_error"],
                            residual_gate_info=record["residual_gate_info"],
                        )

                    ema_fz_error, actual_fz = self._update_force_error_metrics(
                        force_error_actual_minus_ref=force_error_actual_minus_ref,
                        feedback_force_chunk=feedback_force_chunk,
                    )
                    last_force_info = (ema_fz_error, actual_fz)

                    future_start_idx = action_idx + window_executed_steps
                    pending_start_idx = None
                    pending_future_q = None
                    pending_delta_q = None
                    pending_gate_info = None
                    if self.residual_model is not None and future_start_idx < num_actions:
                        pending_future_q, pending_delta_q, gate_info = self._predict_residual_for_future(
                            action_chunk=action_chunk,
                            predicted_force_chunk=predicted_force_chunk,
                            start_idx=future_start_idx,
                        )
                        pending_start_idx = future_start_idx
                        pending_gate_info = gate_info
                        residual_calls += 1
                        last_gate_info = gate_info
                        residual_gate_probs.append(gate_info.raw_prob)
                        residual_gate_filtered_probs.append(gate_info.filtered_prob)
                        if gate_info.enabled:
                            residual_triggered += 1
                            residual_gate_enabled_calls += 1
                        window_delta = pending_delta_q[: min(self.reactive_step, pending_delta_q.shape[0])]
                        print(
                            f"Residual call at step {step}: "
                            f"ema_fz_err={ema_fz_error:.4f}, actual_fz={actual_fz:.4f}, "
                            f"gate_p={gate_info.raw_prob:.3f}, gate_lpf={gate_info.filtered_prob:.3f}, "
                            f"gate_enabled={gate_info.enabled}, "
                            f"next_delta_max={float(np.max(np.abs(window_delta))):.5f} rad"
                        )

                    action_idx = future_start_idx

                if executed_steps == 0:
                    continue

                elapsed = time.perf_counter() - episode_start_time
                if force_error_chunks:
                    force_error_all = np.concatenate(force_error_chunks, axis=0)
                    last_force_err = force_error_all[-1]
                    last_force_err_l2 = float(np.linalg.norm(last_force_err[:3]))
                    mean_force_mae = float(np.mean(np.abs(force_error_all[:, :3])))
                    mean_torque_mae = float(np.mean(np.abs(force_error_all[:, 3:])))
                else:
                    last_force_err_l2 = float("nan")
                    mean_force_mae = float("nan")
                    mean_torque_mae = float("nan")
                last_pos_error = position_errors[-1] if position_errors else float("nan")
                last_rot_error = rotation_errors[-1] if rotation_errors else float("nan")
                ema_fz_error, actual_fz = last_force_info
                gate_text = "none"
                if last_gate_info is not None:
                    gate_text = (
                        f"p={last_gate_info.raw_prob:.3f} lpf={last_gate_info.filtered_prob:.3f} "
                        f"enabled={last_gate_info.enabled}"
                    )
                print(
                    f"Steps: {step}/{self.max_steps} | "
                    f"IK failures: {ik_failures} | "
                    f"last pos err: {last_pos_error:.4f} m | "
                    f"last rot err: {last_rot_error:.4f} rad | "
                    f"last |F err|: {last_force_err_l2:.4f} | "
                    f"mean F MAE: {mean_force_mae:.4f} | "
                    f"mean T MAE: {mean_torque_mae:.4f} | "
                    f"ema_fz_err={ema_fz_error:.4f} actual_fz={actual_fz:.4f} | "
                    f"gate={gate_text} | "
                    f"residual_calls={residual_calls} | "
                    f"time: {elapsed:.1f}s"
                )
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            print(f"Episode {episode_idx + 1} interrupted by error before save: {error_message}")
            raise
        finally:
            if self.recording_enabled and self.h5_writer is not None:
                cameras = (
                    camera_recorder.stop_episode()
                    if camera_recorder is not None
                    else {
                        name: {
                            "timestamp_us": np.zeros((0,), dtype=np.int64),
                            "frames": np.zeros((0, 0, 0, 3), dtype=np.uint8),
                        }
                        for name in self.recording_camera_names
                    }
                )
                force_sensor = (
                    force_recorder.stop_episode()
                    if force_recorder is not None
                    else {
                        "timestamp_us": np.zeros((0,), dtype=np.int64),
                        "relative_time_s": np.zeros((0,), dtype=np.float64),
                        "wrench_raw": np.zeros((0, 6), dtype=np.float32),
                        "wrench_filtered": np.zeros((0, 6), dtype=np.float32),
                    }
                )
                saved_recording_path = self.h5_writer.save(
                    episode_idx=episode_idx,
                    total_steps=step,
                    episode_time_s=time.perf_counter() - episode_start_time,
                    cameras=cameras,
                    force_sensor=force_sensor,
                    episode=episode,
                    error_message=error_message,
                )
                print(f"Saved residual reactive recording to {saved_recording_path}")
                if self.end_episode_requested and saved_recording_path is not None and not error_message:
                    if not self._confirm_keep_saved_episode(saved_recording_path):
                        if _delete_saved_file(saved_recording_path):
                            print(f"Deleted residual reactive recording {saved_recording_path}")
                            saved_recording_path = None

        episode_time = time.perf_counter() - episode_start_time
        if force_error_chunks:
            force_error_all = np.concatenate(force_error_chunks, axis=0)
            mean_force_mae = float(np.mean(np.abs(force_error_all[:, :3])))
            mean_torque_mae = float(np.mean(np.abs(force_error_all[:, 3:])))
            mean_force_l2 = float(np.mean(np.linalg.norm(force_error_all[:, :3], axis=1)))
        else:
            mean_force_mae = float("nan")
            mean_torque_mae = float("nan")
            mean_force_l2 = float("nan")

        return {
            "episode_idx": episode_idx,
            "total_steps": step,
            "episode_time": episode_time,
            "ik_failures": ik_failures,
            "residual_triggered": residual_triggered,
            "residual_calls": residual_calls,
            "residual_gate_enabled_calls": residual_gate_enabled_calls,
            "mean_gate_prob": float(np.mean(residual_gate_probs)) if residual_gate_probs else 0.0,
            "mean_gate_filtered_prob": (
                float(np.mean(residual_gate_filtered_probs)) if residual_gate_filtered_probs else 0.0
            ),
            "mean_residual_delta_norm": float(np.mean(residual_norms)) if residual_norms else 0.0,
            "mean_position_error": float(np.mean(position_errors)) if position_errors else float("nan"),
            "mean_rotation_error": float(np.mean(rotation_errors)) if rotation_errors else float("nan"),
            "mean_force_mae": mean_force_mae,
            "mean_torque_mae": mean_torque_mae,
            "mean_force_l2": mean_force_l2,
            "saved_recording_path": str(saved_recording_path) if saved_recording_path is not None else "",
        }

    def run(self) -> list[dict[str, Any]]:
        print(f"Starting residual reactive inference for {self.num_episodes} episode(s)")
        print(
            f"Residual enabled={self.residual_enabled}, reactive_step={self.reactive_step}, "
            f"gate: low_pass_alpha={self.residual_gate_low_pass_alpha}, "
            f"enable>{self.residual_gate_enable_threshold}, disable<{self.residual_gate_disable_threshold}, "
            f"mode={self.residual_gate_mode}"
        )
        if self.residual_model is not None:
            print(
                f"Residual model: checkpoint={self.residual_model.checkpoint_path}, "
                f"horizon={self.residual_model.horizon}, force_history_len={self.residual_model.force_history_len}, "
                f"past_force_error_len={self.residual_model.past_force_error_len}, device={self.residual_model.device}"
            )
        if self.h5_writer is not None:
            print(
                f"Saving residual reactive recordings to {self.h5_writer.output_dir} | "
                f"cameras={','.join(self.recording_camera_names)}"
            )
        if self.keyboard.enabled:
            print("Keyboard controls: press n to end current episode after this window, q to stop after this window.")

        stats_all: list[dict[str, Any]] = []
        for episode_idx in range(self.num_episodes):
            if self.stop_requested:
                break
            try:
                stats = self.run_episode(episode_idx)
                stats_all.append(stats)
            except Exception as exc:
                print(f"Episode {episode_idx + 1} failed: {exc}")
                traceback.print_exc()
                break

        print("\n" + "=" * 50)
        print("Inference Summary")
        print("=" * 50)
        for stats in stats_all:
            print(
                f"Episode {stats['episode_idx'] + 1}: "
                f"steps={stats['total_steps']}, "
                f"time={stats['episode_time']:.1f}s, "
                f"ik_failures={stats['ik_failures']}, "
                f"gate_enabled_calls={stats['residual_gate_enabled_calls']}, "
                f"residual_calls={stats['residual_calls']}, "
                f"mean_gate_p={stats['mean_gate_prob']:.3f}, "
                f"mean_delta_norm={stats['mean_residual_delta_norm']:.5f}, "
                f"mean_pos_err={stats['mean_position_error']:.4f} m, "
                f"mean_rot_err={stats['mean_rotation_error']:.4f} rad, "
                f"mean_force_mae={stats['mean_force_mae']:.4f}"
            )
        return stats_all

    def close(self) -> None:
        if hasattr(self, "policy"):
            self.policy.close()
        if hasattr(self, "robot"):
            self.robot.close()
        if hasattr(self, "sensors"):
            self.sensors.close()
        if hasattr(self, "keyboard"):
            self.keyboard.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Genie residual-reactive remote inference runner")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=str(Path(__file__).with_name("config_remote_joint_residual_reactive.yaml")),
        help="Path to inference YAML config",
    )
    parser.add_argument(
        "--num-episodes",
        "-n",
        type=int,
        default=None,
        help="Override inference.num_episodes",
    )
    parser.add_argument(
        "--max-steps",
        "-s",
        type=int,
        default=None,
        help="Override inference.max_steps",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override recording.output_dir")
    parser.add_argument("--prefix", type=str, default=None, help="Override recording.prefix")
    args = parser.parse_args()

    config_path = resolve_path(args.config, Path.cwd())
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {args.config}")
    config = load_yaml(config_path)

    if args.num_episodes is not None:
        config.setdefault("inference", {})["num_episodes"] = args.num_episodes
    if args.max_steps is not None:
        config.setdefault("inference", {})["max_steps"] = args.max_steps
    if args.output_dir is not None:
        config.setdefault("recording", {})["output_dir"] = args.output_dir
    if args.prefix is not None:
        config.setdefault("recording", {})["prefix"] = args.prefix

    runner = GenieResidualReactiveInferenceRunner(config=config, config_path=config_path)

    def _handle_signal(signum, _frame) -> None:
        print(f"Received signal {signum}, stopping after current window...")
        runner.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
