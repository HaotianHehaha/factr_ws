#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import signal
import sys
import threading
import time
import traceback
from typing import Any

import cv2
import h5py
import numpy as np
import yaml
import zmq

ROOT = Path(__file__).resolve().parents[1]
for path in [
    ROOT,
    ROOT / "factr_teleoperator" / "src",
    ROOT / "data_collection_final" / "src",
]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from factr_teleop.proto import teleop_pb2
from inference.run_inference import GenieJointInferenceRunner, resolve_path
from inference.runtime import clip_joint_delta


MODE_UNKNOWN = 0
MODE_TELEOP = 1
MODE_INFERENCE = 2


def now_us() -> int:
    return int(time.time() * 1e6)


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


def _array_or_nan(values: Any, size: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size != size:
        return np.full((size,), np.nan, dtype=np.float32)
    return arr.reshape(size).astype(np.float32, copy=False)


def _ee_pose_or_nan(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size != 16:
        return np.full((4, 4), np.nan, dtype=np.float32)
    return arr.reshape((4, 4), order="F").astype(np.float32, copy=False)


def _derive_gripper_state(gripper_action: np.ndarray, initial_state: int = 0) -> np.ndarray:
    state = np.zeros_like(gripper_action, dtype=np.int8)
    current_state = int(initial_state)
    for idx, action in enumerate(np.asarray(gripper_action, dtype=np.int8)):
        if action == 1:
            current_state = 0
        elif action == 2:
            current_state = 1
        state[idx] = current_state
    return state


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


def _delete_saved_file(path: Path) -> bool:
    try:
        path.unlink()
    except FileNotFoundError:
        return True
    except OSError as exc:
        print(f"Failed to delete {path}: {exc}")
        return False
    return True


class TeleopRelayRecorder:
    def __init__(self, relay_ip: str = "127.0.0.1", relay_port: int = 5560):
        self.relay_ip = relay_ip
        self.relay_port = int(relay_port)
        self._ctx: zmq.Context | None = None
        self._sub: zmq.Socket | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._recording = False
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None

        self._q_cmd: list[np.ndarray] = []
        self._ee_pose: list[np.ndarray] = []
        self._gripper_action: list[int] = []
        self._active_mode: list[int] = []
        self._timestamp_us: list[int] = []

    def connect(self, timeout_s: float = 5.0) -> bool:
        self._ctx = zmq.Context()
        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.CONFLATE, 0)
        self._sub.setsockopt(zmq.RCVTIMEO, 100)
        self._sub.connect(f"tcp://{self.relay_ip}:{self.relay_port}")
        self._sub.setsockopt(zmq.SUBSCRIBE, b"")
        self._running = True
        self._thread = threading.Thread(target=self._recv_loop, daemon=True, name="teleop-relay-recorder")
        self._thread.start()

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest is not None:
                    return True
            time.sleep(0.02)
        return False

    def disconnect(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._sub is not None:
            self._sub.close()
        if self._ctx is not None:
            self._ctx.term()
        self._sub = None
        self._ctx = None
        self._thread = None

    def start_episode(self) -> None:
        with self._lock:
            self._q_cmd.clear()
            self._ee_pose.clear()
            self._gripper_action.clear()
            self._active_mode.clear()
            self._timestamp_us.clear()
            self._recording = True

    def stop_episode(self) -> dict[str, np.ndarray]:
        with self._lock:
            self._recording = False
            q_cmd = _stack_or_empty(self._q_cmd, (7,), np.float32)
            ee_pose = _stack_or_empty(self._ee_pose, (4, 4), np.float32)
            gripper_action = np.asarray(self._gripper_action, dtype=np.int8)
            active_mode = np.asarray(self._active_mode, dtype=np.int8)
            timestamp_us = np.asarray(self._timestamp_us, dtype=np.int64)

        return {
            "q_cmd": q_cmd,
            "ee_pose": ee_pose,
            "timestamp_us": timestamp_us,
            "gripper_action": gripper_action,
            "gripper_state": _derive_gripper_state(gripper_action),
            "active_mode": active_mode,
        }

    def _recv_loop(self) -> None:
        assert self._sub is not None
        while self._running:
            try:
                raw = self._sub.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                if self._running:
                    raise
                break

            frame = teleop_pb2.TeleopFrame()
            if not frame.ParseFromString(raw):
                continue

            parsed = {
                "q_cmd": _array_or_nan(frame.cmd_joint_positions, 7),
                "ee_pose": _ee_pose_or_nan(frame.follower_ee_pose),
                "gripper_action": int(frame.gripper_action),
                "active_mode": int(getattr(frame, "active_mode", MODE_UNKNOWN)),
                "timestamp_us": int(frame.timestamp_us),
            }
            with self._lock:
                self._latest = parsed
                if self._recording:
                    self._q_cmd.append(parsed["q_cmd"])
                    self._ee_pose.append(parsed["ee_pose"])
                    self._gripper_action.append(parsed["gripper_action"])
                    self._active_mode.append(parsed["active_mode"])
                    self._timestamp_us.append(parsed["timestamp_us"])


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
        fps: float | None = None,
        output_size: tuple[int, int] | None = (256, 192),
    ):
        self.sensors = sensors
        self.fps = None if fps is None else float(fps)
        self.output_size = output_size
        self._thread: threading.Thread | None = None
        self._running = False
        self._lock = threading.Lock()
        self._timestamps_us: dict[str, list[int]] = {}
        self._frames: dict[str, list[np.ndarray]] = {}

    def start_episode(self) -> None:
        with self._lock:
            self._timestamps_us = {name: [] for name in self.sensors.camera_order}
            self._frames = {name: [] for name in self.sensors.camera_order}
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="camera-episode-recorder")
        self._thread.start()

    def stop_episode(self) -> dict[str, dict[str, np.ndarray]]:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        cameras: dict[str, dict[str, np.ndarray]] = {}
        with self._lock:
            for camera_name in self.sensors.camera_order:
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
            for camera_name in self.sensors.camera_order:
                cfg = self.sensors.camera_configs.get(camera_name, {})
                fps_values.append(float(cfg.get("fps", 30.0)))
            target_fps = max(fps_values) if fps_values else 30.0
        interval_s = 1.0 / max(target_fps, 1e-6)

        while self._running:
            loop_start = time.monotonic()
            for camera_name in self.sensors.camera_order:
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
            frame = cv2.resize(frame, self.output_size)

        frame_rgb = np.ascontiguousarray(frame, dtype=np.uint8)
        timestamp_us = now_us()
        with self._lock:
            if camera_name not in self._frames:
                return
            self._timestamps_us[camera_name].append(timestamp_us)
            self._frames[camera_name].append(frame_rgb)


class InterventionEpisodeBuffer:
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
        self.control_policy_q_target: list[np.ndarray] = []
        self.control_q_follower: list[np.ndarray] = []
        self.control_ee_pose: list[np.ndarray] = []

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
        self.policy_action_chunks.append(np.asarray(action_chunk, dtype=np.float32).reshape(-1, 8))
        self.policy_force_chunks.append(np.asarray(force_chunk, dtype=np.float32).reshape(-1, 6))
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
        policy_q_target: np.ndarray,
        q_follower: np.ndarray,
        ee_pose: np.ndarray,
    ) -> None:
        self.control_timestamp_us.append(int(timestamp_us))
        self.control_step_index.append(int(step_index))
        self.control_policy_chunk_index.append(int(policy_chunk_index))
        self.control_policy_action_index.append(int(policy_action_index))
        self.control_policy_action_pose7.append(np.asarray(policy_action_pose7, dtype=np.float32).reshape(8))
        self.control_policy_force_pred.append(np.asarray(policy_force_pred, dtype=np.float32).reshape(6))
        self.control_policy_q_target.append(np.asarray(policy_q_target, dtype=np.float32).reshape(7))
        self.control_q_follower.append(np.asarray(q_follower, dtype=np.float32).reshape(7))
        self.control_ee_pose.append(np.asarray(ee_pose, dtype=np.float32).reshape(4, 4))


def _nearest_teleop_indices(teleop_timestamp_us: np.ndarray, control_timestamp_us: np.ndarray) -> np.ndarray:
    if teleop_timestamp_us.size == 0:
        return np.full((control_timestamp_us.shape[0],), -1, dtype=np.int64)

    insert = np.searchsorted(teleop_timestamp_us, control_timestamp_us)
    prev_idx = np.clip(insert - 1, 0, teleop_timestamp_us.size - 1)
    next_idx = np.clip(insert, 0, teleop_timestamp_us.size - 1)
    prev_delta = np.abs(control_timestamp_us - teleop_timestamp_us[prev_idx])
    next_delta = np.abs(teleop_timestamp_us[next_idx] - control_timestamp_us)
    return np.where(next_delta < prev_delta, next_idx, prev_idx).astype(np.int64)


class InterventionH5Writer:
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
        teleop: dict[str, np.ndarray],
        cameras: dict[str, dict[str, np.ndarray]],
        force_sensor: dict[str, np.ndarray],
        episode: InterventionEpisodeBuffer,
        error_message: str = "",
    ) -> Path:
        path = _next_episode_path(self.output_dir, self.prefix, self.next_index)
        self.next_index += 1
        save_start_time = time.perf_counter()

        control_timestamp_us = np.asarray(episode.control_timestamp_us, dtype=np.int64)
        nearest_idx = _nearest_teleop_indices(teleop["timestamp_us"], control_timestamp_us)
        active_mode = np.zeros((control_timestamp_us.shape[0],), dtype=np.int8)
        executed_q_cmd = np.full((control_timestamp_us.shape[0], 7), np.nan, dtype=np.float32)
        valid = nearest_idx >= 0
        if np.any(valid):
            active_mode[valid] = teleop["active_mode"][nearest_idx[valid]]
            executed_q_cmd[valid] = teleop["q_cmd"][nearest_idx[valid]]
        human_q_cmd = np.full_like(executed_q_cmd, np.nan)
        human_mask = active_mode == MODE_TELEOP
        human_q_cmd[human_mask] = executed_q_cmd[human_mask]

        action_chunks, chunk_len = _pad_chunks(episode.policy_action_chunks, 8)
        force_chunks, force_chunk_len = _pad_chunks(episode.policy_force_chunks, 6)

        with h5py.File(path, "w") as h5:
            h5.attrs["format"] = "factr_inference_intervention_episode/v1"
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

            print(f"Writing teleop/control/policy data to {path} ...")
            teleop_group = h5.create_group("teleop")
            teleop_group.create_dataset("q_cmd", data=teleop["q_cmd"], compression="gzip")
            teleop_group.create_dataset("ee_pose", data=teleop["ee_pose"], compression="gzip")
            teleop_group.create_dataset("timestamp_us", data=teleop["timestamp_us"])
            teleop_group.create_dataset("gripper_state", data=teleop["gripper_state"])
            teleop_group.create_dataset("active_mode", data=teleop["active_mode"])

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
            control_group.create_dataset("active_mode", data=active_mode)
            control_group.create_dataset("is_human_intervention", data=human_mask.astype(np.bool_))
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
            control_group.create_dataset(
                "policy_force_pred",
                data=_stack_or_empty(episode.control_policy_force_pred, (6,), np.float32),
                compression="gzip",
            )
            control_group.create_dataset(
                "policy_q_target",
                data=_stack_or_empty(episode.control_policy_q_target, (7,), np.float32),
                compression="gzip",
            )
            control_group.create_dataset("executed_q_cmd", data=executed_q_cmd, compression="gzip")
            control_group.create_dataset("human_q_cmd", data=human_q_cmd, compression="gzip")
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

            force_group = h5.create_group("force_sensor")
            force_group.create_dataset("timestamp_us", data=force_sensor["timestamp_us"])
            force_group.create_dataset("relative_time_s", data=force_sensor["relative_time_s"])
            force_group.create_dataset("wrench_raw", data=force_sensor["wrench_raw"], compression="gzip")
            force_group.create_dataset("wrench_filtered", data=force_sensor["wrench_filtered"], compression="gzip")

        elapsed = time.perf_counter() - save_start_time
        print(f"Finished writing {path} in {elapsed:.1f}s")
        return path


class RecordingGenieJointInferenceRunner(GenieJointInferenceRunner):
    def __init__(self, config: dict[str, Any], config_path: str | Path, config_text: str):
        super().__init__(config=config, config_path=config_path)
        self.config_text = config_text
        self.recording_cfg = config.get("recording", {})

        domain_name = str(self.genie_cfg.get("domain_name") or self.config_path.stem)
        output_default = ROOT / "inference" / "recordings" / domain_name
        output_dir = resolve_path(self.recording_cfg.get("output_dir", output_default), self.config_dir)
        if output_dir is None:
            raise ValueError("recording.output_dir could not be resolved")
        prefix = str(self.recording_cfg.get("prefix", "intervention"))
        self.h5_writer = InterventionH5Writer(
            output_dir=output_dir,
            prefix=prefix,
            config_text=config_text,
            config_path=self.config_path,
            config=config,
        )

        self.force_response_key = str(
            self.recording_cfg.get(
                "force_response_key",
                config.get("force_compare", {}).get("response_force_key", "force"),
            )
        )
        self.require_policy_force = bool(self.recording_cfg.get("require_policy_force", True))
        self.camera_recording_fps = self.recording_cfg.get("camera_fps")
        self.camera_output_size = _parse_camera_output_size(
            self.recording_cfg.get("camera_output_size", [256, 192])
        )

        relay_ip = str(self.recording_cfg.get("teleop_relay_ip", "127.0.0.1"))
        relay_port = int(self.recording_cfg.get("teleop_relay_port", 5560))
        self.teleop_recorder = TeleopRelayRecorder(relay_ip=relay_ip, relay_port=relay_port)
        print(f"Connecting intervention recorder to teleop relay tcp://{relay_ip}:{relay_port} ...")
        try:
            if not self.teleop_recorder.connect(timeout_s=float(self.recording_cfg.get("teleop_connect_timeout_s", 5.0))):
                raise RuntimeError("Timed out waiting for TeleopFrame relay. Is `pixi run real` running?")
        except Exception:
            self.teleop_recorder.disconnect()
            super().close()
            raise
        print(f"Intervention recording output directory: {self.h5_writer.output_dir}")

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

    def _normalize_predicted_force_chunk(self, response: dict[str, Any], expected_steps: int) -> np.ndarray:
        if self.force_response_key not in response:
            if self.require_policy_force:
                available = ", ".join(sorted(response.keys()))
                raise KeyError(
                    f"Policy response missing force key {self.force_response_key!r}. Available keys: {available}"
                )
            return np.full((expected_steps, 6), np.nan, dtype=np.float32)

        predicted_force = np.asarray(response[self.force_response_key], dtype=np.float32)
        if predicted_force.ndim == 1:
            if predicted_force.size == 6:
                predicted_force = predicted_force[None, :]
            elif predicted_force.size % 6 == 0:
                predicted_force = predicted_force.reshape(-1, 6)
            else:
                raise ValueError(f"Expected predicted force to reshape to [N, 6], got {predicted_force.shape}")
        if predicted_force.ndim != 2 or predicted_force.shape[1] != 6:
            raise ValueError(f"Expected predicted force chunk shape [N, 6], got {predicted_force.shape}")
        if predicted_force.shape[0] > expected_steps:
            predicted_force = predicted_force[:expected_steps]
        if predicted_force.shape[0] != expected_steps:
            raise ValueError(
                f"Expected predicted force chunk to have {expected_steps} steps, got {predicted_force.shape[0]}"
            )
        return predicted_force.astype(np.float32, copy=False)

    def _execute_action_for_record(self, action: np.ndarray) -> tuple[np.ndarray, Any, dict[str, float | bool]]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        target_pose7 = action[:7]
        target_gripper = float(action[7])

        robot_obs = self.robot.get_observation()
        q_seed = robot_obs.q if self.last_q_target is None else self.last_q_target
        ik_result = self.ik.solve(target_pose7, q_seed)

        q_target = ik_result.q_target if ik_result.success else robot_obs.q.copy()
        q_target = clip_joint_delta(q_target, robot_obs.q, self.max_joint_delta)
        self.robot.send_joint_command(q_target)
        self.robot.update_gripper_state(target_gripper)
        self.last_q_target = q_target.astype(np.float32, copy=False)

        time.sleep(1.0/self.control_hz-0.004)
        # time.sleep(0.01)

        return q_target.astype(np.float32, copy=False), robot_obs, {
            "ik_success": bool(ik_result.success),
            "position_error": float(ik_result.position_error),
            "rotation_error": float(ik_result.rotation_error),
        }

    def run_episode(self, episode_idx: int) -> dict[str, Any]:
        print("\n" + "=" * 50)
        print(f"Recording Episode {episode_idx + 1}")
        print("=" * 50)

        self._reset_robot_if_needed()
        self.robot.warmup_current_state(duration_s=self.warmup_seconds)
        self.sensors.clear_ft_buffer()
        self.policy.reset()
        self.action_buffer.clear()
        self.last_q_target = None
        self.end_episode_requested = False

        episode = InterventionEpisodeBuffer()
        camera_recorder = CameraEpisodeRecorder(
            self.sensors,
            fps=self.camera_recording_fps,
            output_size=self.camera_output_size,
        )
        force_recorder = ForceEpisodeRecorder(self.sensors)
        self.teleop_recorder.start_episode()
        camera_recorder.start_episode()
        force_recorder.start_episode()

        step = 0
        ik_failures = 0
        position_errors: list[float] = []
        rotation_errors: list[float] = []
        observation_times: list[float] = []
        inference_times: list[float] = []
        action_chunk_execution_times: list[float] = []
        episode_start_time = time.perf_counter()
        saved_path: Path | None = None
        error_message = ""

        try:
            while step < self.max_steps and not self.stop_requested and not self.end_episode_requested:
                self._poll_keyboard()
                if self.stop_requested or self.end_episode_requested:
                    break

                if not self.robot.is_connected():
                    raise RuntimeError("Lost connection to franka_server")

                observation_start_time = time.perf_counter()
                _, genie_obs = self._build_policy_observation()
                observation_timestamp_us = now_us()
                observation_time = time.perf_counter() - observation_start_time
                observation_times.append(observation_time)

                inference_start_time = time.perf_counter()
                response = self.policy.infer_with_response(genie_obs, self.use_ft_data)
                action_chunk = self._normalize_action_chunk(response["actions"])
                predicted_force_chunk = self._normalize_predicted_force_chunk(response, action_chunk.shape[0])
                inference_timestamp_us = now_us()
                inference_time = time.perf_counter() - inference_start_time
                inference_times.append(inference_time)

                policy_chunk_index = episode.record_policy_chunk(
                    observation_timestamp_us=observation_timestamp_us,
                    inference_timestamp_us=inference_timestamp_us,
                    action_chunk=action_chunk,
                    force_chunk=predicted_force_chunk,
                )

                if self.action_execution_mode == "full":
                    num_actions = action_chunk.shape[0]
                elif self.action_execution_mode in {"partial", "ensemble"}:
                    num_actions = min(self.action_execution_steps, action_chunk.shape[0])
                else:
                    raise ValueError(f"Unknown action_execution_mode: {self.action_execution_mode}")

                action_chunk_execution_start_time = time.perf_counter()
                for action_idx in range(num_actions):
                    self._poll_keyboard()
                    if self.stop_requested or self.end_episode_requested or step >= self.max_steps:
                        break

                    if self.action_execution_mode == "ensemble":
                        action = self._temporal_ensemble_action(action_chunk, action_idx)
                        policy_action_index = -1
                    else:
                        action = action_chunk[action_idx]
                        policy_action_index = action_idx

                    force_pred = predicted_force_chunk[min(action_idx, predicted_force_chunk.shape[0] - 1)]
                    command_timestamp_us = now_us()
                    q_target, robot_obs, stats = self._execute_action_for_record(action)

                    episode.record_control_step(
                        timestamp_us=command_timestamp_us,
                        step_index=step,
                        policy_chunk_index=policy_chunk_index,
                        policy_action_index=policy_action_index,
                        policy_action_pose7=action,
                        policy_force_pred=force_pred,
                        policy_q_target=q_target,
                        q_follower=robot_obs.q,
                        ee_pose=robot_obs.ee_pose_matrix,
                    )

                    position_errors.append(float(stats["position_error"]))
                    rotation_errors.append(float(stats["rotation_error"]))
                    if not bool(stats["ik_success"]):
                        ik_failures += 1
                    step += 1

                action_chunk_execution_time = time.perf_counter() - action_chunk_execution_start_time
                action_chunk_execution_times.append(action_chunk_execution_time)

                elapsed = time.perf_counter() - episode_start_time
                last_pos_error = position_errors[-1] if position_errors else float("nan")
                last_rot_error = rotation_errors[-1] if rotation_errors else float("nan")
                print(
                    f"Steps: {step}/{self.max_steps} | "
                    f"IK failures: {ik_failures} | "
                    f'obs: {observation_time * 1e3:.1f} ms | '
                    f'infer: {inference_time * 1e3:.1f} ms | '
                    f'exec chunk: {action_chunk_execution_time * 1e3:.1f} ms | '
                    f"last pos err: {last_pos_error:.4f} m | "
                    f"last rot err: {last_rot_error:.4f} rad | "
                    f"time: {elapsed:.1f}s"
                )
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            print(f"Episode {episode_idx + 1} interrupted by error before save: {error_message}")
            raise
        finally:
            episode_time = time.perf_counter() - episode_start_time
            teleop = self.teleop_recorder.stop_episode()
            cameras = camera_recorder.stop_episode()
            force_sensor = force_recorder.stop_episode()
            saved_path = self.h5_writer.save(
                episode_idx=episode_idx,
                total_steps=step,
                episode_time_s=episode_time,
                teleop=teleop,
                cameras=cameras,
                force_sensor=force_sensor,
                episode=episode,
                error_message=error_message,
            )
            print(f"Saved intervention episode to {saved_path}")
            if not self._confirm_keep_saved_episode(saved_path):
                if _delete_saved_file(saved_path):
                    print(f"Deleted intervention episode {saved_path}")
                    saved_path = None

        return {
            "episode_idx": episode_idx,
            "total_steps": step,
            "episode_time": time.perf_counter() - episode_start_time,
            "ik_failures": ik_failures,
            "mean_position_error": float(np.mean(position_errors)) if position_errors else float("nan"),
            "mean_rotation_error": float(np.mean(rotation_errors)) if rotation_errors else float("nan"),
            "mean_observation_time_s": float(np.mean(observation_times)) if observation_times else float("nan"),
            "mean_inference_time_s": float(np.mean(inference_times)) if inference_times else float("nan"),
            "mean_action_chunk_execution_time_s": (
                float(np.mean(action_chunk_execution_times)) if action_chunk_execution_times else float("nan")
            ),
            "saved_path": str(saved_path) if saved_path is not None else "",
        }

    def close(self) -> None:
        if hasattr(self, "teleop_recorder"):
            self.teleop_recorder.disconnect()
        super().close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Genie inference runner with intervention HDF5 recording")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=str(Path(__file__).with_name("config_remote_joint.yaml")),
        help="Path to inference YAML config",
    )
    parser.add_argument("--num-episodes", "-n", type=int, default=None, help="Override inference.num_episodes")
    parser.add_argument("--max-steps", "-s", type=int, default=None, help="Override inference.max_steps")
    parser.add_argument("--output-dir", type=str, default=None, help="Override recording.output_dir")
    parser.add_argument("--prefix", type=str, default=None, help="Override recording.prefix")
    args = parser.parse_args()

    config_path = resolve_path(args.config, Path.cwd())
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {args.config}")
    config_text = config_path.read_text(encoding="utf-8")
    config = yaml.safe_load(config_text) or {}

    if args.num_episodes is not None:
        config.setdefault("inference", {})["num_episodes"] = args.num_episodes
    if args.max_steps is not None:
        config.setdefault("inference", {})["max_steps"] = args.max_steps
    if args.output_dir is not None:
        config.setdefault("recording", {})["output_dir"] = args.output_dir
    if args.prefix is not None:
        config.setdefault("recording", {})["prefix"] = args.prefix

    runner = RecordingGenieJointInferenceRunner(config=config, config_path=config_path, config_text=config_text)

    def _handle_signal(signum, _frame) -> None:
        print(f"Received signal {signum}, stopping after current step...")
        runner.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        runner.run()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        runner.close()


if __name__ == "__main__":
    main()
