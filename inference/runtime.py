from __future__ import annotations

from datetime import datetime
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
import zmq
from scipy import signal

from factr_teleop.proto import teleop_pb2
from data_collection_final.FT_base.FT_collection import HighPriorityFTSampler
from data_collection_final.camera.rs_capture import RSCapture
from factr_teleop.zmq_follower_client import ZMQFollowerStateClient

from inference.ik_bridge import matrix_to_pose7


DEFAULT_REALSENSE_CAMERAS = {
    'wrist': {
        'serial_number': '405622072676',
        'dim': (640, 480),
        'exposure': 40000,
    },
    'side_1': {
        'serial_number': '243322072209',
        'dim': (640, 480),
        'exposure': 40000,
    },
    'side_2': {
        'serial_number': '310222078614',
        'dim': (640, 480),
        'exposure': 40000,
    },
}

DEFAULT_ATI_CONFIG = {
    'ip': '192.168.1.1',
    'test_times': 3000,
}

CMD_MODE_INFERENCE = 2


class PolicyInferencePublisher:
    def __init__(self, bind_ip: str = '*', port: int = 5561):
        self._ctx = zmq.Context()
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.setsockopt(zmq.CONFLATE, 1)
        self._addr = f'tcp://{bind_ip}:{int(port)}'
        self._pub.bind(self._addr)

    def send_command(self, target_q: np.ndarray | list[float]) -> None:
        cmd = teleop_pb2.LeaderCommand()
        cmd.joint_positions.extend(np.asarray(target_q, dtype=np.float32).tolist())
        cmd.timestamp_us = int(time.time() * 1e6)
        cmd.control_mode = CMD_MODE_INFERENCE
        self._pub.send(cmd.SerializeToString(), flags=zmq.NOBLOCK)

    def close(self) -> None:
        self._pub.close()
        self._ctx.term()


class AsyncVideoCapture:
    def __init__(self, cap: Any, name: str | None = None):
        self.cap = cap
        self.name = name if name is not None else getattr(cap, 'name', 'unknown')
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.frame_ready = threading.Event()
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        self.frame_ready.wait(timeout=5.0)

    def _reader(self) -> None:
        while self.running:
            try:
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    with self.frame_lock:
                        self.latest_frame = frame
                    self.frame_ready.set()
            except Exception as exc:  # pragma: no cover
                print(f'AsyncVideoCapture[{self.name}] error: {exc}')
                time.sleep(0.01)

    def read(self) -> np.ndarray | None:
        with self.frame_lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def close(self) -> None:
        self.running = False
        if hasattr(self.cap, 'close'):
            try:
                self.cap.close()
            except Exception:
                pass
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return data or {}


@dataclass
class RobotObservation:
    q: np.ndarray
    dq: np.ndarray
    tau_ext: np.ndarray
    ee_pose: np.ndarray
    ee_pose_matrix: np.ndarray
    gripper_state: np.ndarray


class SensorSuite:
    def __init__(
        self,
        camera_order: list[str],
        camera_configs: dict[str, dict[str, Any]] | None = None,
        ati_config: dict[str, Any] | None = None,
        image_crops: dict[str, Any] | None = None,
        force_sampling_hz: float = 120.0,
        force_cutoff_hz: float = 10.0,
        force_lowpass_order: int = 2,
        force_chunk_size: int = 60,
        display_image: bool = False,
        enable_force: bool = True,
        display_frame_size: tuple[int, int] = (400, 300),
        display_window_name: str = 'joint_inference',
    ):
        self.camera_order = list(camera_order)
        self.camera_configs = self._normalize_camera_configs(camera_configs or DEFAULT_REALSENSE_CAMERAS)
        self.ati_config = dict(DEFAULT_ATI_CONFIG if ati_config is None else ati_config)
        self.image_crops = image_crops or {}
        self.force_sampling_hz = float(force_sampling_hz)
        self.force_cutoff_hz = float(force_cutoff_hz)
        self.force_lowpass_order = int(force_lowpass_order)
        self.force_chunk_size = int(force_chunk_size)
        self.display_image = bool(display_image)
        self.enable_force = bool(enable_force)
        self.display_frame_size = (int(display_frame_size[0]), int(display_frame_size[1]))
        self.display_window_name = str(display_window_name)
        self.cap: OrderedDict[str, AsyncVideoCapture] = OrderedDict()
        self.ft_sampler: HighPriorityFTSampler | None = None
        self._recording_path: Path | None = None
        self._recording_started_at: str | None = None
        self._recording_fps = 30.0
        self._recording_fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._recording_frames: list[np.ndarray] = []
        self._recording_timestamps: list[float] = []

        for cam_name, kwargs in self.camera_configs.items():
            rs_cap = RSCapture(name=cam_name, **kwargs)
            self.cap[cam_name] = AsyncVideoCapture(rs_cap, name=cam_name)

        nyquist = self.force_sampling_hz / 2.0
        normalized_cutoff = min(0.99, self.force_cutoff_hz / nyquist)
        self.b, self.a = signal.butter(self.force_lowpass_order, normalized_cutoff, btype='low', analog=False)

        if self.enable_force:
            sampling_interval = 1.0 / self.force_sampling_hz
            self.ft_sampler = HighPriorityFTSampler(self.ati_config, sampling_interval=sampling_interval)
            self.ft_sampler.start()

    @staticmethod
    def _normalize_camera_configs(camera_configs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        normalized: dict[str, dict[str, Any]] = {}
        for cam_name, cam_cfg in camera_configs.items():
            cam_cfg = dict(cam_cfg)
            if 'serial_number' not in cam_cfg:
                raise ValueError(f'Missing serial_number for camera {cam_name}')
            if 'dim' in cam_cfg:
                dim = cam_cfg['dim']
            else:
                dim = (cam_cfg.get('width', 640), cam_cfg.get('height', 480))
            cam_cfg['dim'] = (int(dim[0]), int(dim[1]))
            if 'fps' in cam_cfg:
                cam_cfg['fps'] = int(cam_cfg['fps'])
            cam_cfg.pop('width', None)
            cam_cfg.pop('height', None)
            cam_cfg.pop('crop', None)
            
            normalized[cam_name] = cam_cfg
        return normalized

    @staticmethod
    def _apply_crop(frame: np.ndarray, crop_cfg: Any) -> np.ndarray:
        if crop_cfg is None:
            return frame
        if isinstance(crop_cfg, (list, tuple)) and len(crop_cfg) == 4:
            y0, y1, x0, x1 = crop_cfg
            return frame[y0:y1, x0:x1]
        if isinstance(crop_cfg, dict):
            y0 = int(crop_cfg.get('y0', 0))
            y1 = crop_cfg.get('y1')
            x0 = int(crop_cfg.get('x0', 0))
            x1 = crop_cfg.get('x1')
            return frame[y0:y1, x0:x1]
        raise ValueError(f'Unsupported crop config: {crop_cfg!r}')

    def _build_display_canvas(self, display_frames: list[np.ndarray]) -> np.ndarray | None:
        if not display_frames:
            return None
        width, height = self.display_frame_size
        resized = [cv2.resize(frame, (width, height)) for frame in display_frames]
        return np.concatenate(resized, axis=1)

    def is_display_recording(self) -> bool:
        return self._recording_path is not None

    def start_display_recording(
        self,
        output_path: str | Path,
        *,
        fps: float,
        codec: str = 'mp4v',
    ) -> Path:
        if self.is_display_recording():
            raise RuntimeError(f'Display recording already active: {self._recording_path}')

        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self._recording_path = output_path
        self._recording_started_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self._recording_fps = float(fps)
        self._recording_fourcc = fourcc
        self._recording_frames.clear()
        self._recording_timestamps.clear()
        return output_path

    def is_display_recording_pending(self) -> bool:
        return self._recording_path is not None

    def _append_display_recording_frame(self, canvas: np.ndarray) -> None:
        if not self.is_display_recording_pending():
            return
        frame = self._annotate_recording_canvas(canvas)
        timestamp = time.monotonic()
        if self._recording_timestamps and timestamp <= self._recording_timestamps[-1]:
            timestamp = self._recording_timestamps[-1] + 1e-6
        self._recording_frames.append(frame.copy())
        self._recording_timestamps.append(timestamp)

    def _write_display_recording(self, output_path: Path) -> None:
        if not self._recording_frames:
            return

        first_frame = self._recording_frames[0]
        height, width = first_frame.shape[:2]
        writer = cv2.VideoWriter(
            str(output_path),
            self._recording_fourcc,
            self._recording_fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f'Failed to open video writer: {output_path}')

        try:
            if len(self._recording_frames) == 1:
                writer.write(first_frame)
                return

            capture_times = np.asarray(self._recording_timestamps, dtype=np.float64)
            capture_times -= capture_times[0]
            duration_s = max(float(capture_times[-1]), 0.0)
            output_frames = max(1, int(np.ceil(duration_s * self._recording_fps)) + 1)

            capture_idx = 0
            for output_idx in range(output_frames):
                target_time = float(output_idx) / self._recording_fps
                while capture_idx + 1 < len(capture_times) and capture_times[capture_idx + 1] <= target_time:
                    capture_idx += 1
                writer.write(self._recording_frames[capture_idx])
        finally:
            writer.release()

    def stop_display_recording(self) -> Path | None:
        path = self._recording_path
        if path is not None and self._recording_frames:
            self._write_display_recording(path)
        self._recording_path = None
        self._recording_started_at = None
        self._recording_frames.clear()
        self._recording_timestamps.clear()
        return path

    def _annotate_recording_canvas(self, canvas: np.ndarray) -> np.ndarray:
        if not self.is_display_recording():
            return canvas
        annotated = canvas.copy()
        cv2.circle(annotated, (24, 24), 8, (0, 0, 255), thickness=-1)
        started_at = self._recording_started_at or ''
        text = f'REC {started_at}'
        cv2.putText(
            annotated,
            text,
            (40, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return annotated

    def get_images(self) -> dict[str, np.ndarray]:
        images: dict[str, np.ndarray] = {}
        need_canvas = self.display_image or self.is_display_recording_pending()
        display_frames: list[np.ndarray] = []
        for cam_name in self.camera_order:
            cap = self.cap.get(cam_name)
            if cap is None:
                raise KeyError(f'Camera not configured: {cam_name}')
            frame = cap.read()
            if frame is None:
                dim = self.camera_configs[cam_name].get('dim', (640, 480))
                frame = np.zeros((dim[1], dim[0], 3), dtype=np.uint8)
            crop_cfg = self.image_crops.get(cam_name, self.camera_configs[cam_name].get('crop'))
            frame = self._apply_crop(frame, crop_cfg)
            rgb = frame[..., ::-1]
            images[cam_name] = rgb
            if need_canvas:
                display_frames.append(frame)

        if need_canvas and display_frames:
            canvas = self._build_display_canvas(display_frames)
            if canvas is not None and self.is_display_recording_pending():
                self._append_display_recording_frame(canvas)
            if self.display_image and canvas is not None:
                cv2.imshow(self.display_window_name, self._annotate_recording_canvas(canvas))
                cv2.waitKey(1)
        return images

    def get_wrench_filtered_history(self) -> np.ndarray:
        if self.ft_sampler is None:
            return np.zeros((0, 6), dtype=np.float32)
        ft_dict = self.ft_sampler.get_data()
        # print(ft_dict)
        if not ft_dict:
            return np.zeros((0, 6), dtype=np.float32)

        sorted_items = sorted(ft_dict.items(), key=lambda item: float(item[0]))
        ft_data = np.asarray([values for _, values in sorted_items], dtype=np.float32)
        ft_data = np.atleast_2d(ft_data)
        return self._filter_wrench_samples(ft_data)

    def _filter_wrench_samples(self, ft_data: np.ndarray) -> np.ndarray:
        ft_data = np.asarray(ft_data, dtype=np.float32)
        ft_data = np.atleast_2d(ft_data)
        ft_filtered = np.zeros_like(ft_data)
        for i in range(6):
            ft_filtered[:, i] = signal.lfilter(self.b, self.a, ft_data[:, i])

        return ft_filtered.astype(np.float32, copy=False)

    def get_wrench_filtered_chunk(self) -> np.ndarray:
        ft_filtered = self.get_wrench_filtered_history()
        # print(ft_filtered.shape)
        # print(self.force_chunk_size)
        if ft_filtered.size == 0:
            return np.zeros((self.force_chunk_size * 6,), dtype=np.float32)

        if ft_filtered.shape[0] >= self.force_chunk_size:
            chunk = ft_filtered[-self.force_chunk_size :]
        else:
            pad_value = ft_filtered[:1]
            pad = np.repeat(pad_value, self.force_chunk_size - ft_filtered.shape[0], axis=0)
            chunk = np.concatenate([pad, ft_filtered], axis=0)
        return chunk.astype(np.float32, copy=False).reshape(-1)

    def clear_ft_buffer(self) -> None:
        if self.ft_sampler is not None:
            self.ft_sampler.clear_buffer()

    def close(self) -> None:
        self.stop_display_recording()
        for cap in self.cap.values():
            cap.close()
        if self.ft_sampler is not None:
            self.ft_sampler.stop()
            self.ft_sampler.ati.close()
        if self.display_image:
            cv2.destroyAllWindows()


class RobotClient:
    def __init__(
        self,
        teleop_config_path: str | Path,
        control_hz: float,
        reset_joint_positions: np.ndarray | list[float] | None = None,
        disconnect_timeout_s: float = 1.0,
        initial_gripper_state: float = 0.0,
        open_threshold: float = 0.6,
        close_threshold: float = 0.4,
        open_if_above_threshold: bool = True,
    ):
        self.teleop_config_path = str(teleop_config_path)
        self.config = load_yaml(self.teleop_config_path)
        franka_cfg = self.config.get('franka_real', {})
        self.control_hz = float(control_hz)
        self.control_period = 1.0 / self.control_hz
        self.disconnect_timeout_s = float(disconnect_timeout_s)
        self.open_threshold = float(open_threshold)
        self.close_threshold = float(close_threshold)
        self.open_if_above_threshold = bool(open_if_above_threshold)
        self._reset_joint_positions = None
        if reset_joint_positions is not None:
            self._reset_joint_positions = np.asarray(reset_joint_positions, dtype=np.float32).reshape(-1)
        self._gripper_thread: threading.Thread | None = None
        self._gripper_is_open = bool(initial_gripper_state >= 0.5)
        self.estimated_gripper_state = 1.0 if self._gripper_is_open else 0.0
        self._policy_pub = PolicyInferencePublisher(
            bind_ip=franka_cfg.get('factr_ip', '*'),
            port=franka_cfg.get('inference_sub_port', 5561),
        )

        self._feedback_client = ZMQFollowerStateClient(
            franka_ip=franka_cfg.get('franka_ip', '127.0.0.1'),
            state_port=franka_cfg.get('state_port', 5556),
            gripper_port=franka_cfg.get('gripper_port', 5558),
        )

    def wait_for_state(self, timeout_s: float = 10.0) -> None:
        start = time.monotonic()
        while self._feedback_client.get_follower_state() is None:
            if time.monotonic() - start > timeout_s:
                raise TimeoutError('Timed out waiting for FollowerState from franka_server')
            time.sleep(0.05)

    def is_connected(self) -> bool:
        return self._feedback_client.is_connected(timeout=self.disconnect_timeout_s)

    def _follower_state_to_observation(self, follower_state: Any) -> RobotObservation:
        if follower_state is None:
            raise RuntimeError('FollowerState is unavailable')
        q = np.asarray(follower_state.joint_positions, dtype=np.float32)
        dq = np.asarray(follower_state.joint_velocities, dtype=np.float32)
        tau_ext = np.asarray(follower_state.tau_ext, dtype=np.float32)
        ee_pose_flat = np.asarray(follower_state.ee_pose, dtype=np.float32)
        if ee_pose_flat.size != 16:
            raise ValueError(f'Expected follower ee_pose to have 16 elements, got {ee_pose_flat.size}')
        # libfranka publishes O_T_EE in column-major order.
        ee_pose_matrix = ee_pose_flat.reshape((4, 4), order='F')
        ee_pose = matrix_to_pose7(ee_pose_matrix)
        gripper_state = np.asarray([self.estimated_gripper_state], dtype=np.float32)
        return RobotObservation(
            q=q,
            dq=dq,
            tau_ext=tau_ext,
            ee_pose=ee_pose,
            ee_pose_matrix=ee_pose_matrix,
            gripper_state=gripper_state,
        )

    def get_observation(self) -> RobotObservation:
        follower_state = self._feedback_client.get_follower_state()
        return self._follower_state_to_observation(follower_state)

    def send_joint_command(self, q_target: np.ndarray) -> None:
        self._policy_pub.send_command(q_target)

    def _send_gripper_action_async(self, want_open: bool) -> None:
        try:
            self._feedback_client.send_gripper_action(open=want_open)
        except Exception as exc:  # pragma: no cover
            print(f'Gripper action failed: {exc}')

    def update_gripper_state(self, predicted_value: float) -> None:
        predicted_value = float(predicted_value)
        if self.open_if_above_threshold:
            if self._gripper_is_open:
                desired_open = predicted_value > self.close_threshold
            else:
                desired_open = predicted_value >= self.open_threshold
        else:
            if self._gripper_is_open:
                desired_open = predicted_value >= self.close_threshold
            else:
                desired_open = predicted_value > self.open_threshold

        if desired_open == self._gripper_is_open:
            self.estimated_gripper_state = 1.0 if self._gripper_is_open else 0.0
            return

        if self._gripper_thread is not None and self._gripper_thread.is_alive():
            return

        self._gripper_is_open = desired_open
        self.estimated_gripper_state = 1.0 if self._gripper_is_open else 0.0
        self._gripper_thread = threading.Thread(
            target=self._send_gripper_action_async,
            args=(desired_open,),
            daemon=True,
        )
        self._gripper_thread.start()

    def warmup_current_state(self, duration_s: float = 0.5) -> None:
        obs = self.get_observation()
        q_current = obs.q.copy()
        end_time = time.monotonic() + float(duration_s)
        while time.monotonic() < end_time:
            self.send_joint_command(q_current)
            time.sleep(min(0.01, self.control_period))

    def get_default_reset_joint_positions(self) -> np.ndarray | None:
        if self._reset_joint_positions is not None:
            return self._reset_joint_positions.copy()
        init_cfg = self.config.get('arm_teleop', {}).get('initialization', {})
        target = init_cfg.get('initial_match_joint_pos')
        if target is None:
            return None
        return np.asarray(target, dtype=np.float32)

    def move_to_joint_positions(self, q_target: np.ndarray, duration_s: float = 3.0) -> None:
        obs = self.get_observation()
        q_start = obs.q.copy()
        q_target = np.asarray(q_target, dtype=np.float32).reshape(q_start.shape)
        steps = max(2, int(duration_s * self.control_hz))
        path = np.linspace(q_start, q_target, steps)
        for q_cmd in path:
            self.send_joint_command(q_cmd)
            time.sleep(self.control_period)

    def close(self) -> None:
        self._policy_pub.close()
        self._feedback_client.stop()


class ObservationAdapter:
    def build_state(self, robot_obs: RobotObservation) -> np.ndarray:
        return np.concatenate([
            robot_obs.ee_pose.astype(np.float32),
            robot_obs.q.astype(np.float32),
            # robot_obs.gripper_state.astype(np.float32),
        ], axis=0)


def clip_joint_delta(
    q_target: np.ndarray,
    q_reference: np.ndarray,
    max_joint_delta: float | None,
) -> np.ndarray:
    q_target = np.asarray(q_target, dtype=np.float32)
    q_reference = np.asarray(q_reference, dtype=np.float32)
    if max_joint_delta is None:
        return q_target
    delta = np.clip(q_target - q_reference, -float(max_joint_delta), float(max_joint_delta))
    return q_reference + delta
