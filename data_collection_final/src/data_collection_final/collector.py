"""Multimodal collector built on top of FrankaDataCollector."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Optional

import h5py
import numpy as np

from data_collection_final.config import AppConfig, CameraConfig, ForceSensorConfig
from data_collection_final.FT_base.FT_collection import HighPriorityFTSampler
from data_collection_final.camera.rs_capture import RSCapture

try:
    from data_collection_relay.collector import EpisodeData, FrankaDataCollector
except ImportError:
    _REPO_ROOT = Path(__file__).resolve().parents[3]
    _RELAY_SRC = _REPO_ROOT / "data_collection_relay" / "src"
    if str(_RELAY_SRC) not in sys.path:
        sys.path.insert(0, str(_RELAY_SRC))
    from data_collection_relay.collector import EpisodeData, FrankaDataCollector

try:
    import cv2
except ImportError:  # pragma: no cover - import checked at runtime
    cv2 = None

try:
    from scipy import signal
except ImportError:  # pragma: no cover - import checked at runtime
    signal = None


logger = logging.getLogger(__name__)


class AsyncVideoCapture:
    """Asynchronous RealSense capture following franka_base_env.py logic."""

    def __init__(self, cap, name: str | None = None):
        self.cap = cap
        self.name = name if name else getattr(cap, "name", "unknown")

        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.frame_ready = threading.Event()

        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

        self.frame_ready.wait(timeout=5.0)

    def _reader(self):
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    with self.frame_lock:
                        self.latest_frame = frame
                    self.frame_ready.set()
            except Exception as exc:
                logger.warning("AsyncVideoCapture [%s] error: %s", self.name, exc)
                time.sleep(0.01)

    def read(self):
        with self.frame_lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None

    def close(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if hasattr(self.cap, "close"):
            self.cap.close()


@dataclass
class _CameraEpisodeBuffer:
    timestamps_us: list[int] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)


@dataclass
class _ForceEpisodeBuffer:
    timestamps_us: list[int] = field(default_factory=list)
    relative_time_s: list[float] = field(default_factory=list)
    wrench_raw: list[np.ndarray] = field(default_factory=list)


@dataclass
class CameraEpisodeData:
    timestamp_us: np.ndarray
    frames: np.ndarray


@dataclass
class ForceEpisodeData:
    timestamp_us: np.ndarray
    relative_time_s: np.ndarray
    wrench_raw: np.ndarray
    wrench_filtered: np.ndarray


@dataclass
class MultiModalEpisodeData:
    teleop: EpisodeData
    cameras: dict[str, CameraEpisodeData]
    force_sensor: Optional[ForceEpisodeData] = None


class MultiModalDataCollector(FrankaDataCollector):
    """Extend FrankaDataCollector with RealSense and ATI collection."""

    def __init__(self, config: AppConfig, config_text: str = ""):
        super().__init__(
            relay_ip=config.teleop.relay_ip,
            relay_port=config.teleop.relay_port,
        )
        self.config = config
        self.config_text = config_text

        self._episode_lock = threading.Lock()
        self._episode_active = False
        self._camera_buffers: dict[str, _CameraEpisodeBuffer] = {}
        self._force_buffer: Optional[_ForceEpisodeBuffer] = None

        self._sensor_running = False
        self._sensor_threads: list[threading.Thread] = []
        self._camera_devices: dict[str, AsyncVideoCapture] = {}
        self._ft_sampler: Optional[HighPriorityFTSampler] = None
        self._last_force_rel_s = -1.0

# ######################
#         self.policy = xxxx
#         monitor_key = " space "
# #########################

    def connect(self, timeout: Optional[float] = None) -> bool:
        timeout = self.config.teleop.connect_timeout_s if timeout is None else timeout
        ok = super().connect(timeout=timeout)
        if ok:
            try:
                self._start_sensor_threads()
            except Exception:
                self._stop_sensor_threads()
                super().disconnect()
                raise
        else:
            super().disconnect()
        return ok

    def disconnect(self):
        self._stop_sensor_threads()
        super().disconnect()

    def get_camera_preview_frames(self, timeout_s: float = 5.0) -> dict[str, np.ndarray]:
        """Return one processed preview frame for each enabled camera."""
        enabled_cameras = {
            camera.name: camera
            for camera in self.config.cameras
            if camera.enabled
        }
        if not enabled_cameras:
            return {}

        previews: dict[str, np.ndarray] = {}
        deadline = time.monotonic() + timeout_s

        while time.monotonic() < deadline and len(previews) < len(enabled_cameras):
            latest_frames = self.get_latest_camera_frames()
            for camera_name, frame in latest_frames.items():
                previews.setdefault(camera_name, frame)

            if len(previews) < len(enabled_cameras):
                time.sleep(0.05)

        missing = sorted(set(enabled_cameras) - set(previews))
        if missing:
            raise RuntimeError(
                "Could not retrieve preview frames for cameras: "
                + ", ".join(missing)
            )

        return previews

    def get_latest_camera_frames(self) -> dict[str, np.ndarray]:
        """Return the latest processed frame for each enabled camera without waiting."""
        previews: dict[str, np.ndarray] = {}
        for camera_cfg in self.config.cameras:
            if not camera_cfg.enabled:
                continue
            capture = self._camera_devices.get(camera_cfg.name)
            if capture is None:
                continue
            frame = capture.read()
            if frame is None:
                continue
            previews[camera_cfg.name] = self._process_frame(camera_cfg, frame)
        return previews

    def start_episode(self):
        if self._ft_sampler is not None:
            self._ft_sampler.clear_buffer()
            self._last_force_rel_s = -1.0

        with self._episode_lock:
            self._camera_buffers = {
                camera.name: _CameraEpisodeBuffer()
                for camera in self.config.cameras
                if camera.enabled
            }
            self._force_buffer = (
                _ForceEpisodeBuffer() if self.config.force_sensor.enabled else None
            )
            self._episode_active = True
        super().start_episode()

    def stop_episode(self) -> Optional[MultiModalEpisodeData]:
        with self._episode_lock:
            self._episode_active = False
            camera_buffers = self._camera_buffers
            force_buffer = self._force_buffer
            self._camera_buffers = {}
            self._force_buffer = None

        teleop_episode = super().stop_episode()
        if teleop_episode is None:
            return None

        cameras = {}
        for camera_cfg in self.config.cameras:
            if not camera_cfg.enabled:
                continue
            buf = camera_buffers.get(camera_cfg.name, _CameraEpisodeBuffer())
            if buf.frames:
                frames = np.stack(buf.frames, axis=0)
            else:
                channels = 4 if camera_cfg.depth else 3
                if camera_cfg.output_size:
                    width, height = camera_cfg.output_size
                else:
                    width, height = camera_cfg.width, camera_cfg.height
                frames = np.zeros((0, height, width, channels), dtype=np.uint8)
            cameras[camera_cfg.name] = CameraEpisodeData(
                timestamp_us=np.asarray(buf.timestamps_us, dtype=np.int64),
                frames=frames,
            )

        force_episode = None
        if force_buffer is not None:
            raw = (
                np.asarray(force_buffer.wrench_raw, dtype=np.float64)
                if force_buffer.wrench_raw
                else np.zeros((0, 6), dtype=np.float64)
            )
            force_episode = ForceEpisodeData(
                timestamp_us=np.asarray(force_buffer.timestamps_us, dtype=np.int64),
                relative_time_s=np.asarray(force_buffer.relative_time_s, dtype=np.float64),
                wrench_raw=raw,
                wrench_filtered=self._filter_force_data(raw),
            )

        return MultiModalEpisodeData(
            teleop=teleop_episode,
            cameras=cameras,
            force_sensor=force_episode,
        )

    @staticmethod
    def _derive_gripper_state(
        gripper_action: np.ndarray,
        initial_state: int = 0,
    ) -> np.ndarray:
        """Derive dense gripper state from sparse edge events.

        State convention:
            0 = open
            1 = close

        Action convention:
            0 = none
            1 = OPEN fired
            2 = CLOSE fired
        """
        state = np.zeros_like(gripper_action, dtype=np.int8)
        current_state = int(initial_state)
        for i, action in enumerate(np.asarray(gripper_action, dtype=np.int8)):
            if action == 1:
                current_state = 0
            elif action == 2:
                current_state = 1
            state[i] = current_state
        return state

    @staticmethod
    def save_episode_hdf5(
        episode: MultiModalEpisodeData,
        path: str | Path,
        config_text: str = "",
    ):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with h5py.File(path, "w") as h5:
            h5.attrs["format"] = "factr_multimodal_episode/v2"
            h5.attrs["saved_at_us"] = int(time.time() * 1e6)

            if config_text:
                h5.create_dataset(
                    "config_yaml",
                    data=config_text,
                    dtype=h5py.string_dtype(encoding="utf-8"),
                )

            teleop_group = h5.create_group("teleop")
            teleop = episode.teleop
            gripper_state = MultiModalDataCollector._derive_gripper_state(
                teleop.gripper_action,
                initial_state=0,
            )
            teleop_group.create_dataset("q_cmd", data=teleop.q_cmd, compression="gzip")
            teleop_group.create_dataset("q_leader", data=teleop.q_leader, compression="gzip")
            teleop_group.create_dataset("dq_leader", data=teleop.dq_leader, compression="gzip")
            teleop_group.create_dataset("tau_leader", data=teleop.tau_leader, compression="gzip")
            teleop_group.create_dataset("q_follower", data=teleop.q_follower, compression="gzip")
            teleop_group.create_dataset("dq_follower", data=teleop.dq_follower, compression="gzip")
            teleop_group.create_dataset("tau_ext", data=teleop.tau_ext, compression="gzip")
            teleop_group.create_dataset("ee_pose", data=teleop.ee_pose, compression="gzip")
            teleop_group.create_dataset("gripper_action", data=teleop.gripper_action)
            teleop_group.create_dataset("gripper_state", data=gripper_state)
            teleop_group.create_dataset("timestamp_us", data=teleop.timestamp_us)

            cameras_group = h5.create_group("cameras")
            for camera_name, camera_data in episode.cameras.items():
                cam_group = cameras_group.create_group(camera_name)
                cam_group.create_dataset("timestamp_us", data=camera_data.timestamp_us)
                cam_group.create_dataset("frames", data=camera_data.frames, compression=None)

            if episode.force_sensor is not None:
                force_group = h5.create_group("force_sensor")
                force_group.create_dataset("timestamp_us", data=episode.force_sensor.timestamp_us)
                force_group.create_dataset("relative_time_s", data=episode.force_sensor.relative_time_s)
                force_group.create_dataset("wrench_raw", data=episode.force_sensor.wrench_raw)
                force_group.create_dataset(
                    "wrench_filtered",
                    data=episode.force_sensor.wrench_filtered,
                )

        logger.info("Saved episode to %s", path)

    def _start_sensor_threads(self):
        if self._sensor_running:
            return

        self._ensure_runtime_dependencies()
        self._init_cameras()
        self._init_ft_sensor()

        self._sensor_running = True
        self._sensor_threads = []

        for camera in self.config.cameras:
            if not camera.enabled:
                continue
            thread = threading.Thread(
                target=self._camera_loop,
                args=(camera,),
                daemon=True,
                name=f"camera-{camera.name}",
            )
            thread.start()
            self._sensor_threads.append(thread)

        if self.config.force_sensor.enabled and self._ft_sampler is not None:
            thread = threading.Thread(
                target=self._force_loop,
                args=(self.config.force_sensor,),
                daemon=True,
                name="force-sensor",
            )
            thread.start()
            self._sensor_threads.append(thread)

    def _stop_sensor_threads(self):
        self._sensor_running = False
        for thread in self._sensor_threads:
            thread.join(timeout=2.0)
        self._sensor_threads = []

        for camera in self._camera_devices.values():
            camera.close()
        self._camera_devices = {}

        if self._ft_sampler is not None:
            self._ft_sampler.stop(timeout=2.0)
            try:
                self._ft_sampler.ati.close()
            except Exception:
                pass
            self._ft_sampler = None

    def _ensure_runtime_dependencies(self):
        if cv2 is None and any(
            camera.enabled and camera.output_size is not None for camera in self.config.cameras
        ):
            raise RuntimeError(
                "OpenCV is required when camera output_size is configured."
            )
        if signal is None and self.config.force_sensor.enabled:
            raise RuntimeError(
                "scipy is required for ATI low-pass filtering."
            )

    def _init_cameras(self):
        for camera in self._camera_devices.values():
            camera.close()
        self._camera_devices = {}

        for camera in self.config.cameras:
            if not camera.enabled:
                continue
            rs_cap = RSCapture(
                name=camera.name,
                serial_number=camera.serial_number,
                dim=(camera.width, camera.height),
                fps=int(round(camera.fps)),
                depth=camera.depth,
                exposure=camera.exposure,
            )
            self._camera_devices[camera.name] = AsyncVideoCapture(rs_cap, name=camera.name)

        logger.info("Initialized %d RealSense cameras", len(self._camera_devices))

    def _init_ft_sensor(self):
        if not self.config.force_sensor.enabled:
            self._ft_sampler = None
            return

        sampling_interval = 1.0 / max(self.config.force_sensor.fps, 1e-6)
        self._ft_sampler = HighPriorityFTSampler(
            {"ip": self.config.force_sensor.ip, "test_times": self.config.force_sensor.test_times},
            sampling_interval=sampling_interval,
        )
        self._ft_sampler.start()
        self._last_force_rel_s = -1.0
        logger.info("Initialized ATI sampler at %.1f Hz", self.config.force_sensor.fps)

    def _camera_loop(self, camera: CameraConfig):
        interval_s = 1.0 / max(camera.fps, 1e-6)
        last_error_log = 0.0
        capture = self._camera_devices[camera.name]

        while self._sensor_running:
            loop_start = time.monotonic()
            with self._episode_lock:
                active = self._episode_active and camera.name in self._camera_buffers

            if active:
                try:
                    frame = capture.read()
                    if frame is not None:
                        processed = self._process_frame(camera, frame)
                        timestamp_us = int(time.time() * 1e6)
                        with self._episode_lock:
                            if self._episode_active and camera.name in self._camera_buffers:
                                buf = self._camera_buffers[camera.name]
                                buf.timestamps_us.append(timestamp_us)
                                buf.frames.append(processed)
                except Exception as exc:
                    now = time.monotonic()
                    if now - last_error_log > 5.0:
                        logger.warning("Camera %s read failed: %s", camera.name, exc)
                        last_error_log = now

            elapsed = time.monotonic() - loop_start
            target_sleep = interval_s if active else min(interval_s, 0.05)
            time.sleep(max(0.0, target_sleep - elapsed))

    def _force_loop(self, sensor: ForceSensorConfig):
        if self._ft_sampler is None:
            return

        sampling_interval = 1.0 / max(sensor.fps, 1e-6)
        poll_interval_s = max(0.001, min(0.01, sampling_interval / 2.0))
        last_error_log = 0.0

        while self._sensor_running:
            loop_start = time.monotonic()
            with self._episode_lock:
                active = self._episode_active and self._force_buffer is not None

            if active:
                try:
                    data = self._ft_sampler.get_data()
                    new_samples = []
                    for key, values in data.items():
                        rel_s = float(key)
                        if rel_s > self._last_force_rel_s:
                            new_samples.append((rel_s, np.asarray(values, dtype=np.float64)))
                    new_samples.sort(key=lambda item: item[0])

                    perf_to_wall_us = time.time() * 1e6 - time.perf_counter() * 1e6
                    init_time = self._ft_sampler.init_time
                    for rel_s, wrench in new_samples:
                        if init_time is None:
                            sample_timestamp_us = int(time.time() * 1e6)
                        else:
                            sample_perf_s = init_time + rel_s
                            sample_timestamp_us = int(perf_to_wall_us + sample_perf_s * 1e6)

                        with self._episode_lock:
                            if self._episode_active and self._force_buffer is not None:
                                self._force_buffer.timestamps_us.append(sample_timestamp_us)
                                self._force_buffer.relative_time_s.append(rel_s)
                                self._force_buffer.wrench_raw.append(wrench)
                        self._last_force_rel_s = rel_s
                except Exception as exc:
                    now = time.monotonic()
                    if now - last_error_log > 5.0:
                        logger.warning("Force sensor read failed: %s", exc)
                        last_error_log = now

            elapsed = time.monotonic() - loop_start
            target_sleep = poll_interval_s if active else min(poll_interval_s, 0.05)
            time.sleep(max(0.0, target_sleep - elapsed))

    def _process_frame(self, camera: CameraConfig, frame: np.ndarray) -> np.ndarray:
        processed = frame

        if camera.crop is not None:
            y0, y1, x0, x1 = camera.crop
            processed = processed[slice(y0, y1), slice(x0, x1)]

        if camera.output_size is not None:
            width, height = camera.output_size
            processed = cv2.resize(processed, (width, height))

        if processed.ndim == 3 and processed.shape[2] >= 3:
            rgb = processed[..., :3][..., ::-1]
            if processed.shape[2] > 3:
                processed = np.concatenate([rgb, processed[..., 3:]], axis=-1)
            else:
                processed = rgb

        return processed.copy()

    def _filter_force_data(self, raw: np.ndarray) -> np.ndarray:
        if raw.size == 0:
            return np.zeros((0, 6), dtype=np.float64)

        sensor_cfg = self.config.force_sensor
        fs = max(sensor_cfg.fps, 1e-6)
        cutoff = sensor_cfg.lowpass_cutoff_hz
        nyquist = fs / 2.0
        normalized_cutoff = min(max(cutoff / nyquist, 1e-6), 0.999)
        b, a = signal.butter(
            sensor_cfg.lowpass_order,
            normalized_cutoff,
            btype="low",
            analog=False,
        )

        filtered = np.zeros_like(raw)
        for axis in range(raw.shape[1]):
            filtered[:, axis] = signal.lfilter(b, a, raw[:, axis])
        return filtered
