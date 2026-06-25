#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
from scipy.spatial.transform import Rotation

try:
    import cv2
except ImportError:
    cv2 = None

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / 'factr_teleoperator' / 'src']:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from inference.genie_policy import GeniePolicy
from inference.ik_bridge import MuJoCoIKBridge, normalize_quaternion_xyzw
from inference.runtime import ObservationAdapter, RobotClient, SensorSuite, clip_joint_delta


FORCE_LABELS = ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']
PRED_COLOR = (0, 140, 255)
FEEDBACK_COLOR = (60, 180, 75)
GRID_COLOR = (220, 220, 220)
TEXT_COLOR = (35, 35, 35)
TITLE_BG = (246, 246, 246)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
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
            'h5py is required for reactive force recording. Install h5py or set recording.enabled: false.'
        ) from exc
    return h5py


def _next_episode_index(output_dir: Path, prefix: str) -> int:
    max_index = -1
    for path in output_dir.glob(f'{prefix}_*.h5'):
        remainder = path.stem[len(prefix) + 1:] if path.stem.startswith(f'{prefix}_') else ''
        index_str = remainder.split('_', 1)[0]
        try:
            max_index = max(max_index, int(index_str))
        except ValueError:
            continue
    return max_index + 1


def _next_episode_path(output_dir: Path, prefix: str, index: int) -> Path:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return output_dir / f'{prefix}_{index:04d}_{timestamp}.h5'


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
        out[idx, :chunk.shape[0]] = chunk
    return out, lengths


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
            print(f'Keyboard control disabled: {exc}')
            self.close()

    def poll(self) -> str:
        if not self.enabled or self._fd is None:
            return ''

        chunks: list[str] = []
        while True:
            readable, _, _ = select.select([self._fd], [], [], 0.0)
            if not readable:
                break
            data = os.read(self._fd, 32)
            if not data:
                break
            chunks.append(data.decode('utf-8', errors='ignore'))
        return ''.join(chunks)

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
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name='force-episode-recorder')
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
            'timestamp_us': timestamp_us,
            'relative_time_s': relative_time_s,
            'wrench_raw': raw,
            'wrench_filtered': filtered,
        }

    def _poll_loop(self) -> None:
        interval_s = 1.0 / max(float(getattr(self.sensors, 'force_sampling_hz', 120.0)), 1e-6)
        poll_interval_s = max(0.001, min(0.01, interval_s / 2.0))
        while self._running:
            self._poll_once()
            time.sleep(poll_interval_s)

    def _poll_once(self) -> None:
        sampler = getattr(self.sensors, 'ft_sampler', None)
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


class ReactiveEpisodeBuffer:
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
    ) -> None:
        self.control_timestamp_us.append(int(timestamp_us))
        self.control_step_index.append(int(step_index))
        self.control_policy_chunk_index.append(int(policy_chunk_index))
        self.control_policy_action_index.append(int(policy_action_index))
        self.control_policy_action_pose7.append(np.asarray(policy_action_pose7, dtype=np.float32).reshape(8).copy())
        self.control_policy_force_pred.append(np.asarray(policy_force_pred, dtype=np.float32).reshape(6).copy())


class ReactiveForceH5Writer:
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
        force_sensor: dict[str, np.ndarray],
        episode: ReactiveEpisodeBuffer,
        error_message: str = '',
    ) -> Path:
        h5py = _import_h5py()
        path = _next_episode_path(self.output_dir, self.prefix, self.next_index)
        self.next_index += 1
        save_start_time = time.perf_counter()

        action_chunks, chunk_len = _pad_chunks(episode.policy_action_chunks, 8)
        force_chunks, force_chunk_len = _pad_chunks(episode.policy_force_chunks, 6)
        control_timestamp_us = np.asarray(episode.control_timestamp_us, dtype=np.int64)

        with h5py.File(path, 'w') as h5:
            h5.attrs['format'] = 'factr_force_reactive_episode/v1'
            h5.attrs['saved_at_us'] = now_us()
            h5.attrs['episode_idx'] = int(episode_idx)
            h5.attrs['total_steps'] = int(total_steps)
            h5.attrs['episode_time_s'] = float(episode_time_s)
            h5.attrs['config_path'] = str(self.config_path)
            h5.attrs['task_name'] = str(self.config.get('genie', {}).get('domain_name', ''))
            h5.attrs['prompt'] = str(self.config.get('genie', {}).get('prompt', ''))
            h5.attrs['error_message'] = str(error_message)

            string_dtype = h5py.string_dtype(encoding='utf-8')
            h5.create_dataset('config_yaml', data=self.config_text, dtype=string_dtype)

            policy_group = h5.create_group('policy')
            policy_group.create_dataset(
                'observation_timestamp_us',
                data=np.asarray(episode.policy_observation_timestamp_us, dtype=np.int64),
            )
            policy_group.create_dataset(
                'inference_timestamp_us',
                data=np.asarray(episode.policy_inference_timestamp_us, dtype=np.int64),
            )
            policy_group.create_dataset('action_chunk_pose7', data=action_chunks, compression='gzip')
            policy_group.create_dataset('force_chunk_pred', data=force_chunks, compression='gzip')
            policy_group.create_dataset('chunk_len', data=chunk_len)
            policy_group.create_dataset('force_chunk_len', data=force_chunk_len)
            policy_group.create_dataset(
                'prompt',
                data=str(self.config.get('genie', {}).get('prompt', '')),
                dtype=string_dtype,
            )

            control_group = h5.create_group('control')
            control_group.create_dataset('timestamp_us', data=control_timestamp_us)
            control_group.create_dataset('step_index', data=np.asarray(episode.control_step_index, dtype=np.int64))
            control_group.create_dataset(
                'policy_chunk_index',
                data=np.asarray(episode.control_policy_chunk_index, dtype=np.int64),
            )
            control_group.create_dataset(
                'policy_action_index',
                data=np.asarray(episode.control_policy_action_index, dtype=np.int64),
            )
            control_group.create_dataset(
                'policy_action_pose7',
                data=_stack_or_empty(episode.control_policy_action_pose7, (8,), np.float32),
                compression='gzip',
            )
            control_group.create_dataset(
                'policy_force_pred',
                data=_stack_or_empty(episode.control_policy_force_pred, (6,), np.float32),
                compression='gzip',
            )

            force_group = h5.create_group('force_sensor')
            force_group.create_dataset('timestamp_us', data=force_sensor['timestamp_us'])
            force_group.create_dataset('relative_time_s', data=force_sensor['relative_time_s'])
            force_group.create_dataset('wrench_raw', data=force_sensor['wrench_raw'], compression='gzip')
            force_group.create_dataset('wrench_filtered', data=force_sensor['wrench_filtered'], compression='gzip')

        elapsed = time.perf_counter() - save_start_time
        print(f'Finished writing reactive force recording {path} in {elapsed:.1f}s')
        return path


class ChunkFigureSaver:
    def __init__(self, save_dir: Path, image_camera_name: str = 'side_1'):
        if cv2 is None:
            raise RuntimeError('OpenCV is required for saving force comparison figures')

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.image_camera_name = str(image_camera_name)

    def save(
        self,
        step: int,
        predicted_force: np.ndarray,
        feedback_force: np.ndarray,
        image_rgb: np.ndarray | None,
    ) -> Path:
        predicted_force = np.asarray(predicted_force, dtype=np.float32).reshape(-1, 6)
        feedback_force = np.asarray(feedback_force, dtype=np.float32).reshape(-1, 6)
        if predicted_force.shape != feedback_force.shape:
            raise ValueError(
                f'Predicted and feedback force chunks must have the same shape, got '
                f'{predicted_force.shape} vs {feedback_force.shape}'
            )

        error = predicted_force - feedback_force
        mean_force_mae = float(np.mean(np.abs(error[:, :3])))
        mean_torque_mae = float(np.mean(np.abs(error[:, 3:])))
        mean_force_l2 = float(np.mean(np.linalg.norm(error[:, :3], axis=1)))
        mean_torque_l2 = float(np.mean(np.linalg.norm(error[:, 3:], axis=1)))

        canvas = np.full((1180, 1820, 3), 250, dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, 112), TITLE_BG, thickness=-1)
        cv2.putText(
            canvas,
            f'Force Comparison | step={step} | chunk_len={predicted_force.shape[0]}',
            (36, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            (
                f'mean F MAE={mean_force_mae:.4f} | mean T MAE={mean_torque_mae:.4f} | '
                f'mean |F err|={mean_force_l2:.4f} | mean |T err|={mean_torque_l2:.4f}'
            ),
            (36, 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )

        image_rect = (36, 148, 676, 1020)
        self._draw_image_panel(canvas, image_rect, image_rgb, self.image_camera_name)

        grid_x0 = 730
        grid_y0 = 148
        plot_width = 340
        plot_height = 420
        gap_x = 24
        gap_y = 24

        for idx, label in enumerate(FORCE_LABELS):
            row = idx // 3
            col = idx % 3
            x0 = grid_x0 + col * (plot_width + gap_x)
            y0 = grid_y0 + row * (plot_height + gap_y)
            rect = (x0, y0, x0 + plot_width, y0 + plot_height)
            self._draw_force_panel(
                canvas=canvas,
                rect=rect,
                predicted=predicted_force[:, idx],
                feedback=feedback_force[:, idx],
                label=label,
            )

        legend_y = 1128
        cv2.line(canvas, (760, legend_y), (806, legend_y), PRED_COLOR, 4, cv2.LINE_AA)
        cv2.putText(canvas, 'pred', (816, legend_y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, TEXT_COLOR, 1, cv2.LINE_AA)
        cv2.line(canvas, (930, legend_y), (976, legend_y), FEEDBACK_COLOR, 4, cv2.LINE_AA)
        cv2.putText(canvas, 'feedback', (986, legend_y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, TEXT_COLOR, 1, cv2.LINE_AA)

        save_path = self.save_dir / f'{step}步.png'
        if not cv2.imwrite(str(save_path), canvas):
            raise RuntimeError(f'Failed to save figure to {save_path}')
        return save_path

    def _draw_image_panel(
        self,
        canvas: np.ndarray,
        rect: tuple[int, int, int, int],
        image_rgb: np.ndarray | None,
        title: str,
    ) -> None:
        x0, y0, x1, y1 = rect
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (180, 180, 180), 1)
        cv2.putText(canvas, title, (x0 + 14, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.78, TEXT_COLOR, 2, cv2.LINE_AA)

        inner_left = x0 + 16
        inner_right = x1 - 16
        inner_top = y0 + 46
        inner_bottom = y1 - 16
        target_w = inner_right - inner_left
        target_h = inner_bottom - inner_top

        if image_rgb is None or image_rgb.size == 0:
            placeholder = np.full((target_h, target_w, 3), 235, dtype=np.uint8)
            cv2.putText(
                placeholder,
                'No image',
                (target_w // 2 - 70, target_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (110, 110, 110),
                2,
                cv2.LINE_AA,
            )
            canvas[inner_top:inner_bottom, inner_left:inner_right] = placeholder
            return

        image_bgr = image_rgb[..., ::-1].copy()
        fitted = self._fit_image(image_bgr, target_w, target_h)
        canvas[inner_top:inner_bottom, inner_left:inner_right] = fitted

    @staticmethod
    def _fit_image(image_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        image_h, image_w = image_bgr.shape[:2]
        if image_h <= 0 or image_w <= 0:
            return np.full((target_h, target_w, 3), 235, dtype=np.uint8)

        scale = min(target_w / image_w, target_h / image_h)
        resized_w = max(1, int(round(image_w * scale)))
        resized_h = max(1, int(round(image_h * scale)))
        resized = cv2.resize(image_bgr, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        canvas = np.full((target_h, target_w, 3), 235, dtype=np.uint8)
        x0 = (target_w - resized_w) // 2
        y0 = (target_h - resized_h) // 2
        canvas[y0:y0 + resized_h, x0:x0 + resized_w] = resized
        return canvas

    def _draw_force_panel(
        self,
        canvas: np.ndarray,
        rect: tuple[int, int, int, int],
        predicted: np.ndarray,
        feedback: np.ndarray,
        label: str,
    ) -> None:
        x0, y0, x1, y1 = rect
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (180, 180, 180), 1)
        cv2.putText(canvas, label, (x0 + 12, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, TEXT_COLOR, 2, cv2.LINE_AA)

        predicted = np.asarray(predicted, dtype=np.float32).reshape(-1)
        feedback = np.asarray(feedback, dtype=np.float32).reshape(-1)
        err = predicted - feedback
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(np.square(err))))
        cv2.putText(
            canvas,
            f'mae={mae:.3f} rmse={rmse:.3f}',
            (x0 + 78, y0 + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )

        inner_left = x0 + 52
        inner_right = x1 - 16
        inner_top = y0 + 46
        inner_bottom = y1 - 34

        all_values = np.concatenate([predicted, feedback], axis=0)
        vmin = float(np.min(all_values))
        vmax = float(np.max(all_values))
        if abs(vmax - vmin) < 1e-6:
            pad = max(0.1, abs(vmax) * 0.1 + 0.1)
        else:
            pad = 0.12 * (vmax - vmin)
        vmin -= pad
        vmax += pad

        if vmin <= 0.0 <= vmax:
            y_zero = self._map_y(0.0, vmin, vmax, inner_top, inner_bottom)
            cv2.line(canvas, (inner_left, y_zero), (inner_right, y_zero), GRID_COLOR, 1, cv2.LINE_AA)

        cv2.putText(canvas, f'{vmax:.2f}', (x0 + 6, inner_top + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_COLOR, 1, cv2.LINE_AA)
        cv2.putText(canvas, f'{vmin:.2f}', (x0 + 6, inner_bottom + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_COLOR, 1, cv2.LINE_AA)
        cv2.putText(canvas, '0', (inner_left - 3, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_COLOR, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f'{predicted.shape[0] - 1}',
            (inner_right - 28, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )

        pred_points = self._series_to_points(predicted, vmin, vmax, inner_left, inner_right, inner_top, inner_bottom)
        feedback_points = self._series_to_points(feedback, vmin, vmax, inner_left, inner_right, inner_top, inner_bottom)
        if len(pred_points) >= 2:
            cv2.polylines(canvas, [pred_points], False, PRED_COLOR, 2, cv2.LINE_AA)
        if len(feedback_points) >= 2:
            cv2.polylines(canvas, [feedback_points], False, FEEDBACK_COLOR, 2, cv2.LINE_AA)

    @staticmethod
    def _map_y(value: float, vmin: float, vmax: float, top: int, bottom: int) -> int:
        if vmax <= vmin:
            return (top + bottom) // 2
        alpha = (value - vmin) / (vmax - vmin)
        alpha = min(max(alpha, 0.0), 1.0)
        return int(round(bottom - alpha * (bottom - top)))

    def _series_to_points(
        self,
        values: np.ndarray,
        vmin: float,
        vmax: float,
        left: int,
        right: int,
        top: int,
        bottom: int,
    ) -> np.ndarray:
        if values.size == 0:
            return np.zeros((0, 2), dtype=np.int32)
        if values.size == 1:
            xs = np.asarray([(left + right) // 2], dtype=np.int32)
        else:
            xs = np.linspace(left, right, values.size).astype(np.int32)
        ys = np.asarray([self._map_y(float(v), vmin, vmax, top, bottom) for v in values], dtype=np.int32)
        return np.stack([xs, ys], axis=1)


class GenieForceCompareInferenceRunner:
    def __init__(self, config: dict[str, Any], config_path: str | Path):
        self.config = config
        self.config_path = Path(config_path).resolve()
        self.config_dir = self.config_path.parent

        self.franka_cfg = config.get('franka', {})
        self.genie_cfg = config.get('genie', {})
        self.inference_cfg = config.get('inference', {})
        self.robot_cfg = config.get('robot', {})
        self.ik_cfg = config.get('ik', {})
        self.sensors_cfg = config.get('sensors', {})
        self.force_compare_cfg = config.get('force_compare', {})
        self.recording_cfg = config.get('recording', {})

        self.max_steps = int(self.inference_cfg.get('max_steps', 500))
        self.num_episodes = int(self.inference_cfg.get('num_episodes', 1))
        self.control_hz = float(self.inference_cfg.get('control_hz', self.franka_cfg.get('hz', 10)))
        self.action_execution_mode = self.inference_cfg.get('action_execution_mode', 'partial')
        self.action_execution_steps = int(self.inference_cfg.get('action_execution_steps', 2))
        self.temporal_ensemble_exp = float(self.inference_cfg.get('temporal_ensemble_exp', 0.01))
        self.use_ft_data = bool(self.inference_cfg.get('use_ft_data', True))
        max_joint_delta = self.inference_cfg.get('max_joint_delta', 0.08)
        self.max_joint_delta = None if max_joint_delta is None else float(max_joint_delta)
        self.reset_before_start = bool(self.franka_cfg.get('reset_before_start', True))
        self.reset_duration_s = float(self.robot_cfg.get('reset_duration_s', 3.0))
        self.warmup_seconds = float(self.robot_cfg.get('warmup_seconds', 0.5))
        self.camera_order = list(self.genie_cfg.get('camera_order', ['wrist', 'side_1', 'side_2']))
        self.action_dim = int(self.genie_cfg.get('action_dim', 8))
        if self.action_dim < 8:
            raise ValueError(f'Expected Genie action_dim >= 8, got {self.action_dim}')

        self.force_response_key = str(self.force_compare_cfg.get('response_force_key', 'force'))
        self.feedback_reduce = str(self.force_compare_cfg.get('feedback_reduce', 'mean')).lower()
        self.image_camera_name = str(self.force_compare_cfg.get('image_camera_name', 'side_1'))
        self.reactive_step = max(1, int(self.force_compare_cfg.get('reactive_step', 10)))
        self.reactive_force_error_ema_alpha = float(
            self.force_compare_cfg.get('reactive_force_error_ema_alpha', 0.2)
        )
        if not 0.0 < self.reactive_force_error_ema_alpha <= 1.0:
            raise ValueError(
                'force_compare.reactive_force_error_ema_alpha must be in the range (0, 1]'
            )
        self.reactive_force_to_velocity_gain = float(
            self.force_compare_cfg.get(
                'reactive_force_to_velocity_gain',
                self.force_compare_cfg.get('force_to_velocity_gain', 0.01),
            )
        )
        self.reactive_delta_clip_m = abs(float(self.force_compare_cfg.get('reactive_delta_clip_m', 0.002)))
        self.reactive_force_error_threshold_n = abs(
            float(self.force_compare_cfg.get('reactive_force_error_threshold_n', 0.5))
        )
        self.reactive_actual_fz_threshold_n = abs(
            float(self.force_compare_cfg.get('reactive_actual_fz_threshold_n', 1.0))
        )
        transition_matrix_cfg = self.force_compare_cfg.get(
            'transition_matrix',
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        )
        self.transition_matrix = np.asarray(transition_matrix_cfg, dtype=np.float32)
        if self.transition_matrix.shape != (3, 3):
            raise ValueError(
                f'Expected force_compare.transition_matrix to have shape [3, 3], got {self.transition_matrix.shape}'
            )
        save_dir = resolve_path(self.force_compare_cfg.get('save_dir', 'figs'), self.config_dir)
        if save_dir is None:
            raise ValueError('force_compare.save_dir is required')
        self.figure_saver = ChunkFigureSaver(save_dir=save_dir, image_camera_name=self.image_camera_name)
        self.recording_enabled = bool(self.recording_cfg.get('enabled', True))
        self.h5_writer: ReactiveForceH5Writer | None = None
        if self.recording_enabled:
            domain_name = str(self.genie_cfg.get('domain_name') or self.config_path.stem)
            output_default = ROOT / 'inference' / 'recordings' / domain_name
            output_dir = resolve_path(self.recording_cfg.get('output_dir', output_default), self.config_dir)
            if output_dir is None:
                raise ValueError('recording.output_dir could not be resolved')
            config_text = self.config_path.read_text(encoding='utf-8')
            self.h5_writer = ReactiveForceH5Writer(
                output_dir=output_dir,
                prefix=str(self.recording_cfg.get('prefix', 'force_reactive')),
                config_text=config_text,
                config_path=self.config_path,
                config=config,
            )

        self.stop_requested = False
        self.end_episode_requested = False
        self.action_buffer: list[tuple[np.ndarray, np.ndarray]] = []
        self.last_q_target: np.ndarray | None = None
        self._reactive_fz_error_ema: float | None = None
        self._active_force_recorder: ForceEpisodeRecorder | None = None
        self.keyboard = KeyboardController()
        self._ensemble_force_warning_printed = False

        teleop_config_default = ROOT / 'factr_teleoperator' / 'src' / 'factr_teleop' / 'configs' / 'franka_real.yaml'
        teleop_config_path = resolve_path(self.robot_cfg.get('teleop_config_path', teleop_config_default), self.config_dir)
        if teleop_config_path is None:
            raise ValueError('robot.teleop_config_path is required')

        xml_default = ROOT / 'factr_teleoperator' / 'franka_fr3' / 'fr3_with_hand.xml'
        xml_path = resolve_path(self.ik_cfg.get('xml_path', xml_default), self.config_dir)
        if xml_path is None:
            raise ValueError('ik.xml_path is required')

        self.sensors = SensorSuite(
            camera_order=self.camera_order,
            camera_configs=self.sensors_cfg.get('realsense_cameras'),
            ati_config=self.sensors_cfg.get('ati_config'),
            image_crops=self.sensors_cfg.get('image_crop'),
            force_sampling_hz=float(self.sensors_cfg.get('force_sampling_hz', 120.0)),
            force_cutoff_hz=float(self.sensors_cfg.get('force_cutoff_hz', 10.0)),
            force_lowpass_order=int(self.sensors_cfg.get('force_lowpass_order', 2)),
            force_chunk_size=int(self.sensors_cfg.get('force_chunk_size', 60)),
            display_image=False,
        )
        self.robot = RobotClient(
            teleop_config_path=teleop_config_path,
            control_hz=self.control_hz,
            reset_joint_positions=self.robot_cfg.get('reset_joint_positions'),
            disconnect_timeout_s=float(self.robot_cfg.get('disconnect_timeout_s', 1.0)),
            initial_gripper_state=float(self.robot_cfg.get('initial_gripper_state', 0.0)),
            open_threshold=float(self.robot_cfg.get('open_threshold', 0.6)),
            close_threshold=float(self.robot_cfg.get('close_threshold', 0.4)),
            open_if_above_threshold=bool(self.robot_cfg.get('open_if_above_threshold', True)),
        )
        self.robot.wait_for_state(timeout_s=float(self.robot_cfg.get('wait_for_state_timeout_s', 10.0)))
        self.adapter = ObservationAdapter()
        self.ik = MuJoCoIKBridge(
            xml_path=str(xml_path),
            frame_type=self.ik_cfg.get('frame_type', 'body'),
            frame_name=self.ik_cfg.get('frame_name', 'hand'),
            keyframe=self.ik_cfg.get('keyframe'),
            joint_names=self.ik_cfg.get('joint_names'),
            max_iters=int(self.ik_cfg.get('max_iters', 80)),
            damping=float(self.ik_cfg.get('damping', 0.03)),
            step_size=float(self.ik_cfg.get('step_size', 0.7)),
            position_tolerance=float(self.ik_cfg.get('position_tolerance', 0.003)),
            rotation_tolerance=float(self.ik_cfg.get('rotation_tolerance', 0.08)),
            position_weight=float(self.ik_cfg.get('position_weight', 1.0)),
            rotation_weight=float(self.ik_cfg.get('rotation_weight', 0.35)),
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
            if key == 'n':
                if not self.end_episode_requested:
                    print('Keyboard: ending current episode after current chunk.')
                self.request_next_episode()
            elif key == 'q':
                if not self.stop_requested:
                    print('Keyboard: stopping after current chunk.')
                self.request_stop()

    def _build_policy_observation(self) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        robot_obs = self.robot.get_observation()
        images = self.sensors.get_images()
        state = self.adapter.build_state(robot_obs)
        genie_obs = self.policy.prepare_observation(state=state, images=images)
        if self.use_ft_data:
            genie_obs['ee_ft'] = self.sensors.get_wrench_filtered_chunk()
        # print(genie_obs['ee_ft'])
        return robot_obs.q.copy(), genie_obs, images

    def _normalize_action_chunk(self, actions: np.ndarray) -> np.ndarray:
        actions = np.array(actions, dtype=np.float32, copy=True)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[1] < 8:
            raise ValueError(f'Expected Genie action chunk dim >= 8, got {actions.shape}')
        if actions.shape[1] > 8:
            actions = actions[:, :8].copy()
        return actions

    def _normalize_predicted_force_chunk(self, response: dict[str, Any], expected_steps: int) -> np.ndarray:
        if self.force_response_key not in response:
            available = ', '.join(sorted(response.keys()))
            raise KeyError(
                f"Policy response missing force key {self.force_response_key!r}. Available keys: {available}"
            )

        predicted_force = np.asarray(response[self.force_response_key], dtype=np.float32)
        if predicted_force.ndim == 1:
            if predicted_force.size == 6:
                predicted_force = predicted_force[None, :]
            elif predicted_force.size % 6 == 0:
                predicted_force = predicted_force.reshape(-1, 6)
            else:
                raise ValueError(
                    f'Expected predicted force to be reshapeable to [N, 6], got shape {predicted_force.shape}'
                )
        if predicted_force.ndim != 2 or predicted_force.shape[1] != 6:
            raise ValueError(f'Expected predicted force chunk to have shape [N, 6], got {predicted_force.shape}')
        if predicted_force.shape[0] > expected_steps:
            predicted_force = predicted_force[:expected_steps]
        if predicted_force.shape[0] != expected_steps:
            raise ValueError(
                f'Expected predicted force chunk to have {expected_steps} steps, got {predicted_force.shape[0]}'
            )
        return predicted_force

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
            elif self.feedback_reduce == 'last':
                sample = segment[-1]
            elif self.feedback_reduce == 'median':
                sample = np.median(segment, axis=0)
            else:
                sample = segment.mean(axis=0)

            reduced.append(np.asarray(sample, dtype=np.float32).reshape(6))

        return np.stack(reduced, axis=0).astype(np.float32, copy=False)

    def _compute_reactive_tool_delta(
        self,
        force_error_chunk: np.ndarray,
        feedback_force_chunk: np.ndarray,
    ) -> np.ndarray:
        force_error_chunk = np.asarray(force_error_chunk, dtype=np.float32).reshape(-1, 6)
        feedback_force_chunk = np.asarray(feedback_force_chunk, dtype=np.float32).reshape(-1, 6)
        if force_error_chunk.size == 0 or feedback_force_chunk.size == 0:
            return np.zeros(3, dtype=np.float32)

        force_error_fz = float(force_error_chunk[-1, 2])
        actual_fz = float(feedback_force_chunk[-1, 2])
        if self._reactive_fz_error_ema is None:
            self._reactive_fz_error_ema = force_error_fz
        else:
            alpha = self.reactive_force_error_ema_alpha
            self._reactive_fz_error_ema = (
                alpha * force_error_fz + (1.0 - alpha) * self._reactive_fz_error_ema
            )

        if (
            abs(self._reactive_fz_error_ema) <= self.reactive_force_error_threshold_n
            and abs(actual_fz) <= self.reactive_actual_fz_threshold_n
        ):
            return np.zeros(3, dtype=np.float32)

        delta_fz = self._reactive_fz_error_ema * self.reactive_force_to_velocity_gain / self.control_hz

        print(delta_fz)
        delta_fz = float(np.clip(delta_fz, -self.reactive_delta_clip_m, self.reactive_delta_clip_m))
        delta_force_frame = np.asarray([0.0, 0.0, delta_fz], dtype=np.float32)
        delta_tool = self.transition_matrix @ delta_force_frame
        return np.asarray(delta_tool, dtype=np.float32).reshape(3)

    def _apply_reactive_position_correction(
        self,
        action_chunk: np.ndarray,
        start_idx: int,
        delta_tool: np.ndarray,
    ) -> None:
        delta_tool = np.asarray(delta_tool, dtype=np.float32).reshape(3)
        if start_idx >= action_chunk.shape[0] or not np.any(np.abs(delta_tool) > 0.0):
            return

        for future_idx in range(start_idx, action_chunk.shape[0]):
            quat = normalize_quaternion_xyzw(action_chunk[future_idx, 3:7])
            rotation = Rotation.from_quat(quat).as_matrix().astype(np.float32)
            delta_base = rotation @ delta_tool
            # if future_idx == start_idx:
            #     import pdb; pdb.set_trace()
            # print('delta base:',delta_base)
            action_chunk[future_idx, :3] -= delta_base.astype(np.float32, copy=False)

    def _temporal_ensemble_action(self, new_actions: np.ndarray, step_in_chunk: int) -> np.ndarray:
        chunk_size = new_actions.shape[0]
        k = np.arange(chunk_size, dtype=np.float32)
        weights = np.exp(-self.temporal_ensemble_exp * k).astype(np.float32)
        self.action_buffer.append((new_actions, weights))
        max_lookback = 10
        if len(self.action_buffer) > max_lookback:
            self.action_buffer = self.action_buffer[-max_lookback:]

        action_sum = np.zeros(new_actions.shape[1], dtype=np.float32)
        weight_sum = 0.0
        for chunk_idx, (actions, chunk_weights) in enumerate(self.action_buffer):
            steps_since_chunk = len(self.action_buffer) - 1 - chunk_idx
            action_idx = step_in_chunk + steps_since_chunk * self.action_execution_steps
            if 0 <= action_idx < len(actions):
                action_sum += actions[action_idx] * chunk_weights[action_idx]
                weight_sum += float(chunk_weights[action_idx])

        if weight_sum > 0.0:
            return action_sum / weight_sum
        return self.action_buffer[-1][0][step_in_chunk]

    def _execute_action(self, action: np.ndarray) -> dict[str, float | bool]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        target_pose7 = action[:7]
        target_gripper = float(action[7])

        robot_obs = self.robot.get_observation()
        q_seed = robot_obs.q if self.last_q_target is None else self.last_q_target
        ik_result = self.ik.solve(target_pose7, q_seed)

        if ik_result.success:
            q_target = ik_result.q_target
        else:
            q_target = robot_obs.q.copy()

        q_target = clip_joint_delta(q_target, robot_obs.q, self.max_joint_delta)
        self.robot.send_joint_command(q_target)
        self.robot.update_gripper_state(target_gripper)
        self.last_q_target = q_target.astype(np.float32, copy=False)

        time.sleep(1.0/self.control_hz-0.004)

        return {
            'ik_success': bool(ik_result.success),
            'position_error': float(ik_result.position_error),
            'rotation_error': float(ik_result.rotation_error),
        }

    def _reset_robot_if_needed(self) -> None:
        if not self.reset_before_start:
            return
        q_reset = self.robot.get_default_reset_joint_positions()
        if q_reset is None:
            print('Reset skipped: no robot.reset_joint_positions or initial_match_joint_pos configured')
            return
        print('Moving robot to reset joint positions...')
        self.robot.move_to_joint_positions(q_reset, duration_s=self.reset_duration_s)

    def run_episode(self, episode_idx: int) -> dict[str, Any]:
        print('\n' + '=' * 50)
        print(f'Episode {episode_idx + 1}')
        print('=' * 50)

        self._reset_robot_if_needed()
        self.robot.warmup_current_state(duration_s=self.warmup_seconds)
        self.sensors.clear_ft_buffer()
        self.policy.reset()
        self.action_buffer.clear()
        self.last_q_target = None
        self._reactive_fz_error_ema = None
        self.end_episode_requested = False

        step = 0
        ik_failures = 0
        saved_figures = 0
        position_errors: list[float] = []
        rotation_errors: list[float] = []
        force_error_chunks: list[np.ndarray] = []
        episode = ReactiveEpisodeBuffer()
        force_recorder: ForceEpisodeRecorder | None = None
        saved_recording_path: Path | None = None
        episode_start_time = time.perf_counter()
        if self.recording_enabled:
            force_recorder = ForceEpisodeRecorder(self.sensors)
            force_recorder.start_episode()
            self._active_force_recorder = force_recorder

        while step < self.max_steps and not self.stop_requested and not self.end_episode_requested:
            self._poll_keyboard()
            if self.stop_requested or self.end_episode_requested:
                break

            if not self.robot.is_connected():
                raise RuntimeError('Lost connection to franka_server')

            _, genie_obs, images = self._build_policy_observation()
            observation_timestamp_us = now_us()
            side_image = images.get(self.image_camera_name)
            response = self.policy.infer_with_response(genie_obs, self.use_ft_data)
            action_chunk = self._normalize_action_chunk(response['actions'])
            predicted_force_chunk = self._normalize_predicted_force_chunk(response, action_chunk.shape[0])
            policy_chunk_index = episode.record_policy_chunk(
                observation_timestamp_us=observation_timestamp_us,
                inference_timestamp_us=now_us(),
                action_chunk=action_chunk,
                force_chunk=predicted_force_chunk,
            )

            if self.action_execution_mode == 'full':
                num_actions = action_chunk.shape[0]
            elif self.action_execution_mode in {'partial', 'ensemble'}:
                num_actions = min(self.action_execution_steps, action_chunk.shape[0])
                if self.action_execution_mode == 'ensemble' and not self._ensemble_force_warning_printed:
                    print('Warning: ensemble mode blends actions, force alignment is approximate.')
                    self._ensemble_force_warning_printed = True
            else:
                raise ValueError(f'Unknown action_execution_mode: {self.action_execution_mode}')

            executed_steps = 0
            action_idx = 0
            force_feedback_chunks=[]
            while action_idx < num_actions:
                if self.stop_requested or step >= self.max_steps:
                    break
                window_end = min(action_idx + self.reactive_step, num_actions)
                window_start = action_idx
                # self.sensors.clear_ft_buffer()

                window_executed_steps = 0
                for window_action_idx in range(window_start, window_end):
                    if self.stop_requested or step >= self.max_steps:
                        break
                    if self.action_execution_mode == 'ensemble':
                        action = self._temporal_ensemble_action(action_chunk, window_action_idx)
                        policy_action_index = -1
                    else:
                        action = action_chunk[window_action_idx]
                        policy_action_index = window_action_idx

                    force_pred = predicted_force_chunk[min(window_action_idx, predicted_force_chunk.shape[0] - 1)]
                    command_timestamp_us = now_us()
                    stats = self._execute_action(action)
                    episode.record_control_step(
                        timestamp_us=command_timestamp_us,
                        step_index=step,
                        policy_chunk_index=policy_chunk_index,
                        policy_action_index=policy_action_index,
                        policy_action_pose7=action,
                        policy_force_pred=force_pred,
                    )
                    position_errors.append(float(stats['position_error']))
                    rotation_errors.append(float(stats['rotation_error']))
                    if not bool(stats['ik_success']):
                        ik_failures += 1
                    step += 1
                    executed_steps += 1
                    window_executed_steps += 1

                if window_executed_steps == 0:
                    break

                feedback_history = self.sensors.get_wrench_filtered_history()[-int(window_executed_steps * 4):]
                feedback_force_chunk = self._resample_feedback_force_history(feedback_history, window_executed_steps)
                predicted_force_window = predicted_force_chunk[window_start:window_start + window_executed_steps]
                force_error_chunk = predicted_force_window - feedback_force_chunk
                force_error_chunks.append(force_error_chunk.astype(np.float32, copy=False))
                force_feedback_chunks.append(feedback_force_chunk.astype(np.float32, copy=False))

                future_start_idx = window_start + window_executed_steps
                delta_tool = self._compute_reactive_tool_delta(force_error_chunk, feedback_force_chunk)
                if future_start_idx < num_actions:
                    # print(delta_tool)
                    self._apply_reactive_position_correction(action_chunk, future_start_idx, delta_tool)

                action_idx = future_start_idx

            if executed_steps == 0:
                continue
            
            force_feedback_all = np.concatenate(force_feedback_chunks, axis=0)

            save_path = self.figure_saver.save(
                step=step,
                predicted_force=predicted_force_chunk,
                feedback_force=force_feedback_all,
                image_rgb=side_image,
            )

            elapsed = time.perf_counter() - episode_start_time
            force_error_all = np.concatenate(force_error_chunks, axis=0)
            last_force_err = force_error_chunk[-1]
            last_force_err_l2 = float(np.linalg.norm(last_force_err[:3]))
            last_torque_err_l2 = float(np.linalg.norm(last_force_err[3:]))
            mean_force_mae = float(np.mean(np.abs(force_error_all[:, :3])))
            mean_torque_mae = float(np.mean(np.abs(force_error_all[:, 3:])))
            last_pos_error = position_errors[-1] if position_errors else float('nan')
            last_rot_error = rotation_errors[-1] if rotation_errors else float('nan')

            print(
                f'Steps: {step}/{self.max_steps} | '
                f'IK failures: {ik_failures} | '
                f'last pos err: {last_pos_error:.4f} m | '
                f'last rot err: {last_rot_error:.4f} rad | '
                f'last |F err|: {last_force_err_l2:.4f} | '
                f'last |T err|: {last_torque_err_l2:.4f} | '
                f'mean F MAE: {mean_force_mae:.4f} | '
                f'mean T MAE: {mean_torque_mae:.4f} | '
                f'time: {elapsed:.1f}s'
            )

        if self.recording_enabled and force_recorder is not None and self.h5_writer is not None:
            force_sensor = force_recorder.stop_episode()
            self._active_force_recorder = None
            saved_recording_path = self.h5_writer.save(
                episode_idx=episode_idx,
                total_steps=step,
                episode_time_s=time.perf_counter() - episode_start_time,
                force_sensor=force_sensor,
                episode=episode,
            )
            print(f'Saved reactive force recording to {saved_recording_path}')

        episode_time = time.perf_counter() - episode_start_time
        if force_error_chunks:
            force_error_all = np.concatenate(force_error_chunks, axis=0)
            mean_force_mae = float(np.mean(np.abs(force_error_all[:, :3])))
            mean_torque_mae = float(np.mean(np.abs(force_error_all[:, 3:])))
            mean_force_l2 = float(np.mean(np.linalg.norm(force_error_all[:, :3], axis=1)))
            mean_torque_l2 = float(np.mean(np.linalg.norm(force_error_all[:, 3:], axis=1)))
        else:
            mean_force_mae = float('nan')
            mean_torque_mae = float('nan')
            mean_force_l2 = float('nan')
            mean_torque_l2 = float('nan')

        return {
            'episode_idx': episode_idx,
            'total_steps': step,
            'episode_time': episode_time,
            'ik_failures': ik_failures,
            'saved_figures': saved_figures,
            'mean_position_error': float(np.mean(position_errors)) if position_errors else float('nan'),
            'mean_rotation_error': float(np.mean(rotation_errors)) if rotation_errors else float('nan'),
            'mean_force_mae': mean_force_mae,
            'mean_torque_mae': mean_torque_mae,
            'mean_force_l2': mean_force_l2,
            'mean_torque_l2': mean_torque_l2,
            'saved_recording_path': str(saved_recording_path) if saved_recording_path is not None else '',
        }

    def run(self) -> list[dict[str, Any]]:
        print(f'Starting force-compare inference for {self.num_episodes} episode(s)')
        print(f'Saving chunk figures to {self.figure_saver.save_dir}')
        if self.h5_writer is not None:
            print(f'Saving reactive force recordings to {self.h5_writer.output_dir}')
        if self.keyboard.enabled:
            print('Keyboard controls: press n to end current episode after this chunk, q to stop the run after this chunk.')
        stats_all: list[dict[str, Any]] = []
        for episode_idx in range(self.num_episodes):
            if self.stop_requested:
                break
            try:
                stats = self.run_episode(episode_idx)
                stats_all.append(stats)
            except Exception as exc:
                print(f'Episode {episode_idx + 1} failed: {exc}')
                traceback.print_exc()
                break

        print('\n' + '=' * 50)
        print('Inference Summary')
        print('=' * 50)
        for stats in stats_all:
            print(
                f"Episode {stats['episode_idx'] + 1}: "
                f"steps={stats['total_steps']}, "
                f"time={stats['episode_time']:.1f}s, "
                f"ik_failures={stats['ik_failures']}, "
                f"saved_figures={stats['saved_figures']}, "
                f"mean_pos_err={stats['mean_position_error']:.4f} m, "
                f"mean_rot_err={stats['mean_rotation_error']:.4f} rad, "
                f"mean_force_mae={stats['mean_force_mae']:.4f}, "
                f"mean_torque_mae={stats['mean_torque_mae']:.4f}"
            )
        return stats_all

    def close(self) -> None:
        if self._active_force_recorder is not None:
            self._active_force_recorder.stop_episode()
            self._active_force_recorder = None
        if hasattr(self, 'policy'):
            self.policy.close()
        if hasattr(self, 'robot'):
            self.robot.close()
        if hasattr(self, 'sensors'):
            self.sensors.close()
        if hasattr(self, 'keyboard'):
            self.keyboard.close()


def main() -> None:
    parser = argparse.ArgumentParser(description='Genie force-compare remote inference runner')
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=str(Path(__file__).with_name('config_remote_joint_force_compare.yaml')),
        help='Path to inference YAML config',
    )
    parser.add_argument(
        '--num-episodes', '-n',
        type=int,
        default=None,
        help='Override inference.num_episodes',
    )
    parser.add_argument(
        '--max-steps', '-s',
        type=int,
        default=None,
        help='Override inference.max_steps',
    )
    parser.add_argument('--output-dir', type=str, default=None, help='Override recording.output_dir')
    parser.add_argument('--prefix', type=str, default=None, help='Override recording.prefix')
    args = parser.parse_args()

    config_path = resolve_path(args.config, Path.cwd())
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {args.config}')
    config = load_yaml(config_path)

    if args.num_episodes is not None:
        config.setdefault('inference', {})['num_episodes'] = args.num_episodes
    if args.max_steps is not None:
        config.setdefault('inference', {})['max_steps'] = args.max_steps
    if args.output_dir is not None:
        config.setdefault('recording', {})['output_dir'] = args.output_dir
    if args.prefix is not None:
        config.setdefault('recording', {})['prefix'] = args.prefix

    runner = GenieForceCompareInferenceRunner(config=config, config_path=config_path)

    def _handle_signal(signum, _frame) -> None:
        print(f'Received signal {signum}, stopping after current chunk...')
        runner.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        runner.run()
    finally:
        runner.close()


if __name__ == '__main__':
    main()
