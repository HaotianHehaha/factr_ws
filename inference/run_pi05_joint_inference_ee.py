#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import select
import signal
import sys
import termios
import time
import traceback
import tty
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / 'factr_teleoperator' / 'src']:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from inference.ik_bridge import MuJoCoIKBridge, normalize_quaternion_xyzw
from inference.runtime import RobotClient, SensorSuite, clip_joint_delta
from inference.video_transform import VideoTransformPreprocessor, resolve_optional_path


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


class Pi05EEPolicyClient:
    def __init__(self, config: dict[str, Any], config_base_dir: str | Path | None = None):
        pi05_cfg = config.get('pi05', {})
        config_base_dir_path = None if config_base_dir is None else Path(config_base_dir).resolve()

        self._host = str(pi05_cfg.get('host', '127.0.0.1'))
        self._port = int(pi05_cfg.get('port', 8001))
        self._api_key = pi05_cfg.get('api_key')
        self._prompt = str(pi05_cfg.get('prompt', 'Move the robot arm to the target position'))
        self._camera_order = list(pi05_cfg.get('camera_order', ['wrist', 'side_1', 'side_2']))
        self._image_size = tuple(pi05_cfg.get('image_size', [224, 224]))
        self._execution_step = int(pi05_cfg.get('execution_step', 50))
        self._action_dim = int(pi05_cfg.get('action_dim', 8))
        self._include_prompt = bool(pi05_cfg.get('include_prompt', True))
        self._include_execution_step = bool(pi05_cfg.get('include_execution_step', True))
        self._use_reset_prompt_tag = bool(pi05_cfg.get('use_reset_prompt_tag', True))
        self._image_key_prefix = str(pi05_cfg.get('image_key_prefix', 'observation'))
        self._q_state_key = str(pi05_cfg.get('q_state_key', pi05_cfg.get('state_key', 'observation/state/q')))
        self._ee_pose_state_key = str(pi05_cfg.get('ee_pose_state_key', 'observation/state/ee_pose'))
        self._image_preprocessor = VideoTransformPreprocessor(
            image_size=self._image_size,
            config_path=resolve_optional_path(pi05_cfg.get('video_transform_config_path'), config_base_dir_path),
            display_preprocessed_image=bool(pi05_cfg.get('display_preprocessed_image', False)),
            display_window_name=str(pi05_cfg.get('display_window_name', 'pi05 Input Preview')),
            section_name='pi05',
        )

        self._policy = None
        self._need_reset = True

        current_dir = Path(__file__).parent.resolve()
        web_infer_utils_path = current_dir / 'web_infer_utils'
        if web_infer_utils_path.exists() and str(web_infer_utils_path) not in sys.path:
            sys.path.insert(0, str(web_infer_utils_path))

        from web_infer_utils.openpi_client import websocket_client_policy

        self._websocket_policy_cls = websocket_client_policy.WebsocketClientPolicy
        self._connect()

    def _connect(self) -> None:
        if self._policy is not None:
            return

        max_retries = 10
        retry_delay = 2.0
        for attempt in range(max_retries):
            try:
                self._policy = self._websocket_policy_cls(
                    host=self._host,
                    port=self._port,
                    api_key=self._api_key,
                )
                metadata = self._policy.get_server_metadata()
                print(f'Connected to pi05 server: {metadata}')
                return
            except Exception as exc:
                if attempt < max_retries - 1:
                    print(f'Connection attempt {attempt + 1} failed: {exc}, retrying in {retry_delay}s...')
                    time.sleep(retry_delay)
                else:
                    raise RuntimeError(f'Failed to connect to pi05 server after {max_retries} attempts') from exc

    def reset(self) -> None:
        self._need_reset = True
        if self._policy is not None:
            self._policy.reset()

    def _prepare_prompt(self) -> str:
        if not self._include_prompt:
            return ''
        if self._need_reset and self._use_reset_prompt_tag:
            self._need_reset = False
            return '<reset>' + self._prompt
        self._need_reset = False
        return self._prompt

    def prepare_observation(
        self,
        q: np.ndarray,
        ee_pose: np.ndarray,
        images: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        height, width = self._image_size
        prepared: dict[str, np.ndarray] = {}
        display_items: list[tuple[str, np.ndarray]] = []
        for cam_name in self._camera_order:
            if cam_name in images:
                img = images[cam_name]
            else:
                print(f"Warning: Camera '{cam_name}' not found, using black image")
                img = np.zeros((height, width, 3), dtype=np.uint8)

            img = self._image_preprocessor.process_image(img, cam_name)
            prepared[f'{self._image_key_prefix}/{cam_name}'] = img
            display_items.append((cam_name, img))

        self._image_preprocessor.show_images(display_items)
        prepared[self._ee_pose_state_key] = np.asarray(ee_pose, dtype=np.float32).reshape(7)
        prepared[self._q_state_key] = np.asarray(q, dtype=np.float32).reshape(7)
        return prepared

    def _build_payload(self, obs: dict[str, np.ndarray]) -> dict[str, Any]:
        payload: dict[str, Any] = dict(obs)
        if self._include_prompt:
            payload['prompt'] = self._prepare_prompt()
        if self._include_execution_step:
            payload['execution_step'] = self._execution_step
        return payload

    def _normalize_actions(self, actions: Any) -> np.ndarray:
        actions = np.array(actions, dtype=np.float32, copy=True)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[0] > self._execution_step:
            actions = actions[:self._execution_step].copy()
        if actions.shape[1] != self._action_dim:
            raise ValueError(f'Expected pi05 action dim == {self._action_dim}, got {actions.shape}')
        return actions

    def infer(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self._policy is None:
            raise RuntimeError('pi05 policy client is not connected')

        payload = self._build_payload(obs)
        response = self._policy.infer(payload)

        if isinstance(response, dict):
            if 'actions' in response:
                actions = response['actions']
            elif 'action' in response:
                actions = response['action']
            else:
                available = ', '.join(sorted(response.keys()))
                raise KeyError(f"Policy response missing action key. Available keys: {available}")
        else:
            actions = response

        return self._normalize_actions(actions)

    def close(self) -> None:
        if self._policy is not None:
            ws = getattr(self._policy, '_ws', None)
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
        self._policy = None
        if hasattr(self, '_image_preprocessor'):
            self._image_preprocessor.close()
        print('pi05 policy closed')


class Pi05EndEffectorInferenceRunner:
    def __init__(self, config: dict[str, Any], config_path: str | Path):
        self.config = config
        self.config_path = Path(config_path).resolve()
        self.config_dir = self.config_path.parent

        self.franka_cfg = config.get('franka', {})
        self.pi05_cfg = config.get('pi05', {})
        self.inference_cfg = config.get('inference', {})
        self.robot_cfg = config.get('robot', {})
        self.ik_cfg = config.get('ik', {})
        self.sensors_cfg = config.get('sensors', {})

        self.max_steps = int(self.inference_cfg.get('max_steps', 500))
        self.num_episodes = int(self.inference_cfg.get('num_episodes', 1))
        self.control_hz = float(self.inference_cfg.get('control_hz', self.franka_cfg.get('hz', 10)))
        self.action_execution_mode = self.inference_cfg.get('action_execution_mode', 'partial')
        self.action_execution_steps = int(self.inference_cfg.get('action_execution_steps', 2))
        self.temporal_ensemble_exp = float(self.inference_cfg.get('temporal_ensemble_exp', 0.01))
        max_joint_delta = self.inference_cfg.get('max_joint_delta', 0.15)
        self.max_joint_delta = None if max_joint_delta is None else float(max_joint_delta)
        self.reset_before_start = bool(self.franka_cfg.get('reset_before_start', True))
        self.reset_duration_s = float(self.robot_cfg.get('reset_duration_s', 3.0))
        self.warmup_seconds = float(self.robot_cfg.get('warmup_seconds', 0.5))
        self.camera_order = list(self.pi05_cfg.get('camera_order', ['wrist', 'side_1', 'side_2']))
        self.action_dim = int(self.pi05_cfg.get('action_dim', 8))
        if self.action_dim != 8:
            raise ValueError(f'Expected pi05 EE action_dim == 8, got {self.action_dim}')
        self.cartesian_rotation_format = str(self.pi05_cfg.get('cartesian_rotation_format', 'quat_xyzw')).lower()
        if self.cartesian_rotation_format in {'quat', 'quaternion', 'pose7'}:
            self.cartesian_rotation_format = 'quat_xyzw'
        if self.cartesian_rotation_format != 'quat_xyzw':
            raise ValueError(
                f"Unsupported pi05 EE cartesian_rotation_format {self.cartesian_rotation_format!r}; "
                "expected 'quat_xyzw'"
            )

        self.stop_requested = False
        self.end_episode_requested = False
        self.action_buffer: list[tuple[np.ndarray, np.ndarray]] = []
        self.last_q_target: np.ndarray | None = None
        self.keyboard = KeyboardController()

        teleop_config_default = ROOT / 'factr_teleoperator' / 'src' / 'factr_teleop' / 'configs' / 'franka_real.yaml'
        teleop_config_path = resolve_path(self.robot_cfg.get('teleop_config_path', teleop_config_default), self.config_dir)
        if teleop_config_path is None:
            raise ValueError('robot.teleop_config_path is required')

        xml_default = ROOT / 'factr_teleoperator' / 'franka_fr3' / 'fr3_with_hand.xml'
        xml_path = resolve_path(self.ik_cfg.get('xml_path', xml_default), self.config_dir)
        if xml_path is None:
            raise ValueError('ik.xml_path is required')

        display_image = bool(self.sensors_cfg.get('display_image', self.franka_cfg.get('display_image', False)))

        self.sensors = SensorSuite(
            camera_order=self.camera_order,
            camera_configs=self.sensors_cfg.get('realsense_cameras'),
            ati_config=self.sensors_cfg.get('ati_config'),
            image_crops=self.sensors_cfg.get('image_crop'),
            force_sampling_hz=float(self.sensors_cfg.get('force_sampling_hz', 120.0)),
            force_cutoff_hz=float(self.sensors_cfg.get('force_cutoff_hz', 10.0)),
            force_lowpass_order=int(self.sensors_cfg.get('force_lowpass_order', 2)),
            force_chunk_size=int(self.sensors_cfg.get('force_chunk_size', 60)),
            display_image=display_image,
            enable_force=False,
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
        self.ik = MuJoCoIKBridge(
            xml_path=str(xml_path),
            frame_type=str(self.ik_cfg.get('frame_type', 'site')),
            frame_name=str(self.ik_cfg.get('frame_name', 'custom_tcp')),
            keyframe=self.ik_cfg.get('keyframe'),
            joint_names=self.ik_cfg.get('joint_names'),
            max_iters=int(self.ik_cfg.get('max_iters', 200)),
            damping=float(self.ik_cfg.get('damping', 0.03)),
            step_size=float(self.ik_cfg.get('step_size', 0.7)),
            position_tolerance=float(self.ik_cfg.get('position_tolerance', 0.002)),
            rotation_tolerance=float(self.ik_cfg.get('rotation_tolerance', 0.04)),
            position_weight=float(self.ik_cfg.get('position_weight', 1.0)),
            rotation_weight=float(self.ik_cfg.get('rotation_weight', 0.35)),
        )
        self.policy = Pi05EEPolicyClient(config, config_base_dir=self.config_dir)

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
                    print('Keyboard: ending current episode after current step.')
                self.request_next_episode()
            elif key == 'q':
                if not self.stop_requested:
                    print('Keyboard: stopping after current step.')
                self.request_stop()

    def _build_policy_observation(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        robot_obs = self.robot.get_observation()
        images = self.sensors.get_images()
        pi05_obs = self.policy.prepare_observation(
            q=robot_obs.q.astype(np.float32).copy(),
            ee_pose=robot_obs.ee_pose.astype(np.float32).copy(),
            images=images,
        )
        return robot_obs.q.copy(), pi05_obs

    def _normalize_action_chunk(self, actions: np.ndarray) -> np.ndarray:
        actions = np.array(actions, dtype=np.float32, copy=True)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[1] != self.action_dim:
            raise ValueError(f'Expected pi05 EE action chunk dim == {self.action_dim}, got {actions.shape}')
        return actions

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
        if action.shape[0] != self.action_dim:
            raise ValueError(f'Expected EE action to have {self.action_dim} dims, got {action.shape}')

        target_pose7 = action[:7].astype(np.float32, copy=True)
        target_pose7[3:7] = normalize_quaternion_xyzw(target_pose7[3:7])
        target_gripper = float(action[7])
        robot_obs = self.robot.get_observation()
        q_seed = robot_obs.q if self.last_q_target is None else self.last_q_target
        ik_result = self.ik.solve(target_pose7, q_seed)
        q_target_raw = ik_result.q_target if ik_result.success else robot_obs.q.copy()
        q_target = clip_joint_delta(q_target_raw, robot_obs.q, self.max_joint_delta)
        self.robot.send_joint_command(q_target)
        self.robot.update_gripper_state(target_gripper)
        self.last_q_target = q_target.astype(np.float32, copy=False)

        raw_delta = q_target_raw - robot_obs.q
        command_delta = q_target - robot_obs.q
        was_clipped = bool(np.any(np.abs(q_target - q_target_raw) > 1e-6))

        time.sleep(max(0.0, 1.0 / self.control_hz - 0.004))

        return {
            'raw_delta_max': float(np.max(np.abs(raw_delta))),
            'command_delta_max': float(np.max(np.abs(command_delta))),
            'raw_delta_l2': float(np.linalg.norm(raw_delta)),
            'command_delta_l2': float(np.linalg.norm(command_delta)),
            'clipped': was_clipped,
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
        self.end_episode_requested = False

        step = 0
        clipped_steps = 0
        raw_delta_maxes: list[float] = []
        command_delta_maxes: list[float] = []
        raw_delta_l2s: list[float] = []
        command_delta_l2s: list[float] = []
        episode_start_time = time.perf_counter()

        while step < self.max_steps and not self.stop_requested and not self.end_episode_requested:
            self._poll_keyboard()
            if self.stop_requested or self.end_episode_requested:
                break

            if not self.robot.is_connected():
                raise RuntimeError('Lost connection to franka_server')

            _, pi05_obs = self._build_policy_observation()
            action_chunk = self.policy.infer(pi05_obs)
            action_chunk = self._normalize_action_chunk(action_chunk)

            if self.action_execution_mode == 'full':
                num_actions = action_chunk.shape[0]
            elif self.action_execution_mode in {'partial', 'ensemble'}:
                num_actions = min(self.action_execution_steps, action_chunk.shape[0])
            else:
                raise ValueError(f'Unknown action_execution_mode: {self.action_execution_mode}')

            for action_idx in range(num_actions):
                self._poll_keyboard()
                if self.stop_requested or self.end_episode_requested or step >= self.max_steps:
                    break
                if self.action_execution_mode == 'ensemble':
                    action = self._temporal_ensemble_action(action_chunk, action_idx)
                else:
                    action = action_chunk[action_idx]

                stats = self._execute_action(action)
                raw_delta_maxes.append(float(stats['raw_delta_max']))
                command_delta_maxes.append(float(stats['command_delta_max']))
                raw_delta_l2s.append(float(stats['raw_delta_l2']))
                command_delta_l2s.append(float(stats['command_delta_l2']))
                if bool(stats['clipped']):
                    clipped_steps += 1
                step += 1

            elapsed = time.perf_counter() - episode_start_time
            last_raw_delta_max = raw_delta_maxes[-1] if raw_delta_maxes else float('nan')
            last_command_delta_max = command_delta_maxes[-1] if command_delta_maxes else float('nan')
            print(
                f'Steps: {step}/{self.max_steps} | '
                f'clipped steps: {clipped_steps} | '
                f'last raw dq max: {last_raw_delta_max:.4f} rad | '
                f'last cmd dq max: {last_command_delta_max:.4f} rad | '
                f'time: {elapsed:.1f}s'
            )

        episode_time = time.perf_counter() - episode_start_time
        return {
            'episode_idx': episode_idx,
            'total_steps': step,
            'episode_time': episode_time,
            'clipped_steps': clipped_steps,
            'mean_raw_delta_max': float(np.mean(raw_delta_maxes)) if raw_delta_maxes else float('nan'),
            'mean_command_delta_max': float(np.mean(command_delta_maxes)) if command_delta_maxes else float('nan'),
            'mean_raw_delta_l2': float(np.mean(raw_delta_l2s)) if raw_delta_l2s else float('nan'),
            'mean_command_delta_l2': float(np.mean(command_delta_l2s)) if command_delta_l2s else float('nan'),
        }

    def run(self) -> list[dict[str, Any]]:
        print(f'Starting pi05 end-effector inference for {self.num_episodes} episode(s)')
        if self.keyboard.enabled:
            print('Keyboard controls: press n to end current episode, q to stop the run.')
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
                f"clipped_steps={stats['clipped_steps']}, "
                f"mean_raw_dq_max={stats['mean_raw_delta_max']:.4f} rad, "
                f"mean_cmd_dq_max={stats['mean_command_delta_max']:.4f} rad"
            )
        return stats_all

    def close(self) -> None:
        if hasattr(self, 'policy'):
            self.policy.close()
        if hasattr(self, 'robot'):
            self.robot.close()
        if hasattr(self, 'sensors'):
            self.sensors.close()
        if hasattr(self, 'keyboard'):
            self.keyboard.close()


def main() -> None:
    parser = argparse.ArgumentParser(description='pi05 end-effector remote inference runner')
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=str(Path(__file__).with_name('config_remote_pi05_joint_ee.yaml')),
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
    args = parser.parse_args()

    config_path = resolve_path(args.config, Path.cwd())
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {args.config}')
    config = load_yaml(config_path)

    if args.num_episodes is not None:
        config.setdefault('inference', {})['num_episodes'] = args.num_episodes
    if args.max_steps is not None:
        config.setdefault('inference', {})['max_steps'] = args.max_steps

    runner = Pi05EndEffectorInferenceRunner(config=config, config_path=config_path)

    def _handle_signal(signum, _frame) -> None:
        print(f'Received signal {signum}, stopping after current step...')
        runner.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        runner.run()
    finally:
        runner.close()


if __name__ == '__main__':
    main()
