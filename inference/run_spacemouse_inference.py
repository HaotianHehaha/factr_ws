#!/usr/bin/env python3
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / 'imitation_learning', ROOT / 'factr_teleoperator' / 'src']:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from inference.ik_bridge import MuJoCoIKBridge, normalize_quaternion_xyzw
from inference.runtime import RobotClient, clip_joint_delta
from inference.spacemouse.spacemouse_input import SpaceMouseInput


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


def apply_deadband(values: np.ndarray, deadband: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    masked = values.copy()
    masked[np.abs(masked) < float(deadband)] = 0.0
    return masked


def compose_target_pose(
    base_pose7: np.ndarray,
    delta6: np.ndarray,
    translation_scale: float,
    rotation_scale: float,
    translation_frame: str,
    rotation_frame: str,
) -> np.ndarray:
    base_pose7 = np.asarray(base_pose7, dtype=np.float32).reshape(7)
    delta6 = np.asarray(delta6, dtype=np.float32).reshape(6)

    current_pos = base_pose7[:3]
    current_rot = Rotation.from_quat(normalize_quaternion_xyzw(base_pose7[3:7]))

    translation_delta = delta6[:3] * float(translation_scale)
    if translation_frame == 'tool':
        translation_delta = current_rot.apply(translation_delta)
    elif translation_frame != 'base':
        raise ValueError(f'Unsupported translation_frame: {translation_frame}')

    delta_rot = Rotation.from_euler('xyz', delta6[3:] * float(rotation_scale))
    if rotation_frame == 'tool':
        target_rot = current_rot * delta_rot
    elif rotation_frame == 'base':
        target_rot = delta_rot * current_rot
    else:
        raise ValueError(f'Unsupported rotation_frame: {rotation_frame}')

    target_pos = current_pos + translation_delta
    target_quat = target_rot.as_quat().astype(np.float32)
    return np.concatenate([target_pos.astype(np.float32), target_quat], axis=0)


class SpaceMouseJointRunner:
    def __init__(self, config: dict[str, Any], config_path: str | Path):
        self.config = config
        self.config_path = Path(config_path).resolve()
        self.config_dir = self.config_path.parent

        self.control_cfg = config.get('control', {})
        self.robot_cfg = config.get('robot', {})
        self.ik_cfg = config.get('ik', {})
        self.spacemouse_cfg = config.get('spacemouse', {})

        self.control_hz = float(self.control_cfg.get('hz', 10.0))
        self.control_period = 1.0 / self.control_hz
        self.max_steps = self.control_cfg.get('max_steps')
        self.max_steps = None if self.max_steps is None else int(self.max_steps)
        self.reset_before_start = bool(self.control_cfg.get('reset_before_start', True))
        self.reset_duration_s = float(self.control_cfg.get('reset_duration_s', 3.0))
        self.warmup_seconds = float(self.control_cfg.get('warmup_seconds', 0.5))
        self.max_joint_delta = float(self.control_cfg.get('max_joint_delta', 0.08))
        self.print_status_hz = float(self.control_cfg.get('print_status_hz', 2.0))

        self.deadband = float(self.spacemouse_cfg.get('deadband', 0.05))
        self.translation_scale = float(self.spacemouse_cfg.get('translation_scale', 0.01))
        self.rotation_scale = float(self.spacemouse_cfg.get('rotation_scale', 0.08))
        self.translation_frame = self.spacemouse_cfg.get('translation_frame', 'base')
        self.rotation_frame = self.spacemouse_cfg.get('rotation_frame', 'tool')
        self.use_current_pose_base = bool(self.spacemouse_cfg.get('use_current_pose_base', True))
        self.hold_last_target_when_idle = bool(self.spacemouse_cfg.get('hold_last_target_when_idle', True))
        self.gripper_close_button = int(self.spacemouse_cfg.get('gripper_close_button', 0))
        self.gripper_open_button = int(self.spacemouse_cfg.get('gripper_open_button', 1))

        self.stop_requested = False
        self.last_pose_target: np.ndarray | None = None
        self.last_q_target: np.ndarray | None = None
        self.last_gripper_target = float(self.robot_cfg.get('initial_gripper_state', 0.0))

        teleop_config_default = ROOT / 'factr_teleoperator' / 'src' / 'factr_teleop' / 'configs' / 'franka_real.yaml'
        teleop_config_path = resolve_path(self.robot_cfg.get('teleop_config_path', teleop_config_default), self.config_dir)
        if teleop_config_path is None:
            raise ValueError('robot.teleop_config_path is required')

        xml_default = ROOT / 'factr_teleoperator' / 'franka_fr3' / 'fr3_with_hand.xml'
        xml_path = resolve_path(self.ik_cfg.get('xml_path', xml_default), self.config_dir)
        if xml_path is None:
            raise ValueError('ik.xml_path is required')

        self.robot = RobotClient(
            teleop_config_path=teleop_config_path,
            control_hz=self.control_hz,
            disconnect_timeout_s=float(self.robot_cfg.get('disconnect_timeout_s', 1.0)),
            initial_gripper_state=float(self.robot_cfg.get('initial_gripper_state', 0.0)),
            open_threshold=float(self.robot_cfg.get('open_threshold', 0.6)),
            close_threshold=float(self.robot_cfg.get('close_threshold', 0.4)),
            open_if_above_threshold=bool(self.robot_cfg.get('open_if_above_threshold', True)),
        )
        self.robot.wait_for_state(timeout_s=float(self.robot_cfg.get('wait_for_state_timeout_s', 10.0)))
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
        self.spacemouse = SpaceMouseInput(poll_hz=float(self.spacemouse_cfg.get('poll_hz', 100.0)))

    def request_stop(self) -> None:
        self.stop_requested = True

    def _reset_robot_if_needed(self) -> None:
        if not self.reset_before_start:
            return
        q_reset = self.robot.get_default_reset_joint_positions()
        if q_reset is None:
            print('Reset skipped: no initial_match_joint_pos configured in franka_real.yaml')
            return
        print('Moving robot to reset joint positions...')
        self.robot.move_to_joint_positions(q_reset, duration_s=self.reset_duration_s)

    def _buttons_to_gripper_target(self, buttons: list[int]) -> float:
        close_pressed = self.gripper_close_button < len(buttons) and bool(buttons[self.gripper_close_button])
        open_pressed = self.gripper_open_button < len(buttons) and bool(buttons[self.gripper_open_button])
        if close_pressed and not open_pressed:
            self.last_gripper_target = 0.0
        elif open_pressed and not close_pressed:
            self.last_gripper_target = 1.0
        return self.last_gripper_target

    def _compute_pose_target(self, controller_pose7: np.ndarray, delta6: np.ndarray) -> np.ndarray:
        motion_active = bool(np.linalg.norm(delta6) > 0.0)
        if motion_active:
            base_pose = controller_pose7 if self.use_current_pose_base or self.last_pose_target is None else self.last_pose_target
            target_pose = compose_target_pose(
                base_pose7=base_pose,
                delta6=delta6,
                translation_scale=self.translation_scale,
                rotation_scale=self.rotation_scale,
                translation_frame=self.translation_frame,
                rotation_frame=self.rotation_frame,
            )
            self.last_pose_target = target_pose.astype(np.float32, copy=False)
        elif self.hold_last_target_when_idle and self.last_pose_target is not None:
            target_pose = self.last_pose_target
        else:
            target_pose = controller_pose7.astype(np.float32, copy=True)
            self.last_pose_target = target_pose
        return target_pose

    def _execute_target(self, target_pose7: np.ndarray, gripper_target: float) -> dict[str, float | bool]:
        robot_obs = self.robot.get_observation()
        q_seed = robot_obs.q if self.last_q_target is None else self.last_q_target
        ik_result = self.ik.solve(target_pose7, q_seed)

        if ik_result.success:
            q_target = ik_result.q_target
        else:
            q_target = robot_obs.q.copy()

        q_target = clip_joint_delta(q_target, robot_obs.q, self.max_joint_delta)
        self.robot.send_joint_command(q_target)
        self.robot.update_gripper_state(gripper_target)
        self.last_q_target = q_target.astype(np.float32, copy=False)
        return {
            'ik_success': bool(ik_result.success),
            'position_error': float(ik_result.position_error),
            'rotation_error': float(ik_result.rotation_error),
        }

    def run(self) -> None:
        print('Starting SpaceMouse joint-controller test')
        print('Controls: move SpaceMouse to command delta ee pose, left button close gripper, right button open gripper, Ctrl+C to stop')

        self._reset_robot_if_needed()
        self.robot.warmup_current_state(duration_s=self.warmup_seconds)

        initial_obs = self.robot.get_observation()
        initial_controller_pose = self.ik.get_current_pose7(initial_obs.q)
        self.last_pose_target = initial_controller_pose.astype(np.float32, copy=True)
        self.last_gripper_target = float(initial_obs.gripper_state[0])

        initial_pose_error = float(np.linalg.norm(initial_obs.ee_pose[:3] - initial_controller_pose[:3]))
        print(f'Initial real-pose vs IK-frame position gap: {initial_pose_error:.4f} m')

        step = 0
        ik_failures = 0
        last_print_time = time.monotonic()

        while not self.stop_requested:
            loop_start = time.monotonic()
            if not self.robot.is_connected():
                raise RuntimeError('Lost connection to franka_server')

            robot_obs = self.robot.get_observation()
            controller_pose7 = self.ik.get_current_pose7(robot_obs.q)
            sample = self.spacemouse.get_sample()
            delta6 = apply_deadband(sample.motion, self.deadband)
            gripper_target = self._buttons_to_gripper_target(sample.buttons)
            target_pose7 = self._compute_pose_target(controller_pose7, delta6)
            stats = self._execute_target(target_pose7, gripper_target)
            if not bool(stats['ik_success']):
                ik_failures += 1

            step += 1
            now = time.monotonic()
            if now - last_print_time >= 1.0 / self.print_status_hz:
                ik_ok = int(bool(stats['ik_success']))
                pos_err = float(stats['position_error'])
                rot_err = float(stats['rotation_error'])
                real_vs_ik_gap = float(np.linalg.norm(robot_obs.ee_pose[:3] - controller_pose7[:3]))
                print(
                    f'step={step} | motion={np.array2string(delta6, precision=3, suppress_small=True)} | '
                    f'gripper={gripper_target:.1f} | '
                    f'ik_ok={ik_ok} | '
                    f'pos_err={pos_err:.4f} m | '
                    f'rot_err={rot_err:.4f} rad | '
                    f'real_vs_ik_gap={real_vs_ik_gap:.4f} m'
                )
                last_print_time = now

            if self.max_steps is not None and step >= self.max_steps:
                break

            remaining = self.control_period - (time.monotonic() - loop_start)
            if remaining > 0:
                time.sleep(remaining)

    def close(self) -> None:
        if hasattr(self, 'spacemouse'):
            self.spacemouse.close()
        if hasattr(self, 'robot'):
            self.robot.close()


def main() -> None:
    parser = argparse.ArgumentParser(description='SpaceMouse-driven joint-controller test runner')
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=str(Path(__file__).with_name('config_spacemouse_joint.yaml')),
        help='Path to SpaceMouse runner YAML config',
    )
    args = parser.parse_args()

    config_path = resolve_path(args.config, Path.cwd())
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {args.config}')
    config = load_yaml(config_path)
    runner = SpaceMouseJointRunner(config=config, config_path=config_path)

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
