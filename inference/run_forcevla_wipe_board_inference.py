#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import select
import shlex
import signal
import subprocess
import sys
import termios
import time
import traceback
import tty
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "factr_teleoperator" / "src"]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from inference.forcevla_policy import ForceVLAPolicyClient
from inference.ik_bridge import MuJoCoIKBridge, normalize_quaternion_xyzw
from inference.runtime import RobotClient, SensorSuite, clip_joint_delta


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


def xyz_rpy_to_pose7(action_xyz_rpy: np.ndarray) -> np.ndarray:
    action_xyz_rpy = np.asarray(action_xyz_rpy, dtype=np.float32).reshape(6)
    quat_xyzw = Rotation.from_euler("xyz", action_xyz_rpy[3:6]).as_quat().astype(np.float32)
    quat_xyzw = normalize_quaternion_xyzw(quat_xyzw)
    return np.concatenate([action_xyz_rpy[:3], quat_xyzw], axis=0)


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


class ForceVLAWipeBoardInferenceRunner:
    def __init__(self, config: dict[str, Any], config_path: str | Path):
        self.config = config
        self.config_path = Path(config_path).resolve()
        self.config_dir = self.config_path.parent

        self.franka_cfg = config.get("franka", {})
        self.forcevla_cfg = config.get("forcevla", {})
        self.inference_cfg = config.get("inference", {})
        self.robot_cfg = config.get("robot", {})
        self.ik_cfg = config.get("ik", {})
        self.sensors_cfg = config.get("sensors", {})
        self.remote_server_cfg = config.get("remote_server", {})
        self.recording_cfg = config.get("recording", {})

        self.max_steps = int(self.inference_cfg.get("max_steps", 500))
        self.num_episodes = int(self.inference_cfg.get("num_episodes", 1))
        self.control_hz = float(self.inference_cfg.get("control_hz", self.franka_cfg.get("hz", 10)))
        self.action_execution_mode = self.inference_cfg.get("action_execution_mode", "partial")
        self.action_execution_steps = int(self.inference_cfg.get("action_execution_steps", 2))
        self.temporal_ensemble_exp = float(self.inference_cfg.get("temporal_ensemble_exp", 0.01))
        self.max_joint_delta = float(self.inference_cfg.get("max_joint_delta", 0.15))
        self.use_force_data = bool(self.inference_cfg.get("use_force_data", True))
        self.force_chunk_size = int(self.sensors_cfg.get("force_chunk_size", 60))
        self.reset_before_start = bool(self.franka_cfg.get("reset_before_start", True))
        self.reset_duration_s = float(self.robot_cfg.get("reset_duration_s", 3.0))
        self.warmup_seconds = float(self.robot_cfg.get("warmup_seconds", 0.5))
        self.camera_order = list(self.forcevla_cfg.get("camera_order", ["wrist", "side_1", "side_2"]))
        self.action_dim = int(self.forcevla_cfg.get("action_dim", 7))
        if self.action_dim != 7:
            raise ValueError(f"Expected ForceVLA action_dim == 7, got {self.action_dim}")

        self.stop_requested = False
        self.end_episode_requested = False
        self.action_buffer: list[tuple[np.ndarray, np.ndarray]] = []
        self.last_q_target: np.ndarray | None = None
        self.keyboard = KeyboardController()
        self.policy: ForceVLAPolicyClient | None = None
        self.robot: RobotClient | None = None
        self.sensors: SensorSuite | None = None
        self.ik: MuJoCoIKBridge | None = None
        self.current_episode_idx = -1

        local_recording_dir_default = ROOT / "inference" / "recordings" / self.config_path.stem
        recording_local_dir = resolve_path(self.recording_cfg.get("local_dir", local_recording_dir_default), self.config_dir)
        if recording_local_dir is None:
            raise ValueError("recording.local_dir must resolve to a valid path")
        checkpoint_dir = str(self.remote_server_cfg.get("checkpoint_dir", "")).rstrip("/")
        remote_dir_default = f"{checkpoint_dir}/recordings" if checkpoint_dir else ""
        recording_remote_target = self.recording_cfg.get("ssh_target", self.remote_server_cfg.get("ssh_target", ""))
        recording_remote_dir = self.recording_cfg.get("remote_dir", remote_dir_default)
        self.recording_enabled = bool(self.recording_cfg.get("enable_keyboard_toggle", True))
        self.recording_auto_start_each_episode = bool(self.recording_cfg.get("auto_start_each_episode", True))
        self.recording_local_dir = recording_local_dir
        self.recording_fps = float(self.recording_cfg.get("fps", self.control_hz))
        self.recording_codec = str(self.recording_cfg.get("codec", "mp4v"))
        self.recording_prefix = str(self.recording_cfg.get("filename_prefix", self.config_path.stem))
        self.recording_upload_enabled = bool(self.recording_cfg.get("upload_to_remote_checkpoint", True))
        self.recording_remote_target = "" if recording_remote_target is None else str(recording_remote_target)
        self.recording_remote_dir = "" if recording_remote_dir is None else str(recording_remote_dir)

        teleop_config_default = ROOT / "factr_teleoperator" / "src" / "factr_teleop" / "configs" / "franka_real.yaml"
        teleop_config_path = resolve_path(
            self.robot_cfg.get("teleop_config_path", teleop_config_default), self.config_dir
        )
        if teleop_config_path is None:
            raise ValueError("robot.teleop_config_path is required")

        xml_default = ROOT / "factr_teleoperator" / "franka_fr3" / "fr3_with_hand.xml"
        xml_path = resolve_path(self.ik_cfg.get("xml_path", xml_default), self.config_dir)
        if xml_path is None:
            raise ValueError("ik.xml_path is required")

        display_image = bool(self.sensors_cfg.get("display_image", self.franka_cfg.get("display_image", False)))

        try:
            self.policy = ForceVLAPolicyClient(config)
            self.sensors = SensorSuite(
                camera_order=self.camera_order,
                camera_configs=self.sensors_cfg.get("realsense_cameras"),
                ati_config=self.sensors_cfg.get("ati_config"),
                image_crops=self.sensors_cfg.get("image_crop"),
                force_sampling_hz=float(self.sensors_cfg.get("force_sampling_hz", 120.0)),
                force_cutoff_hz=float(self.sensors_cfg.get("force_cutoff_hz", 10.0)),
                force_lowpass_order=int(self.sensors_cfg.get("force_lowpass_order", 2)),
                force_chunk_size=self.force_chunk_size,
                display_image=display_image,
                enable_force=self.use_force_data,
                display_frame_size=tuple(self.recording_cfg.get("display_frame_size", [400, 300])),
                display_window_name=str(self.recording_cfg.get("window_name", "joint_inference")),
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
            self.ik = MuJoCoIKBridge(
                xml_path=str(xml_path),
                frame_type=self.ik_cfg.get("frame_type", "site"),
                frame_name=self.ik_cfg.get("frame_name", "custom_tcp"),
                keyframe=self.ik_cfg.get("keyframe"),
                joint_names=self.ik_cfg.get("joint_names"),
                max_iters=int(self.ik_cfg.get("max_iters", 200)),
                damping=float(self.ik_cfg.get("damping", 0.03)),
                step_size=float(self.ik_cfg.get("step_size", 0.7)),
                position_tolerance=float(self.ik_cfg.get("position_tolerance", 0.002)),
                rotation_tolerance=float(self.ik_cfg.get("rotation_tolerance", 0.04)),
                position_weight=float(self.ik_cfg.get("position_weight", 1.0)),
                rotation_weight=float(self.ik_cfg.get("rotation_weight", 0.35)),
            )
        except Exception:
            self.close()
            raise

    def request_stop(self) -> None:
        self.stop_requested = True

    def request_next_episode(self) -> None:
        self.end_episode_requested = True

    def _make_recording_output_path(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        episode_suffix = f"_ep{self.current_episode_idx + 1:02d}" if self.current_episode_idx >= 0 else ""
        filename = f"{self.recording_prefix}{episode_suffix}_{timestamp}.mp4"
        return (self.recording_local_dir / filename).resolve()

    def _upload_recording(self, local_path: Path) -> str | None:
        if not self.recording_upload_enabled:
            return None
        if not self.recording_remote_target:
            print("Recording upload skipped: recording.ssh_target is empty.")
            return None
        if not self.recording_remote_dir:
            print("Recording upload skipped: recording.remote_dir is empty.")
            return None

        remote_dir = self.recording_remote_dir.rstrip("/")
        remote_path = f"{remote_dir}/{local_path.name}"
        subprocess.run(
            ["ssh", self.recording_remote_target, f"mkdir -p {shlex.quote(remote_dir)}"],
            check=True,
        )
        subprocess.run(
            ["scp", str(local_path), f"{self.recording_remote_target}:{remote_path}"],
            check=True,
        )
        return f"{self.recording_remote_target}:{remote_path}"

    def _finalize_display_recording(self, *, upload: bool, reason: str) -> Path | None:
        if self.sensors is None or not self.sensors.is_display_recording():
            return None
        path = self.sensors.stop_display_recording()
        if path is None:
            return None
        if not path.exists():
            print(f"Recording stopped ({reason}) before any frames were captured.")
            return None

        print(f"Saved three-view recording ({reason}) to {path}")
        if upload:
            try:
                remote_uri = self._upload_recording(path)
            except Exception as exc:
                print(f"Recording upload failed: {exc}")
            else:
                if remote_uri:
                    print(f"Uploaded recording to {remote_uri}")
        return path

    def _toggle_display_recording(self) -> None:
        if not self.recording_enabled:
            print("Recording toggle ignored: recording.enable_keyboard_toggle is false.")
            return
        if self.sensors is None:
            print("Recording toggle ignored: sensors are not initialized.")
            return
        if self.sensors.is_display_recording():
            self._finalize_display_recording(upload=True, reason="keyboard stop")
            return

        output_path = self._make_recording_output_path()
        self.sensors.start_display_recording(output_path, fps=self.recording_fps, codec=self.recording_codec)
        print(f"Keyboard: started recording three-view observation to {output_path}")

    def _start_episode_recording(self) -> None:
        if not self.recording_auto_start_each_episode:
            return
        if self.sensors is None:
            return
        if self.sensors.is_display_recording():
            return

        output_path = self._make_recording_output_path()
        self.sensors.start_display_recording(output_path, fps=self.recording_fps, codec=self.recording_codec)
        print(f"Episode {self.current_episode_idx + 1}: auto-started three-view recording to {output_path}")

    def _poll_keyboard(self) -> None:
        if not self.keyboard.enabled:
            return

        for ch in self.keyboard.poll():
            key = ch.lower()
            if key == "n":
                if not self.end_episode_requested:
                    print("Keyboard: ending current episode after current step.")
                self.request_next_episode()
            elif key == "r":
                self._toggle_display_recording()
            elif key == "q":
                if not self.stop_requested:
                    print("Keyboard: stopping after current step.")
                self.request_stop()

    def _build_policy_observation(self) -> tuple[np.ndarray, dict[str, Any]]:
        robot_obs = self.robot.get_observation()
        images = self.sensors.get_images()
        if self.use_force_data:
            wrench_chunk = self.sensors.get_wrench_filtered_chunk()
            wrench_valid_len = self.force_chunk_size
        else:
            wrench_chunk = np.zeros((self.force_chunk_size * 6,), dtype=np.float32)
            wrench_valid_len = 0

        forcevla_obs = self.policy.prepare_observation(
            q=robot_obs.q,
            ee_pose=robot_obs.ee_pose,
            gripper_state=robot_obs.gripper_state,
            images=images,
            wrench_chunk=wrench_chunk,
            wrench_valid_len=wrench_valid_len,
        )
        return robot_obs.q.copy(), forcevla_obs

    def _normalize_action_chunk(self, actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[1] != self.action_dim:
            raise ValueError(f"Expected ForceVLA action chunk dim == {self.action_dim}, got {actions.shape}")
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
        target_pose7 = xyz_rpy_to_pose7(action[:6])
        target_gripper = float(action[6])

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

        return {
            "ik_success": bool(ik_result.success),
            "position_error": float(ik_result.position_error),
            "rotation_error": float(ik_result.rotation_error),
        }

    def _reset_robot_if_needed(self) -> None:
        if not self.reset_before_start:
            return
        q_reset = self.robot.get_default_reset_joint_positions()
        if q_reset is None:
            print("Reset skipped: no robot.reset_joint_positions or initial_match_joint_pos configured")
            return
        print("Moving robot to reset joint positions...")
        self.robot.move_to_joint_positions(q_reset, duration_s=self.reset_duration_s)

    def run_episode(self, episode_idx: int) -> dict[str, Any]:
        print("\n" + "=" * 30)
        print(f"Episode {episode_idx + 1}")
        print("=" * 30)
        self.current_episode_idx = episode_idx
        self._start_episode_recording()

        try:
            self._reset_robot_if_needed()
            self.robot.warmup_current_state(duration_s=self.warmup_seconds)
            self.sensors.clear_ft_buffer()
            self.policy.reset()
            self.action_buffer.clear()
            self.last_q_target = None
            self.end_episode_requested = False

            step = 0
            ik_failures = 0
            position_errors: list[float] = []
            rotation_errors: list[float] = []
            episode_start_time = time.perf_counter()

            while step < self.max_steps and not self.stop_requested and not self.end_episode_requested:
                self._poll_keyboard()
                if self.stop_requested or self.end_episode_requested:
                    break

                if not self.robot.is_connected():
                    raise RuntimeError("Lost connection to franka_server")

                _, forcevla_obs = self._build_policy_observation()
                action_chunk = self.policy.infer(forcevla_obs)
                action_chunk = self._normalize_action_chunk(action_chunk)

                if self.action_execution_mode == "full":
                    num_actions = action_chunk.shape[0]
                elif self.action_execution_mode in {"partial", "ensemble"}:
                    num_actions = min(self.action_execution_steps, action_chunk.shape[0])
                else:
                    raise ValueError(f"Unknown action_execution_mode: {self.action_execution_mode}")

                for action_idx in range(num_actions):
                    self._poll_keyboard()
                    if self.stop_requested or self.end_episode_requested or step >= self.max_steps:
                        break
                    if self.action_execution_mode == "ensemble":
                        action = self._temporal_ensemble_action(action_chunk, action_idx)
                    else:
                        action = action_chunk[action_idx]

                    stats = self._execute_action(action)
                    position_errors.append(float(stats["position_error"]))
                    rotation_errors.append(float(stats["rotation_error"]))
                    if not bool(stats["ik_success"]):
                        ik_failures += 1
                    step += 1

                elapsed = time.perf_counter() - episode_start_time
                last_pos_error = position_errors[-1] if position_errors else float("nan")
                last_rot_error = rotation_errors[-1] if rotation_errors else float("nan")
                print(
                    f"Steps: {step}/{self.max_steps} | "
                    f"IK failures: {ik_failures} | "
                    f"last pos err: {last_pos_error:.4f} m | "
                    f"last rot err: {last_rot_error:.4f} rad | "
                    f"time: {elapsed:.1f}s"
                )

            episode_time = time.perf_counter() - episode_start_time
            return {
                "episode_idx": episode_idx,
                "total_steps": step,
                "episode_time": episode_time,
                "ik_failures": ik_failures,
                "mean_position_error": float(np.mean(position_errors)) if position_errors else float("nan"),
                "mean_rotation_error": float(np.mean(rotation_errors)) if rotation_errors else float("nan"),
            }
        finally:
            self._finalize_display_recording(upload=True, reason=f"episode {episode_idx + 1} end")

    def run(self) -> list[dict[str, Any]]:
        print(f"Starting ForceVLA wipe-board inference for {self.num_episodes} episode(s)")
        if self.keyboard.enabled:
            print("Keyboard controls: press r to start/stop three-view recording, n to end current episode, q to stop the run.")
        if self.recording_auto_start_each_episode:
            print("Three-view recording auto-starts at the beginning of each episode.")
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

        print("\n" + "=" * 30)
        print("Inference Summary")
        print("=" * 30)
        for stats in stats_all:
            print(
                f"Episode {stats['episode_idx'] + 1}: "
                f"steps={stats['total_steps']}, "
                f"time={stats['episode_time']:.1f}s, "
                f"ik_failures={stats['ik_failures']}, "
                f"mean_pos_err={stats['mean_position_error']:.4f} m, "
                f"mean_rot_err={stats['mean_rotation_error']:.4f} rad"
            )
        return stats_all

    def close(self) -> None:
        self._finalize_display_recording(upload=True, reason="shutdown")
        if self.policy is not None:
            self.policy.close()
        if self.robot is not None:
            self.robot.close()
        if self.sensors is not None:
            self.sensors.close()
        if hasattr(self, "keyboard"):
            self.keyboard.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="ForceVLA wipe-board remote inference runner")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=str(Path(__file__).with_name("config_remote_forcevla_wipe_board.yaml")),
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
    args = parser.parse_args()

    config_path = resolve_path(args.config, Path.cwd())
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {args.config}")
    config = load_yaml(config_path)

    if args.num_episodes is not None:
        config.setdefault("inference", {})["num_episodes"] = args.num_episodes
    if args.max_steps is not None:
        config.setdefault("inference", {})["max_steps"] = args.max_steps

    runner: ForceVLAWipeBoardInferenceRunner | None = None

    def _handle_signal(signum, _frame) -> None:
        print(f"Received signal {signum}, stopping after current step...")
        if runner is not None:
            runner.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        runner = ForceVLAWipeBoardInferenceRunner(config=config, config_path=config_path)
        runner.run()
    finally:
        if runner is not None:
            runner.close()


if __name__ == "__main__":
    main()
