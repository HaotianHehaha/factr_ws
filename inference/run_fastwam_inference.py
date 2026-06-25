#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import pickle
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
for path in [ROOT, ROOT / "factr_teleoperator" / "src"]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from inference.fastwam_policy import FastWAMPolicyClient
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


def mean_or_nan(values: list[float], *, ignore_nan: bool = False) -> float:
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float32)
    if ignore_nan:
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float("nan")
    return float(np.mean(arr))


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


class FastWAMInferenceRunner:
    def __init__(self, config: dict[str, Any], config_path: str | Path):
        self.config = config
        self.config_path = Path(config_path).resolve()
        self.config_dir = self.config_path.parent

        self.franka_cfg = config.get("franka", {})
        self.fastwam_cfg = config.get("fastwam", {})
        self.inference_cfg = config.get("inference", {})
        self.robot_cfg = config.get("robot", {})
        self.ik_cfg = config.get("ik", {})
        self.sensors_cfg = config.get("sensors", {})

        self.max_steps = int(self.inference_cfg.get("max_steps", 500))
        self.num_episodes = int(self.inference_cfg.get("num_episodes", 1))
        self.control_hz = float(self.inference_cfg.get("control_hz", self.franka_cfg.get("hz", 10)))
        self.action_execution_mode = str(self.inference_cfg.get("action_execution_mode", "partial"))
        self.action_execution_steps = int(self.inference_cfg.get("action_execution_steps", 2))
        self.temporal_ensemble_exp = float(self.inference_cfg.get("temporal_ensemble_exp", 0.01))
        max_joint_delta = self.inference_cfg.get("max_joint_delta", 0.15)
        self.max_joint_delta = None if max_joint_delta is None else float(max_joint_delta)
        self.reset_before_start = bool(self.franka_cfg.get("reset_before_start", True))
        self.reset_duration_s = float(self.robot_cfg.get("reset_duration_s", 3.0))
        self.warmup_seconds = float(self.robot_cfg.get("warmup_seconds", 0.5))
        self.camera_order = list(self.fastwam_cfg.get("camera_order", ["side_1", "side_2", "wrist"]))
        self.action_space = str(self.fastwam_cfg.get("action_space", "ee_pose")).lower()
        if self.action_space in {"pose", "cartesian", "cartesian_pose", "ee"}:
            self.action_space = "ee_pose"
        if self.action_space in {"joint", "joint_position", "joint_positions"}:
            self.action_space = "joint_qcmd"
        if self.action_space not in {"ee_pose", "joint_qcmd"}:
            raise ValueError(f"Unsupported fastwam.action_space: {self.action_space!r}")
        self.action_dim = int(self.fastwam_cfg.get("action_dim", 8 if self.action_space == "ee_pose" else 7))

        self.stop_requested = False
        self.end_episode_requested = False
        self.action_buffer: list[tuple[np.ndarray, np.ndarray]] = []
        self.last_q_target: np.ndarray | None = None
        self.keyboard = KeyboardController()

        teleop_config_default = ROOT / "factr_teleoperator" / "src" / "factr_teleop" / "configs" / "franka_real.yaml"
        teleop_config_path = resolve_path(self.robot_cfg.get("teleop_config_path", teleop_config_default), self.config_dir)
        if teleop_config_path is None:
            raise ValueError("robot.teleop_config_path is required")

        xml_default = ROOT / "factr_teleoperator" / "franka_fr3" / "fr3_with_hand.xml"
        xml_path = resolve_path(self.ik_cfg.get("xml_path", xml_default), self.config_dir)
        if self.action_space == "ee_pose" and xml_path is None:
            raise ValueError("ik.xml_path is required for fastwam.action_space=ee_pose")

        display_image = bool(self.sensors_cfg.get("display_image", self.franka_cfg.get("display_image", False)))
        enable_force = bool(self.sensors_cfg.get("enable_force", False))

        self.sensors = SensorSuite(
            camera_order=self.camera_order,
            camera_configs=self.sensors_cfg.get("realsense_cameras"),
            ati_config=self.sensors_cfg.get("ati_config"),
            image_crops=self.sensors_cfg.get("image_crop"),
            force_sampling_hz=float(self.sensors_cfg.get("force_sampling_hz", 120.0)),
            force_cutoff_hz=float(self.sensors_cfg.get("force_cutoff_hz", 10.0)),
            force_lowpass_order=int(self.sensors_cfg.get("force_lowpass_order", 2)),
            force_chunk_size=int(self.sensors_cfg.get("force_chunk_size", 60)),
            display_image=display_image,
            enable_force=enable_force,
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

        self.ik: MuJoCoIKBridge | None = None
        if self.action_space == "ee_pose":
            self.ik = MuJoCoIKBridge(
                xml_path=str(xml_path),
                frame_type=str(self.ik_cfg.get("frame_type", "site")),
                frame_name=str(self.ik_cfg.get("frame_name", "custom_tcp")),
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

        self.policy = FastWAMPolicyClient(config, config_base_dir=self.config_dir)
        if "action_dim" not in self.fastwam_cfg:
            self.action_dim = self.policy.action_dim
        self._validate_action_shape()

    def _validate_action_shape(self) -> None:
        if self.action_space == "ee_pose" and self.action_dim < 8:
            raise ValueError(f"Expected FastWAM ee_pose action_dim >= 8, got {self.action_dim}")
        if self.action_space == "joint_qcmd" and self.action_dim < 7:
            raise ValueError(f"Expected FastWAM joint_qcmd action_dim >= 7, got {self.action_dim}")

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
                    print("Keyboard: ending current episode after current step.")
                self.request_next_episode()
            elif key == "q":
                if not self.stop_requested:
                    print("Keyboard: stopping after current step.")
                self.request_stop()

    def _build_policy_observation(self) -> tuple[np.ndarray, dict[str, Any]]:
        robot_obs = self.robot.get_observation()
        images = self.sensors.get_images()
        fastwam_obs = self.policy.prepare_observation(
            q=robot_obs.q.astype(np.float32).copy(),
            ee_pose=robot_obs.ee_pose.astype(np.float32).copy(),
            gripper_state=robot_obs.gripper_state.astype(np.float32).copy(),
            images=images,
        )
        return robot_obs.q.copy(), fastwam_obs

    def _normalize_action_chunk(self, actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[1] < self.action_dim:
            raise ValueError(f"Expected FastWAM action chunk dim >= {self.action_dim}, got {actions.shape}")
        if actions.shape[1] > self.action_dim:
            actions = actions[:, : self.action_dim]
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

    def _execute_ee_pose_action(self, action: np.ndarray) -> dict[str, float | bool]:
        if self.ik is None:
            raise RuntimeError("IK bridge is not initialized")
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

        return {
            "raw_delta_max": float(np.max(np.abs(raw_delta))),
            "command_delta_max": float(np.max(np.abs(command_delta))),
            "raw_delta_l2": float(np.linalg.norm(raw_delta)),
            "command_delta_l2": float(np.linalg.norm(command_delta)),
            "clipped": was_clipped,
            "ik_success": bool(ik_result.success),
            "position_error": float(ik_result.position_error),
            "rotation_error": float(ik_result.rotation_error),
        }

    def _execute_joint_action(self, action: np.ndarray) -> dict[str, float | bool]:
        q_target_raw = action[:7].astype(np.float32, copy=True)
        robot_obs = self.robot.get_observation()
        q_target = clip_joint_delta(q_target_raw, robot_obs.q, self.max_joint_delta)
        self.robot.send_joint_command(q_target)
        if action.shape[0] >= 8:
            self.robot.update_gripper_state(float(action[7]))
        self.last_q_target = q_target.astype(np.float32, copy=False)

        raw_delta = q_target_raw - robot_obs.q
        command_delta = q_target - robot_obs.q
        was_clipped = bool(np.any(np.abs(q_target - q_target_raw) > 1e-6))

        return {
            "raw_delta_max": float(np.max(np.abs(raw_delta))),
            "command_delta_max": float(np.max(np.abs(command_delta))),
            "raw_delta_l2": float(np.linalg.norm(raw_delta)),
            "command_delta_l2": float(np.linalg.norm(command_delta)),
            "clipped": was_clipped,
            "ik_success": True,
            "position_error": float("nan"),
            "rotation_error": float("nan"),
        }

    def _execute_action(self, action: np.ndarray) -> dict[str, float | bool]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] < self.action_dim:
            raise ValueError(f"Expected action to have at least {self.action_dim} dims, got {action.shape}")
        if self.action_space == "ee_pose":
            stats = self._execute_ee_pose_action(action)
        else:
            stats = self._execute_joint_action(action)

        time.sleep(max(0.0, 1.0 / self.control_hz - 0.004))
        return stats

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
        print("\n" + "=" * 50)
        print(f"Episode {episode_idx + 1}")
        print("=" * 50)

        self._reset_robot_if_needed()
        self.robot.warmup_current_state(duration_s=self.warmup_seconds)
        self.sensors.clear_ft_buffer()
        self.policy.reset()
        self.action_buffer.clear()
        self.last_q_target = None
        self.end_episode_requested = False

        step = 0
        ik_failures = 0
        clipped_steps = 0
        raw_delta_maxes: list[float] = []
        command_delta_maxes: list[float] = []
        raw_delta_l2s: list[float] = []
        command_delta_l2s: list[float] = []
        position_errors: list[float] = []
        rotation_errors: list[float] = []
        observation_times: list[float] = []
        inference_times: list[float] = []
        action_chunk_execution_times: list[float] = []
        episode_start_time = time.perf_counter()

        while step < self.max_steps and not self.stop_requested and not self.end_episode_requested:
            self._poll_keyboard()
            if self.stop_requested or self.end_episode_requested:
                break

            if not self.robot.is_connected():
                raise RuntimeError("Lost connection to franka_server")

            observation_start_time = time.perf_counter()
            _, fastwam_obs = self._build_policy_observation()
            observation_time = time.perf_counter() - observation_start_time
            observation_times.append(observation_time)

            inference_start_time = time.perf_counter()
            # debug_dir = Path("/home/hanyu/Code/factr_ws/inference/tmp")
            # debug_dir.mkdir(parents=True, exist_ok=True)
            # with open(debug_dir / "fastwam_obs.pkl", "wb") as f:
            #     pickle.dump(fastwam_obs, f)
            # import pdb; pdb.set_trace()
            action_chunk = self.policy.infer(fastwam_obs)
            action_chunk = self._normalize_action_chunk(action_chunk)
            # print(action_chunk[:2])
            # import pdb; pdb.set_trace()
            inference_time = time.perf_counter() - inference_start_time
            inference_times.append(inference_time)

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
                else:
                    action = action_chunk[action_idx]

                stats = self._execute_action(action)
                raw_delta_maxes.append(float(stats["raw_delta_max"]))
                command_delta_maxes.append(float(stats["command_delta_max"]))
                raw_delta_l2s.append(float(stats["raw_delta_l2"]))
                command_delta_l2s.append(float(stats["command_delta_l2"]))
                position_errors.append(float(stats["position_error"]))
                rotation_errors.append(float(stats["rotation_error"]))
                if bool(stats["clipped"]):
                    clipped_steps += 1
                if not bool(stats["ik_success"]):
                    ik_failures += 1
                step += 1
            action_chunk_execution_time = time.perf_counter() - action_chunk_execution_start_time
            action_chunk_execution_times.append(action_chunk_execution_time)

            elapsed = time.perf_counter() - episode_start_time
            last_raw_delta_max = raw_delta_maxes[-1] if raw_delta_maxes else float("nan")
            last_command_delta_max = command_delta_maxes[-1] if command_delta_maxes else float("nan")
            last_pos_error = position_errors[-1] if position_errors else float("nan")
            last_rot_error = rotation_errors[-1] if rotation_errors else float("nan")
            print(
                f"Steps: {step}/{self.max_steps} | "
                f"clipped: {clipped_steps} | "
                f"IK failures: {ik_failures} | "
                f"obs: {observation_time * 1e3:.1f} ms | "
                f"infer: {inference_time * 1e3:.1f} ms | "
                f"exec chunk: {action_chunk_execution_time * 1e3:.1f} ms | "
                f"last raw dq max: {last_raw_delta_max:.4f} rad | "
                f"last cmd dq max: {last_command_delta_max:.4f} rad | "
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
            "clipped_steps": clipped_steps,
            "mean_raw_delta_max": mean_or_nan(raw_delta_maxes),
            "mean_command_delta_max": mean_or_nan(command_delta_maxes),
            "mean_raw_delta_l2": mean_or_nan(raw_delta_l2s),
            "mean_command_delta_l2": mean_or_nan(command_delta_l2s),
            "mean_position_error": mean_or_nan(position_errors, ignore_nan=True),
            "mean_rotation_error": mean_or_nan(rotation_errors, ignore_nan=True),
            "mean_observation_time_s": mean_or_nan(observation_times),
            "mean_inference_time_s": mean_or_nan(inference_times),
            "mean_action_chunk_execution_time_s": (
                mean_or_nan(action_chunk_execution_times)
            ),
        }

    def run(self) -> list[dict[str, Any]]:
        print(
            f"Starting FastWAM {self.action_space} inference for "
            f"{self.num_episodes} episode(s)"
        )
        if self.keyboard.enabled:
            print("Keyboard controls: press n to end current episode, q to stop the run.")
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
                f"clipped_steps={stats['clipped_steps']}, "
                f"ik_failures={stats['ik_failures']}, "
                f"mean_cmd_dq_max={stats['mean_command_delta_max']:.4f} rad, "
                f"mean_pos_err={stats['mean_position_error']:.4f} m, "
                f"mean_rot_err={stats['mean_rotation_error']:.4f} rad"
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
    parser = argparse.ArgumentParser(description="FastWAM remote inference runner")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=str(Path(__file__).with_name("config_remote_fastwam_wipe_board.yaml")),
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

    runner = FastWAMInferenceRunner(config=config, config_path=config_path)

    def _handle_signal(signum, _frame) -> None:
        print(f"Received signal {signum}, stopping after current step...")
        runner.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
