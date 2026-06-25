#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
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
for path in [ROOT, ROOT / "factr_teleoperator" / "src", ROOT / "residual_model_no_prediction"]:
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
    ) -> None:
        try:
            import torch
            from residual_model_no_prediction.models import build_model
            from residual_model_no_prediction.normalizer import SampleNormalizer
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Residual no-prediction inference requires torch and residual_model_no_prediction dependencies in the active Python "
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
            or int(model_cfg.get("force_encoder", {}).get("input_dim", 360)) // 6
        )
        self.state_dim = 7
        self.force_dim = 6
        self.q_dim = 7

        self.other_input_dim = (
            self.horizon * self.q_dim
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
        future_base_action: np.ndarray,
        state: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        force_history = np.asarray(force_history, dtype=np.float32).reshape(
            self.force_history_len,
            self.force_dim,
        )
        future_base_action = np.asarray(future_base_action, dtype=np.float32).reshape(self.horizon, self.q_dim)
        state = np.asarray(state, dtype=np.float32).reshape(self.state_dim)

        force_history_n = self.normalizer.normalize("force_history_wrench_filtered", force_history)
        other_parts = [
            self.normalizer.normalize("future_base_action", future_base_action).reshape(-1),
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
        self.residual_cfg = config.get("residual", {})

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
            raise ValueError("Residual no-prediction inference does not support action_execution_mode=ensemble")

        self.reactive_step = max(
            1,
            int(self.residual_cfg.get("execution_steps", 3)),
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
            )
            if self.reactive_step > self.residual_model.horizon:
                raise ValueError(
                    f"residual.execution_steps/reactive_step={self.reactive_step} exceeds residual horizon "
                    f"{self.residual_model.horizon}"
                )

        self.stop_requested = False
        self.end_episode_requested = False
        self.last_q_target: np.ndarray | None = None
        self._residual_gate_prob_lpf: float | None = None
        self._residual_gate_enabled = False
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
    ) -> np.ndarray:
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
        return q_cmd.astype(np.float32, copy=False)

    def _reset_robot_if_needed(self) -> None:
        if not self.reset_before_start:
            return
        q_reset = self.robot.get_default_reset_joint_positions()
        if q_reset is None:
            print("Reset skipped: no robot.reset_joint_positions or initial_match_joint_pos configured")
            return
        print("Moving robot to reset joint positions...")
        self.robot.move_to_joint_positions(q_reset, duration_s=self.reset_duration_s)

    def _force_history_for_residual(self) -> np.ndarray:
        if self.residual_model is None:
            return np.zeros((0, 6), dtype=np.float32)
        history = self.sensors.get_wrench_filtered_history()
        return _tail_or_pad_rows(history, self.residual_model.force_history_len, 6)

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
        start_idx: int,
    ) -> tuple[FutureQChunk, np.ndarray, ResidualGateInfo]:
        if self.residual_model is None:
            raise RuntimeError("Residual model is not enabled")

        future_q = self._solve_future_q_chunk(action_chunk, start_idx, self.residual_model.horizon)
        force_history = self._force_history_for_residual()
        state = self.robot.get_observation().q.astype(np.float32, copy=False)

        delta_q, gate_prob = self.residual_model.predict_delta_q(
            force_history=force_history,
            future_base_action=future_q.q_targets,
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
        print(f"Residual No-Prediction Reactive Episode {episode_idx + 1}")
        print("=" * 50)

        self._reset_robot_if_needed()
        self.robot.warmup_current_state(duration_s=self.warmup_seconds)
        self.sensors.clear_ft_buffer()
        self.policy.reset()
        self.last_q_target = None
        self._residual_gate_prob_lpf = None
        self._residual_gate_enabled = False
        self.end_episode_requested = False

        step = 0
        ik_failures = 0
        residual_calls = 0
        residual_triggered = 0
        position_errors: list[float] = []
        rotation_errors: list[float] = []
        residual_norms: list[float] = []
        residual_gate_probs: list[float] = []
        residual_gate_filtered_probs: list[float] = []
        residual_gate_enabled_calls = 0
        episode_start_time = time.perf_counter()

        while step < self.max_steps and not self.stop_requested and not self.end_episode_requested:
            self._poll_keyboard()
            if self.stop_requested or self.end_episode_requested:
                break

            if not self.robot.is_connected():
                raise RuntimeError("Lost connection to franka_server")

            _, genie_obs = self._build_policy_observation()
            response = self.policy.infer_with_response(genie_obs, self.use_ft_data)
            action_chunk = self._normalize_action_chunk(response["actions"])

            if self.action_execution_mode == "full":
                num_actions = action_chunk.shape[0]
            elif self.action_execution_mode == "partial":
                num_actions = min(self.action_execution_steps, action_chunk.shape[0])
            else:
                raise ValueError(f"Unknown action_execution_mode: {self.action_execution_mode}")

            action_idx = 0
            executed_steps = 0
            last_gate_info: ResidualGateInfo | None = None

            while action_idx < num_actions:
                self._poll_keyboard()
                if self.stop_requested or self.end_episode_requested or step >= self.max_steps:
                    break

                window_len = min(self.reactive_step, num_actions - action_idx, self.max_steps - step)
                if window_len <= 0:
                    break

                if self.residual_model is not None:
                    future_q, predicted_delta_q, gate_info = self._predict_residual_for_future(
                        action_chunk=action_chunk,
                        start_idx=action_idx,
                    )
                    residual_delta_window = predicted_delta_q[:window_len]
                    residual_calls += 1
                    last_gate_info = gate_info
                    residual_gate_probs.append(gate_info.raw_prob)
                    residual_gate_filtered_probs.append(gate_info.filtered_prob)
                    if gate_info.enabled:
                        residual_triggered += 1
                        residual_gate_enabled_calls += 1
                    print(
                        f"Residual prediction at step {step}: "
                        f"gate_p={gate_info.raw_prob:.3f}, gate_lpf={gate_info.filtered_prob:.3f}, "
                        f"gate_enabled={gate_info.enabled}, "
                        f"delta_max={float(np.max(np.abs(residual_delta_window))):.5f} rad"
                    )
                else:
                    future_q = self._solve_future_q_chunk(action_chunk, action_idx, window_len)
                    residual_delta_window = np.zeros((window_len, 7), dtype=np.float32)

                window_executed_steps = 0
                for offset in range(window_len):
                    self._poll_keyboard()
                    if self.stop_requested or self.end_episode_requested or step >= self.max_steps:
                        break

                    q_cmd = self._execute_joint_target(
                        base_q_target=future_q.q_targets[offset],
                        residual_delta_q=residual_delta_window[offset],
                        action=action_chunk[action_idx + offset],
                    )
                    del q_cmd

                    if not bool(future_q.ik_success[offset]):
                        ik_failures += 1
                    position_errors.append(float(future_q.position_error[offset]))
                    rotation_errors.append(float(future_q.rotation_error[offset]))
                    if np.any(np.abs(residual_delta_window[offset]) > 0.0):
                        residual_norms.append(float(np.linalg.norm(residual_delta_window[offset])))
                    step += 1
                    executed_steps += 1
                    window_executed_steps += 1

                if window_executed_steps == 0:
                    break

                future_start_idx = action_idx + window_executed_steps
                action_idx = future_start_idx

            if executed_steps == 0:
                continue

            elapsed = time.perf_counter() - episode_start_time
            last_pos_error = position_errors[-1] if position_errors else float("nan")
            last_rot_error = rotation_errors[-1] if rotation_errors else float("nan")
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
                f"gate={gate_text} | "
                f"residual_calls={residual_calls} | "
                f"time: {elapsed:.1f}s"
            )

        episode_time = time.perf_counter() - episode_start_time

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
        }

    def run(self) -> list[dict[str, Any]]:
        print(f"Starting residual no-prediction reactive inference for {self.num_episodes} episode(s)")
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
                f"device={self.residual_model.device}"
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
    parser = argparse.ArgumentParser(description="Genie residual no-force-prediction reactive remote inference runner")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=str(Path(__file__).with_name("config_remote_joint_residual_no_prediction_reactive.yaml")),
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
