#!/usr/bin/env python3
from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
import zmq


ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "factr_teleoperator" / "src"]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from factr_teleop.proto import teleop_pb2  # noqa: E402
from inference.ik_bridge import MuJoCoIKBridge  # noqa: E402


RESET_Q = np.asarray(
    [0.0, -np.pi / 4.0, 0.0, -3.0 * np.pi / 4.0, 0.0, np.pi / 2.0, np.pi / 4.0],
    dtype=np.float64,
)
DEFAULT_CONFIG = ROOT / "inference" / "config" / "config_remote_joint.yaml"
DEFAULT_TELEOP_CONFIG = (
    ROOT / "factr_teleoperator" / "src" / "factr_teleop" / "configs" / "franka_real.yaml"
)
DEFAULT_XML = ROOT / "factr_teleoperator" / "franka_fr3" / "fr3_with_hand.xml"


@dataclass
class FrankaState:
    q: np.ndarray
    dq: np.ndarray
    ee_pose_matrix: np.ndarray
    timestamp_us: int


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(path_value: str | Path | None, base_dir: Path) -> Path | None:
    if path_value is None:
        return None
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def quintic_smoothstep(alpha: np.ndarray | float) -> np.ndarray | float:
    return 10.0 * alpha**3 - 15.0 * alpha**4 + 6.0 * alpha**5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Move Franka to reset, execute a fixed base-frame Cartesian box trajectory "
            "with MuJoCo IK, then return to reset."
        )
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Inference YAML used for robot and ik defaults.",
    )
    parser.add_argument(
        "--teleop-config",
        help="Override robot.teleop_config_path / default franka_real.yaml.",
    )
    parser.add_argument("--xml-path", help="Override ik.xml_path.")
    parser.add_argument("--control-hz", type=float, default=None)
    parser.add_argument("--reset-duration-s", type=float, default=None)
    parser.add_argument("--cartesian-speed", type=float, default=0.03, help="m/s")
    parser.add_argument("--min-segment-duration-s", type=float, default=1.5)
    parser.add_argument("--pause-s", type=float, default=5.0)
    parser.add_argument("--warmup-s", type=float, default=0.7)
    parser.add_argument("--final-hold-s", type=float, default=2.0)
    parser.add_argument("--state-timeout-s", type=float, default=None)
    parser.add_argument("--disconnect-timeout-s", type=float, default=None)
    parser.add_argument("--max-ik-position-error", type=float, default=0.006)
    parser.add_argument("--max-ik-rotation-error", type=float, default=0.10)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan and solve IK without connecting to franka_server or sending commands.",
    )
    return parser.parse_args()


class FrankaCommandPublisher:
    def __init__(self, bind_ip: str, port: int):
        self._ctx = zmq.Context()
        self._socket = self._ctx.socket(zmq.PUB)
        self._socket.setsockopt(zmq.CONFLATE, 1)
        self._addr = f"tcp://{bind_ip}:{int(port)}"
        self._socket.bind(self._addr)

    @property
    def address(self) -> str:
        return self._addr

    def send(self, q: np.ndarray) -> None:
        cmd = teleop_pb2.LeaderCommand()
        cmd.joint_positions.extend(np.asarray(q, dtype=np.float64).reshape(7).tolist())
        cmd.timestamp_us = int(time.time() * 1e6)
        cmd.control_mode = teleop_pb2.LeaderCommand.MODE_INFERENCE
        self._socket.send(cmd.SerializeToString(), flags=zmq.NOBLOCK)

    def close(self) -> None:
        self._socket.close(0)
        self._ctx.term()


class FrankaStateSubscriber:
    def __init__(self, franka_ip: str, state_port: int):
        self._ctx = zmq.Context()
        self._socket = self._ctx.socket(zmq.SUB)
        self._socket.setsockopt(zmq.CONFLATE, 1)
        self._addr = f"tcp://{franka_ip}:{int(state_port)}"
        self._socket.connect(self._addr)
        self._socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._lock = threading.Lock()
        self._latest: FrankaState | None = None
        self._last_recv_time: float | None = None
        self._running = True
        self._thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._thread.start()

    @property
    def address(self) -> str:
        return self._addr

    def _receive_loop(self) -> None:
        while self._running:
            try:
                msg = self._socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                time.sleep(0.001)
                continue
            except zmq.ZMQError:
                break

            proto = teleop_pb2.FollowerState()
            if not proto.ParseFromString(msg):
                continue
            q = np.asarray(proto.joint_positions, dtype=np.float64)
            dq = np.asarray(proto.joint_velocities, dtype=np.float64)
            ee_flat = np.asarray(proto.ee_pose, dtype=np.float64)
            if q.size != 7 or ee_flat.size != 16:
                continue
            state = FrankaState(
                q=q,
                dq=dq,
                ee_pose_matrix=ee_flat.reshape((4, 4), order="F"),
                timestamp_us=int(proto.timestamp_us),
            )
            with self._lock:
                self._latest = state
                self._last_recv_time = time.monotonic()

    def wait_for_state(self, timeout_s: float) -> FrankaState:
        start = time.monotonic()
        while True:
            state = self.get_state()
            if state is not None:
                return state
            if time.monotonic() - start > timeout_s:
                raise TimeoutError(f"Timed out waiting for FollowerState from {self._addr}")
            time.sleep(0.02)

    def get_state(self) -> FrankaState | None:
        with self._lock:
            return self._latest

    def is_connected(self, timeout_s: float) -> bool:
        with self._lock:
            if self._last_recv_time is None:
                return False
            return time.monotonic() - self._last_recv_time <= timeout_s

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._socket.close(0)
        self._ctx.term()


def make_ik(config: dict[str, Any], config_dir: Path, xml_override: str | None) -> MuJoCoIKBridge:
    ik_cfg = config.get("ik", {})
    xml_path = resolve_path(xml_override or ik_cfg.get("xml_path", DEFAULT_XML), config_dir)
    if xml_path is None:
        raise ValueError("ik.xml_path is required")

    return MuJoCoIKBridge(
        xml_path=str(xml_path),
        frame_type=str(ik_cfg.get("frame_type", "site")),
        frame_name=str(ik_cfg.get("frame_name", "custom_tcp")),
        keyframe=ik_cfg.get("keyframe"),
        joint_names=ik_cfg.get("joint_names"),
        max_iters=int(ik_cfg.get("max_iters", 200)),
        damping=float(ik_cfg.get("damping", 0.03)),
        step_size=float(ik_cfg.get("step_size", 0.7)),
        position_tolerance=float(ik_cfg.get("position_tolerance", 0.002)),
        rotation_tolerance=float(ik_cfg.get("rotation_tolerance", 0.04)),
        position_weight=float(ik_cfg.get("position_weight", 1.0)),
        rotation_weight=float(ik_cfg.get("rotation_weight", 0.35)),
    )


def make_waypoints() -> list[tuple[str, np.ndarray]]:
    offsets = [
        ("origin", [0.0, 0.0, 0.0]),
        ("+x 20cm", [0.20, 0.0, 0.0]),
        ("+y 10cm", [0.20, 0.10, 0.0]),
        ("-z 10cm", [0.20, 0.10, -0.10]),
        ("-x 20cm", [0.0, 0.10, -0.10]),
        ("-y 10cm", [0.0, 0.0, -0.10]),
        ("+z 10cm / origin", [0.0, 0.0, 0.0]),
    ]
    return [(name, np.asarray(offset, dtype=np.float64)) for name, offset in offsets]


def plan_cartesian_trajectory(
    ik: MuJoCoIKBridge,
    control_hz: float,
    cartesian_speed: float,
    min_segment_duration_s: float,
    max_position_error: float,
    max_rotation_error: float,
) -> list[tuple[str, np.ndarray, float]]:
    reset_pose = ik.get_current_pose7(RESET_Q).astype(np.float64)
    fixed_quat = reset_pose[3:7].copy()
    waypoints = make_waypoints()
    q_seed = RESET_Q.copy()
    planned: list[tuple[str, np.ndarray, float]] = []

    for segment_idx in range(1, len(waypoints)):
        segment_name, end_offset = waypoints[segment_idx]
        _, start_offset = waypoints[segment_idx - 1]
        distance = float(np.linalg.norm(end_offset - start_offset))
        duration_s = max(float(min_segment_duration_s), distance / max(cartesian_speed, 1e-6))
        steps = max(2, int(round(duration_s * control_hz)))
        for step_idx in range(1, steps + 1):
            alpha = step_idx / steps
            smooth_alpha = float(quintic_smoothstep(alpha))
            offset = start_offset + smooth_alpha * (end_offset - start_offset)
            target_pose = reset_pose.copy()
            target_pose[:3] = reset_pose[:3] + offset
            target_pose[3:7] = fixed_quat

            result = ik.solve(target_pose, q_seed)
            if (
                not result.success
                or result.position_error > max_position_error
                or result.rotation_error > max_rotation_error
            ):
                raise RuntimeError(
                    f"IK failed on segment {segment_name} step {step_idx}/{steps}: "
                    f"success={result.success}, pos_err={result.position_error:.4f} m, "
                    f"rot_err={result.rotation_error:.4f} rad"
                )
            q_seed = result.q_target.astype(np.float64)
            planned.append((segment_name, q_seed.copy(), duration_s))

    return planned


def send_for_duration(
    publisher: FrankaCommandPublisher,
    q: np.ndarray,
    duration_s: float,
    control_hz: float,
    stop_requested: callable,
) -> None:
    period_s = 1.0 / control_hz
    end_time = time.monotonic() + max(0.0, duration_s)
    while not stop_requested() and time.monotonic() < end_time:
        loop_start = time.monotonic()
        publisher.send(q)
        time.sleep(max(0.0, period_s - (time.monotonic() - loop_start)))


def execute_joint_path(
    publisher: FrankaCommandPublisher,
    q_path: np.ndarray,
    control_hz: float,
    stop_requested: callable,
) -> np.ndarray:
    period_s = 1.0 / control_hz
    last_q = np.asarray(q_path[0], dtype=np.float64)
    for q_cmd in q_path:
        if stop_requested():
            break
        loop_start = time.monotonic()
        last_q = np.asarray(q_cmd, dtype=np.float64)
        publisher.send(last_q)
        time.sleep(max(0.0, period_s - (time.monotonic() - loop_start)))
    return last_q


class FixedBaseTrajectoryRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.stop_requested = False
        self.config_path = Path(args.config).expanduser().resolve()
        self.config = load_yaml(self.config_path)
        self.config_dir = self.config_path.parent

        franka_cfg = self.config.get("franka", {})
        robot_cfg = self.config.get("robot", {})
        self.control_hz = float(args.control_hz or self.config.get("inference", {}).get("control_hz", franka_cfg.get("hz", 30.0)))
        self.reset_duration_s = float(args.reset_duration_s or robot_cfg.get("reset_duration_s", 4.0))
        self.state_timeout_s = float(args.state_timeout_s or robot_cfg.get("wait_for_state_timeout_s", 10.0))
        self.disconnect_timeout_s = float(args.disconnect_timeout_s or robot_cfg.get("disconnect_timeout_s", 1.0))

        teleop_config = resolve_path(
            args.teleop_config or robot_cfg.get("teleop_config_path", DEFAULT_TELEOP_CONFIG),
            self.config_dir,
        )
        if teleop_config is None:
            raise ValueError("robot.teleop_config_path is required")
        self.teleop_config = teleop_config
        self.teleop = load_yaml(teleop_config)
        self.real_cfg = self.teleop.get("franka_real", {})

        self.ik = make_ik(self.config, self.config_dir, args.xml_path)
        self.publisher: FrankaCommandPublisher | None = None
        self.subscriber: FrankaStateSubscriber | None = None

    def request_stop(self, *_args: object) -> None:
        self.stop_requested = True

    def _stop_requested(self) -> bool:
        return self.stop_requested

    def _build_reset_path(self, q_start: np.ndarray) -> np.ndarray:
        return self._build_joint_path(q_start, RESET_Q, self.reset_duration_s)

    def _build_joint_path(self, q_start: np.ndarray, q_target: np.ndarray, duration_s: float) -> np.ndarray:
        steps = max(2, int(round(float(duration_s) * self.control_hz)))
        alphas = quintic_smoothstep(np.linspace(0.0, 1.0, steps, dtype=np.float64))
        q_start = np.asarray(q_start, dtype=np.float64).reshape(7)
        q_target = np.asarray(q_target, dtype=np.float64).reshape(7)
        return q_start[None, :] + alphas[:, None] * (q_target[None, :] - q_start[None, :])

    def _print_plan_summary(self, planned: list[tuple[str, np.ndarray, float]]) -> None:
        counts: dict[str, int] = {}
        durations: dict[str, float] = {}
        for name, _, duration_s in planned:
            counts[name] = counts.get(name, 0) + 1
            durations[name] = duration_s
        print("[trajectory] Cartesian segments:")
        for name, _offset in make_waypoints()[1:]:
            print(f"  {name}: {counts.get(name, 0)} IK points, move {durations.get(name, 0.0):.2f}s, pause {self.args.pause_s:.2f}s")

    def run(self) -> None:
        if self.control_hz <= 0.0:
            raise ValueError(f"control_hz must be positive, got {self.control_hz}")
        if self.args.cartesian_speed <= 0.0:
            raise ValueError(f"cartesian_speed must be positive, got {self.args.cartesian_speed}")

        planned = plan_cartesian_trajectory(
            ik=self.ik,
            control_hz=self.control_hz,
            cartesian_speed=float(self.args.cartesian_speed),
            min_segment_duration_s=float(self.args.min_segment_duration_s),
            max_position_error=float(self.args.max_ik_position_error),
            max_rotation_error=float(self.args.max_ik_rotation_error),
        )
        self._print_plan_summary(planned)

        if self.args.dry_run:
            print("[trajectory] Dry run complete; no robot commands sent.")
            return

        self.publisher = FrankaCommandPublisher(
            bind_ip=str(self.real_cfg.get("factr_ip", "*")),
            port=int(self.real_cfg.get("inference_sub_port", 5561)),
        )
        self.subscriber = FrankaStateSubscriber(
            franka_ip=str(self.real_cfg.get("franka_ip", "127.0.0.1")),
            state_port=int(self.real_cfg.get("state_port", 5556)),
        )
        print(f"[zmq] PUB bound {self.publisher.address}")
        print(f"[zmq] SUB connected {self.subscriber.address}")

        try:
            state = self.subscriber.wait_for_state(timeout_s=self.state_timeout_s)
            print(f"[robot] Current q: {np.array2string(state.q, precision=4, suppress_small=True)}")
            print("[robot] Warming up current-position command...")
            send_for_duration(
                self.publisher,
                state.q,
                float(self.args.warmup_s),
                self.control_hz,
                self._stop_requested,
            )

            print("[robot] Moving to reset joint origin...")
            q_reset_path = self._build_reset_path(state.q)
            last_q = execute_joint_path(self.publisher, q_reset_path, self.control_hz, self._stop_requested)
            send_for_duration(self.publisher, last_q, self.args.pause_s, self.control_hz, self._stop_requested)

            previous_segment = None
            for segment_name, q_cmd, _duration_s in planned:
                if self.stop_requested:
                    break
                if not self.subscriber.is_connected(timeout_s=self.disconnect_timeout_s):
                    raise RuntimeError("Lost FollowerState connection from franka_server")
                if previous_segment is not None and segment_name != previous_segment:
                    print(f"[robot] Segment done: {previous_segment}; pausing {self.args.pause_s:.1f}s")
                    send_for_duration(self.publisher, last_q, self.args.pause_s, self.control_hz, self._stop_requested)
                if segment_name != previous_segment:
                    print(f"[robot] Executing segment: {segment_name}")
                last_q = execute_joint_path(
                    self.publisher,
                    np.asarray([q_cmd], dtype=np.float64),
                    self.control_hz,
                    self._stop_requested,
                )
                previous_segment = segment_name

            if previous_segment is not None and not self.stop_requested:
                print(f"[robot] Segment done: {previous_segment}; pausing {self.args.pause_s:.1f}s")
                send_for_duration(self.publisher, last_q, self.args.pause_s, self.control_hz, self._stop_requested)

            final_error = float(np.linalg.norm(last_q - RESET_Q))
            if final_error > 0.01 and not self.stop_requested:
                print(f"[robot] Returning exactly to RESET_Q; joint error={final_error:.4f} rad")
                final_path = self._build_joint_path(
                    last_q,
                    RESET_Q,
                    min(self.reset_duration_s, 2.0),
                )
                last_q = execute_joint_path(self.publisher, final_path, self.control_hz, self._stop_requested)

            print("[robot] Holding reset origin before exit...")
            send_for_duration(
                self.publisher,
                last_q,
                float(self.args.final_hold_s),
                self.control_hz,
                self._stop_requested,
            )
            print("[robot] Done.")
        finally:
            if self.publisher is not None:
                self.publisher.close()
            if self.subscriber is not None:
                self.subscriber.close()


def main() -> int:
    args = parse_args()
    runner = FixedBaseTrajectoryRunner(args)
    signal.signal(signal.SIGINT, runner.request_stop)
    signal.signal(signal.SIGTERM, runner.request_stop)
    runner.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
