#!/usr/bin/env python3
"""Record synchronized ATI force and Franka joint signals to HDF5."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import select
import sys
import termios
import threading
import time
import tty
from typing import Any

import h5py
import numpy as np
from scipy import signal
import zmq


ROOT = Path(__file__).resolve().parents[2]
for path in [
    ROOT,
    ROOT / "data_collection_final" / "src",
    ROOT / "factr_teleoperator" / "src",
]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from data_collection_final.config import load_config  # noqa: E402
from factr_teleop.proto import teleop_pb2  # noqa: E402


DEFAULT_FORCE_CONFIG = ROOT / "data_collection_final" / "configs" / "example2.yaml"
DEFAULT_OUTPUT_DIR = ROOT / "data_collection_final" / "runs" / "force_joint"
HOME_Q = np.asarray(
    [0.0, -np.pi / 4.0, 0.0, -3.0 * np.pi / 4.0, 0.0, np.pi / 2.0, np.pi / 4.0],
    dtype=np.float64,
)


@dataclass
class TeleopSnapshot:
    q_cmd: np.ndarray
    q_follower: np.ndarray
    dq_follower: np.ndarray
    timestamp_us: int
    active_mode: int
    gripper_action: int
    recv_monotonic_s: float


@dataclass
class FrankaSnapshot:
    q_follower: np.ndarray
    dq_follower: np.ndarray
    timestamp_us: int
    recv_monotonic_s: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record filtered ATI wrench, follower q/dq, and q_cmd-q_follower error "
            "into one HDF5 file."
        )
    )
    parser.add_argument(
        "--force-config",
        default=str(DEFAULT_FORCE_CONFIG),
        help="YAML containing force_sensor settings.",
    )
    parser.add_argument("--force-ip", help="Override force_sensor.ip.")
    parser.add_argument("--force-hz", type=float, help="Override force_sensor.fps.")
    parser.add_argument("--test-times", type=int, help="Override force_sensor.test_times.")
    parser.add_argument("--lowpass-cutoff-hz", type=float, help="Override low-pass cutoff.")
    parser.add_argument("--lowpass-order", type=int, help="Override low-pass order.")
    parser.add_argument("--franka-ip", default="127.0.0.1")
    parser.add_argument("--state-port", type=int, default=5556)
    parser.add_argument("--relay-ip", default="127.0.0.1")
    parser.add_argument("--relay-port", type=int, default=5560)
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help="Optional recording time limit in seconds. 0 means record until Space.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--prefix", default="force_joint")
    parser.add_argument("--connect-timeout-s", type=float, default=5.0)
    parser.add_argument(
        "--wait-home-before-ati",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Wait until follower q is stable at home before ATI zero/bias.",
    )
    parser.add_argument(
        "--home-position-threshold-rad",
        type=float,
        default=0.02,
        help="Max per-joint absolute home error required before ATI init.",
    )
    parser.add_argument(
        "--home-velocity-threshold-rad-s",
        type=float,
        default=0.02,
        help="Max per-joint follower velocity required before ATI init.",
    )
    parser.add_argument(
        "--home-stable-s",
        type=float,
        default=2.0,
        help="How long home position and velocity must remain stable before ATI init.",
    )
    parser.add_argument(
        "--home-print-interval-s",
        type=float,
        default=1.0,
        help="How often to print per-joint home errors before ATI init.",
    )
    parser.add_argument(
        "--max-teleop-age-s",
        type=float,
        default=0.05,
        help="Warn when paired TeleopFrame is older than this.",
    )
    return parser.parse_args()


def _load_force_settings(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.force_config).force_sensor
    settings = {
        "ip": args.force_ip or cfg.ip,
        "fps": float(args.force_hz if args.force_hz is not None else cfg.fps),
        "test_times": int(args.test_times if args.test_times is not None else cfg.test_times),
        "lowpass_cutoff_hz": float(
            args.lowpass_cutoff_hz
            if args.lowpass_cutoff_hz is not None
            else cfg.lowpass_cutoff_hz
        ),
        "lowpass_order": int(
            args.lowpass_order if args.lowpass_order is not None else cfg.lowpass_order
        ),
    }
    if settings["fps"] <= 0.0:
        raise ValueError(f"force fps must be positive, got {settings['fps']}")
    if settings["test_times"] <= 0:
        raise ValueError(f"test_times must be positive, got {settings['test_times']}")
    if settings["lowpass_cutoff_hz"] <= 0.0:
        raise ValueError(
            f"lowpass_cutoff_hz must be positive, got {settings['lowpass_cutoff_hz']}"
        )
    return settings


def _array_or_nan(values: Any, size: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size != size:
        return np.full(size, np.nan, dtype=np.float64)
    return arr.reshape(size)


def _home_error_deg(q_follower: np.ndarray) -> np.ndarray:
    return np.degrees(np.asarray(q_follower, dtype=np.float64).reshape(7) - HOME_Q)


def _format_joint_values(values: np.ndarray) -> str:
    return "[" + ", ".join(f"{value:+.1f}" for value in values) + "]"


class TeleopFrameSubscriber:
    def __init__(self, relay_ip: str, relay_port: int):
        self._relay_ip = relay_ip
        self._relay_port = int(relay_port)
        self._ctx = zmq.Context()
        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.CONFLATE, 1)
        self._sub.setsockopt(zmq.RCVTIMEO, 100)
        self._addr = f"tcp://{relay_ip}:{int(relay_port)}"
        self._sub.connect(self._addr)
        self._sub.setsockopt(zmq.SUBSCRIBE, b"")
        self._lock = threading.Lock()
        self._latest: TeleopSnapshot | None = None
        self._running = True
        self._thread = threading.Thread(
            target=self._receive_loop,
            daemon=True,
            name="teleop-frame-subscriber",
        )
        self._thread.start()

    @property
    def address(self) -> str:
        return self._addr

    def _receive_loop(self) -> None:
        while self._running:
            try:
                raw = self._sub.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break

            frame = teleop_pb2.TeleopFrame()
            if not frame.ParseFromString(raw):
                continue
            snapshot = TeleopSnapshot(
                q_cmd=_array_or_nan(frame.cmd_joint_positions, 7),
                q_follower=_array_or_nan(frame.follower_joint_positions, 7),
                dq_follower=_array_or_nan(frame.follower_joint_velocities, 7),
                timestamp_us=int(frame.timestamp_us),
                active_mode=int(frame.active_mode),
                gripper_action=int(frame.gripper_action),
                recv_monotonic_s=time.monotonic(),
            )
            with self._lock:
                self._latest = snapshot

    def get_latest(self) -> TeleopSnapshot | None:
        with self._lock:
            return self._latest

    def wait_for_frame(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.get_latest() is not None:
                return True
            time.sleep(0.02)
        return False

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._sub.close(0)
        self._ctx.term()


class FollowerStateSubscriber:
    def __init__(self, franka_ip: str, state_port: int):
        self._ctx = zmq.Context()
        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.CONFLATE, 1)
        self._sub.setsockopt(zmq.RCVTIMEO, 100)
        self._addr = f"tcp://{franka_ip}:{int(state_port)}"
        self._sub.connect(self._addr)
        self._sub.setsockopt(zmq.SUBSCRIBE, b"")
        self._lock = threading.Lock()
        self._latest: FrankaSnapshot | None = None
        self._running = True
        self._thread = threading.Thread(
            target=self._receive_loop,
            daemon=True,
            name="follower-state-subscriber",
        )
        self._thread.start()

    @property
    def address(self) -> str:
        return self._addr

    def _receive_loop(self) -> None:
        while self._running:
            try:
                raw = self._sub.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break

            state = teleop_pb2.FollowerState()
            if not state.ParseFromString(raw):
                continue
            q = _array_or_nan(state.joint_positions, 7)
            dq = _array_or_nan(state.joint_velocities, 7)
            snapshot = FrankaSnapshot(
                q_follower=q,
                dq_follower=dq,
                timestamp_us=int(state.timestamp_us),
                recv_monotonic_s=time.monotonic(),
            )
            with self._lock:
                self._latest = snapshot

    def get_latest(self) -> FrankaSnapshot | None:
        with self._lock:
            return self._latest

    def wait_for_state(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.get_latest() is not None:
                return True
            time.sleep(0.02)
        return False

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._sub.close(0)
        self._ctx.term()


def _filter_wrench_like_data_collection_final(
    raw: np.ndarray,
    fps: float,
    cutoff_hz: float,
    order: int,
) -> np.ndarray:
    """Match MultiModalDataCollector._filter_force_data exactly."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.size == 0:
        return np.zeros((0, 6), dtype=np.float64)

    fs = max(float(fps), 1e-6)
    nyquist = fs / 2.0
    normalized_cutoff = min(max(float(cutoff_hz) / nyquist, 1e-6), 0.999)
    b, a = signal.butter(
        int(order),
        normalized_cutoff,
        btype="low",
        analog=False,
    )

    filtered = np.zeros_like(raw)
    for axis in range(raw.shape[1]):
        filtered[:, axis] = signal.lfilter(b, a, raw[:, axis])
    return filtered


def _create_ati_sensor(ip: str, test_times: int):
    from data_collection_final.FT_base.FT_collection import AtiFt

    return AtiFt({"ip": ip, "test_times": test_times})


class KeyReader:
    def __enter__(self):
        if not sys.stdin.isatty():
            raise RuntimeError("Interactive recording requires a TTY for r/Space controls.")
        self._fd = sys.stdin.fileno()
        self._old_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, exc_type, exc, tb):
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)

    def read_key(self, timeout_s: float = 0.0) -> str | None:
        ready, _, _ = select.select([sys.stdin], [], [], timeout_s)
        if not ready:
            return None
        return sys.stdin.read(1)


def _wait_for_home_before_ati(
    subscriber: FollowerStateSubscriber,
    *,
    position_threshold_rad: float,
    velocity_threshold_rad_s: float,
    stable_s: float,
    print_interval_s: float,
) -> None:
    print(
        "[collector] Waiting for follower to be stable at home before ATI init "
        f"(pos <= {position_threshold_rad:.3f} rad, "
        f"|dq| <= {velocity_threshold_rad_s:.3f} rad/s, "
        f"stable {stable_s:.1f}s)."
    )

    stable_since: float | None = None
    last_print = 0.0
    while True:
        snapshot = subscriber.get_latest()
        now = time.monotonic()
        if snapshot is None:
            time.sleep(0.02)
            continue

        q_error = snapshot.q_follower - HOME_Q
        q_error_deg = _home_error_deg(snapshot.q_follower)
        valid = bool(np.all(np.isfinite(q_error)) and np.all(np.isfinite(snapshot.dq_follower)))
        max_position_error = float(np.max(np.abs(q_error))) if valid else float("inf")
        max_velocity = float(np.max(np.abs(snapshot.dq_follower))) if valid else float("inf")
        at_home = (
            valid
            and max_position_error <= float(position_threshold_rad)
            and max_velocity <= float(velocity_threshold_rad_s)
        )

        if at_home:
            if stable_since is None:
                stable_since = now
            stable_elapsed = now - stable_since
        else:
            stable_since = None
            stable_elapsed = 0.0

        if now - last_print >= max(0.1, float(print_interval_s)):
            print(
                "[collector] home_error_deg="
                f"{_format_joint_values(q_error_deg)} | "
                f"max={np.degrees(max_position_error):.1f} deg | "
                f"max|dq|={max_velocity:.3f} rad/s | "
                f"stable={stable_elapsed:.1f}/{stable_s:.1f}s"
            )
            last_print = now

        if at_home and stable_elapsed >= float(stable_s):
            print("[collector] Home is stable. Initializing ATI now.")
            return

        time.sleep(0.02)


def _next_output_path(output_dir: Path, prefix: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base = output_dir / f"{prefix}_{timestamp}.h5"
    if not base.exists():
        return base
    suffix = 1
    while True:
        candidate = output_dir / f"{prefix}_{timestamp}_{suffix:02d}.h5"
        if not candidate.exists():
            return candidate
        suffix += 1


def _write_hdf5(path: Path, arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> None:
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "force_joint_hdf5_v1"
        for key, value in metadata.items():
            if value is None:
                continue
            h5.attrs[key] = value

        time_group = h5.create_group("time")
        time_group.create_dataset("timestamp_us", data=arrays["timestamp_us"])
        time_group.create_dataset("force_timestamp_us", data=arrays["force_timestamp_us"])
        time_group.create_dataset("teleop_timestamp_us", data=arrays["teleop_timestamp_us"])
        time_group.create_dataset("teleop_age_s", data=arrays["teleop_age_s"])

        force_group = h5.create_group("force_sensor")
        force_group.attrs["units"] = "force: N, torque: Nm"
        force_group.create_dataset("wrench_raw", data=arrays["wrench_raw"])
        force_group.create_dataset("wrench_filtered", data=arrays["wrench_filtered"])

        follower_group = h5.create_group("follower")
        follower_group.attrs["units"] = "rad, rad/s"
        follower_group.create_dataset("q", data=arrays["q_follower"])
        follower_group.create_dataset("dq", data=arrays["dq_follower"])

        command_group = h5.create_group("command")
        command_group.attrs["units"] = "rad"
        command_group.create_dataset("q_cmd", data=arrays["q_cmd"])
        command_group.create_dataset("q_error", data=arrays["q_error"])
        command_group.create_dataset("active_mode", data=arrays["active_mode"])
        command_group.create_dataset("gripper_action", data=arrays["gripper_action"])


def _record(args: argparse.Namespace) -> Path | None:
    force_settings = _load_force_settings(args)
    force_hz = float(force_settings["fps"])
    period_s = 1.0 / force_hz
    max_duration_s = float(args.duration_s)
    max_duration_s = None if max_duration_s <= 0.0 else max_duration_s

    follower_sub = FollowerStateSubscriber(args.franka_ip, args.state_port)
    teleop_sub: TeleopFrameSubscriber | None = None
    sensor = None
    print(f"[collector] FollowerState SUB connected to {follower_sub.address}")

    try:
        if not follower_sub.wait_for_state(args.connect_timeout_s):
            raise TimeoutError(
                f"No FollowerState received within {args.connect_timeout_s:.1f}s. "
                "Is `pixi run run-franka-server` running?"
            )

        if args.wait_home_before_ati:
            _wait_for_home_before_ati(
                follower_sub,
                position_threshold_rad=float(args.home_position_threshold_rad),
                velocity_threshold_rad_s=float(args.home_velocity_threshold_rad_s),
                stable_s=float(args.home_stable_s),
                print_interval_s=float(args.home_print_interval_s),
            )

        print(
            f"[collector] Initializing ATI at {force_settings['ip']} "
            f"({force_hz:.1f} Hz, bias samples={force_settings['test_times']}). "
            "Keep sensor unloaded."
        )
        sensor = _create_ati_sensor(
            ip=force_settings["ip"],
            test_times=force_settings["test_times"],
        )
        print("[collector] ATI initialized. Start `pixi run real` now if it is not running.")

        teleop_sub = TeleopFrameSubscriber(args.relay_ip, args.relay_port)
        print(f"[collector] TeleopFrame SUB connected to {teleop_sub.address}")

        with KeyReader() as key_reader:
            print("[collector] Armed. Press 'r' to start recording, 'q' to abort.")
            last_status = 0.0
            while True:
                key = key_reader.read_key(timeout_s=0.05)
                snapshot = teleop_sub.get_latest()
                if key is not None and key.lower() == "q":
                    print("[collector] Aborted before recording.")
                    return None
                if key is not None and key.lower() == "r":
                    if snapshot is None:
                        print("[collector] Cannot start yet: waiting for TeleopFrame from `pixi run real`.")
                    else:
                        break

                now = time.monotonic()
                if now - last_status >= 1.0:
                    state = "ready" if snapshot is not None else "waiting for TeleopFrame"
                    print(f"[collector] Armed: {state}. Press 'r' to record.")
                    last_status = now

            print("[collector] Recording. Press Space to stop and save.")
            timestamp_us_list: list[int] = []
            force_timestamp_us_list: list[int] = []
            teleop_timestamp_us_list: list[int] = []
            teleop_age_s_list: list[float] = []
            wrench_raw_list: list[np.ndarray] = []
            q_cmd_list: list[np.ndarray] = []
            q_follower_list: list[np.ndarray] = []
            dq_follower_list: list[np.ndarray] = []
            q_error_list: list[np.ndarray] = []
            active_mode_list: list[int] = []
            gripper_action_list: list[int] = []

            perf_to_wall_us = time.time() * 1e6 - time.perf_counter() * 1e6
            start_monotonic = time.monotonic()
            next_sample_time = start_monotonic
            stale_count = 0
            stop_requested = False
            last_progress_count = 0

            while not stop_requested:
                while True:
                    now = time.monotonic()
                    if max_duration_s is not None and now - start_monotonic >= max_duration_s:
                        print("[collector] Reached duration limit; stopping.")
                        stop_requested = True
                        break
                    if now >= next_sample_time:
                        break
                    key = key_reader.read_key(timeout_s=min(0.02, next_sample_time - now))
                    if key == " ":
                        stop_requested = True
                        break
                if stop_requested:
                    break

                sample_wall_us = int(time.time() * 1e6)
                measurement = sensor.get_ft_data()
                if measurement is None:
                    raise RuntimeError("ATI returned no measurement")
                wrench, force_perf_s = measurement
                force_wall_us = int(perf_to_wall_us + force_perf_s * 1e6)

                snapshot = teleop_sub.get_latest()
                if snapshot is None:
                    raise RuntimeError("TeleopFrame unavailable during recording")

                age_s = time.monotonic() - snapshot.recv_monotonic_s
                if age_s > float(args.max_teleop_age_s):
                    stale_count += 1

                q_cmd = snapshot.q_cmd
                q_follower = snapshot.q_follower
                timestamp_us_list.append(sample_wall_us)
                force_timestamp_us_list.append(force_wall_us)
                teleop_timestamp_us_list.append(snapshot.timestamp_us)
                teleop_age_s_list.append(age_s)
                wrench_raw_list.append(np.asarray(wrench, dtype=np.float64).reshape(6))
                q_cmd_list.append(q_cmd.copy())
                q_follower_list.append(q_follower.copy())
                dq_follower_list.append(snapshot.dq_follower.copy())
                q_error_list.append(q_cmd - q_follower)
                active_mode_list.append(snapshot.active_mode)
                gripper_action_list.append(snapshot.gripper_action)

                next_sample_time += period_s
                if next_sample_time < time.monotonic() - period_s:
                    next_sample_time = time.monotonic() + period_s

                count = len(timestamp_us_list)
                if count - last_progress_count >= max(1, int(force_hz)):
                    elapsed_s = time.monotonic() - start_monotonic
                    print(f"[collector] {count} samples ({count / max(elapsed_s, 1e-6):.1f} Hz)")
                    last_progress_count = count

        n_samples = len(timestamp_us_list)
        if n_samples == 0:
            print("[collector] No samples recorded; nothing saved.")
            return None

        timestamp_us = np.asarray(timestamp_us_list, dtype=np.int64)
        force_timestamp_us = np.asarray(force_timestamp_us_list, dtype=np.int64)
        teleop_timestamp_us = np.asarray(teleop_timestamp_us_list, dtype=np.int64)
        teleop_age_s = np.asarray(teleop_age_s_list, dtype=np.float64)
        wrench_raw = np.asarray(wrench_raw_list, dtype=np.float64)

        arrays = {
            "timestamp_us": timestamp_us,
            "force_timestamp_us": force_timestamp_us,
            "teleop_timestamp_us": teleop_timestamp_us,
            "teleop_age_s": teleop_age_s,
            "wrench_raw": wrench_raw,
            "wrench_filtered": _filter_wrench_like_data_collection_final(
                wrench_raw,
                fps=force_hz,
                cutoff_hz=force_settings["lowpass_cutoff_hz"],
                order=force_settings["lowpass_order"],
            ),
            "q_cmd": np.asarray(q_cmd_list, dtype=np.float64),
            "q_follower": np.asarray(q_follower_list, dtype=np.float64),
            "dq_follower": np.asarray(dq_follower_list, dtype=np.float64),
            "q_error": np.asarray(q_error_list, dtype=np.float64),
            "active_mode": np.asarray(active_mode_list, dtype=np.int16),
            "gripper_action": np.asarray(gripper_action_list, dtype=np.int8),
        }
        recorded_duration_s = (
            float((timestamp_us[-1] - timestamp_us[0]) * 1e-6)
            if n_samples >= 2
            else 0.0
        )
        metadata = {
            "force_config": str(Path(args.force_config).expanduser().resolve()),
            "force_ip": force_settings["ip"],
            "force_hz": force_hz,
            "force_test_times": force_settings["test_times"],
            "lowpass_cutoff_hz": force_settings["lowpass_cutoff_hz"],
            "lowpass_order": force_settings["lowpass_order"],
            "filter_method": (
                "scipy.signal.butter + scipy.signal.lfilter, matching "
                "data_collection_final.collector._filter_force_data"
            ),
            "franka_ip": args.franka_ip,
            "state_port": int(args.state_port),
            "relay_ip": args.relay_ip,
            "relay_port": int(args.relay_port),
            "duration_s": recorded_duration_s,
            "duration_limit_s": 0.0 if max_duration_s is None else max_duration_s,
            "wait_home_before_ati": bool(args.wait_home_before_ati),
            "home_position_threshold_rad": float(args.home_position_threshold_rad),
            "home_velocity_threshold_rad_s": float(args.home_velocity_threshold_rad_s),
            "home_stable_s": float(args.home_stable_s),
            "stale_teleop_samples": int(stale_count),
            "max_teleop_age_s": float(np.nanmax(teleop_age_s)),
            "mean_teleop_age_s": float(np.nanmean(teleop_age_s)),
        }

        output_path = _next_output_path(Path(args.output_dir).expanduser(), args.prefix)
        _write_hdf5(output_path, arrays, metadata)
        print(f"[collector] Saved {n_samples} samples ({recorded_duration_s:.2f}s) -> {output_path}")
        if stale_count:
            print(
                f"[collector] Warning: {stale_count} samples had TeleopFrame age > "
                f"{args.max_teleop_age_s:.3f}s"
            )
        return output_path
    finally:
        if sensor is not None:
            sensor.close()
        if teleop_sub is not None:
            teleop_sub.close()
        follower_sub.close()


def main() -> int:
    args = _parse_args()
    _record(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
