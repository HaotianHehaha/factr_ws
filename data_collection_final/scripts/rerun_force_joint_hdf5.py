#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_H5_PATH = Path(
    "/home/hanyu/Code/factr_ws/data_collection_final/runs/force_joint/"
    "force_joint_20260618_170114.h5"
)
FORCE_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
JOINT_LABELS = ("j1", "j2", "j3", "j4", "j5", "j6", "j7")


def _import_h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: h5py. Run with factr_ws/.venv/bin/python or install h5py."
        ) from exc
    return h5py


def _import_rerun() -> tuple[Any, Any]:
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: rerun. Run with factr_ws/.venv/bin/python or install rerun."
        ) from exc
    return rr, rrb


def _read_dataset(h5: Any, path: str, *, ndim: int | None = None, width: int | None = None) -> np.ndarray:
    if path not in h5:
        raise KeyError(f"HDF5 file is missing /{path}")
    data = np.asarray(h5[path])
    if ndim is not None and data.ndim != ndim:
        raise ValueError(f"Expected /{path} ndim={ndim}, got shape {data.shape}")
    if width is not None and (data.ndim < 2 or data.shape[1] != width):
        raise ValueError(f"Expected /{path} width={width}, got shape {data.shape}")
    return data


def load_force_joint_h5(h5_path: Path) -> dict[str, Any]:
    h5py = _import_h5py()
    with h5py.File(h5_path, "r") as h5:
        data = {
            "timestamp_us": _read_dataset(h5, "time/timestamp_us", ndim=1).astype(np.int64),
            "force_timestamp_us": _read_dataset(h5, "time/force_timestamp_us", ndim=1).astype(np.int64),
            "teleop_timestamp_us": _read_dataset(h5, "time/teleop_timestamp_us", ndim=1).astype(np.int64),
            "teleop_age_s": _read_dataset(h5, "time/teleop_age_s", ndim=1).astype(np.float64),
            "wrench_raw": _read_dataset(h5, "force_sensor/wrench_raw", ndim=2, width=6).astype(np.float64),
            "wrench_filtered": _read_dataset(h5, "force_sensor/wrench_filtered", ndim=2, width=6).astype(np.float64),
            "q": _read_dataset(h5, "follower/q", ndim=2, width=7).astype(np.float64),
            "dq": _read_dataset(h5, "follower/dq", ndim=2, width=7).astype(np.float64),
            "q_cmd": _read_dataset(h5, "command/q_cmd", ndim=2, width=7).astype(np.float64),
            "q_error": _read_dataset(h5, "command/q_error", ndim=2, width=7).astype(np.float64),
            "active_mode": _read_dataset(h5, "command/active_mode", ndim=1).astype(np.int16),
            "gripper_action": _read_dataset(h5, "command/gripper_action", ndim=1).astype(np.int8),
            "attrs": dict(h5.attrs.items()),
        }

    n = data["timestamp_us"].shape[0]
    for key, value in data.items():
        if key == "attrs":
            continue
        if value.shape[0] != n:
            raise ValueError(f"/{key} length {value.shape[0]} does not match timestamp length {n}")

    if n:
        data["time_s"] = (data["timestamp_us"].astype(np.float64) - float(data["timestamp_us"][0])) * 1e-6
    else:
        data["time_s"] = np.zeros(0, dtype=np.float64)
    return data


def _make_time_view(rrb: Any, origin: str, visible_window_s: float | None):
    if visible_window_s and visible_window_s > 0:
        return rrb.TimeSeriesView(
            origin=origin,
            time_ranges=[
                rrb.VisibleTimeRange(
                    "time",
                    start=rrb.TimeRangeBoundary.cursor_relative(seconds=-float(visible_window_s)),
                    end=rrb.TimeRangeBoundary.cursor_relative(),
                )
            ],
            plot_legend=rrb.PlotLegend(visible=True),
        )
    return rrb.TimeSeriesView(origin=origin, plot_legend=rrb.PlotLegend(visible=True))


def send_blueprint(rr: Any, rrb: Any, visible_window_s: float | None) -> None:
    rr.send_blueprint(
        rrb.Vertical(
            contents=[
                rrb.Horizontal(
                    contents=[
                        rrb.Vertical(
                            contents=[
                                _make_time_view(rrb, "force_sensor/wrench_filtered/force", visible_window_s),
                                _make_time_view(rrb, "force_sensor/wrench_filtered/torque", visible_window_s),
                                _make_time_view(rrb, "force_sensor/wrench_raw/force", visible_window_s),
                                _make_time_view(rrb, "force_sensor/wrench_raw/torque", visible_window_s),
                            ]
                        ),
                        rrb.Vertical(
                            contents=[
                                _make_time_view(rrb, "joints/q", visible_window_s),
                                _make_time_view(rrb, "joints/q_cmd", visible_window_s),
                                _make_time_view(rrb, "joints/q_error", visible_window_s),
                                _make_time_view(rrb, "joints/dq", visible_window_s),
                            ]
                        ),
                        rrb.Vertical(
                            contents=[
                                _make_time_view(rrb, "sync/teleop_age_s", visible_window_s),
                                _make_time_view(rrb, "control/active_mode", visible_window_s),
                                _make_time_view(rrb, "control/gripper_action", visible_window_s),
                            ]
                        ),
                    ]
                ),
                rr.blueprint.SelectionPanel(state=rrb.PanelState.Collapsed),
                rr.blueprint.TimePanel(state=rrb.PanelState.Collapsed),
            ]
        )
    )


def _log_vector(rr: Any, prefix: str, values: np.ndarray, labels: tuple[str, ...]) -> None:
    values = np.asarray(values).reshape(-1)
    for idx, label in enumerate(labels[: values.shape[0]]):
        rr.log(f"{prefix}/{label}", rr.Scalars(float(values[idx])))


def log_to_rerun(
    data: dict[str, Any],
    h5_path: Path,
    *,
    stride: int,
    save_rrd: Path | None,
    memory_limit: str | None,
    no_spawn: bool,
    visible_window_s: float | None,
) -> None:
    rr, rrb = _import_rerun()
    rr.init(f"ForceJoint_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    if save_rrd is not None:
        save_rrd.parent.mkdir(parents=True, exist_ok=True)
        rr.save(save_rrd)
    if not no_spawn:
        if memory_limit:
            rr.spawn(memory_limit=memory_limit, hide_welcome_screen=True)
        else:
            rr.spawn(hide_welcome_screen=True)

    send_blueprint(rr, rrb, visible_window_s)
    rr.log("file/path", rr.TextDocument(str(h5_path)))
    attrs_text = "\n".join(f"{key}: {value}" for key, value in sorted(data["attrs"].items()))
    rr.log("file/attrs", rr.TextDocument(attrs_text))

    stride = max(1, int(stride))
    indices = range(0, data["timestamp_us"].shape[0], stride)
    for sample_idx in indices:
        rr.set_time("sample", sequence=int(sample_idx))
        rr.set_time("time", duration=float(data["time_s"][sample_idx]))

        _log_vector(rr, "force_sensor/wrench_filtered/force", data["wrench_filtered"][sample_idx, :3], FORCE_LABELS[:3])
        _log_vector(rr, "force_sensor/wrench_filtered/torque", data["wrench_filtered"][sample_idx, 3:], FORCE_LABELS[3:])
        _log_vector(rr, "force_sensor/wrench_raw/force", data["wrench_raw"][sample_idx, :3], FORCE_LABELS[:3])
        _log_vector(rr, "force_sensor/wrench_raw/torque", data["wrench_raw"][sample_idx, 3:], FORCE_LABELS[3:])

        _log_vector(rr, "joints/q", data["q"][sample_idx], JOINT_LABELS)
        _log_vector(rr, "joints/q_cmd", data["q_cmd"][sample_idx], JOINT_LABELS)
        _log_vector(rr, "joints/q_error", data["q_error"][sample_idx], JOINT_LABELS)
        _log_vector(rr, "joints/dq", data["dq"][sample_idx], JOINT_LABELS)

        rr.log("sync/teleop_age_s/value", rr.Scalars(float(data["teleop_age_s"][sample_idx])))
        rr.log("control/active_mode/value", rr.Scalars(float(data["active_mode"][sample_idx])))
        rr.log("control/gripper_action/value", rr.Scalars(float(data["gripper_action"][sample_idx])))

    if save_rrd is not None:
        print(f"Saved Rerun recording: {save_rrd}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize force/joint HDF5 recordings with Rerun.")
    parser.add_argument("h5_path", nargs="?", type=Path, default=DEFAULT_H5_PATH)
    parser.add_argument("--stride", type=int, default=1, help="Log every Nth sample to Rerun.")
    parser.add_argument("--visible-window-s", type=float, default=30.0, help="Visible trailing window for plots. 0 shows all.")
    parser.add_argument("--save-rrd", type=Path, default=None, help="Also save a .rrd recording to this path.")
    parser.add_argument("--no-spawn", action="store_true", help="Do not open the Rerun viewer.")
    parser.add_argument("--memory-limit", type=str, default=None, help="Optional Rerun viewer memory limit, e.g. 2GB.")
    args = parser.parse_args()

    h5_path = args.h5_path.expanduser().resolve()
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)

    data = load_force_joint_h5(h5_path)
    n = int(data["timestamp_us"].shape[0])
    duration_s = float(data["time_s"][-1]) if n else 0.0
    print(f"Loaded {n} samples from {h5_path}")
    print(f"Duration: {duration_s:.3f}s, stride={max(1, args.stride)}")
    print(f"Mean teleop age: {float(np.nanmean(data['teleop_age_s'])):.4f}s")
    print("Filtered wrench mean:", dict(zip(FORCE_LABELS, np.nanmean(data["wrench_filtered"], axis=0).round(4))))
    log_to_rerun(
        data,
        h5_path,
        stride=args.stride,
        save_rrd=args.save_rrd,
        memory_limit=args.memory_limit,
        no_spawn=args.no_spawn,
        visible_window_s=None if args.visible_window_s <= 0 else args.visible_window_s,
    )


if __name__ == "__main__":
    main()
