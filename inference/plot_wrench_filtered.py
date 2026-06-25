#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_H5_PATH = Path(
    "/home/hanyu/Code/factr_ws/inference/recordings/peel_cucumber/"
    "intervention_0007_20260427_201704.h5"
)

WRENCH_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")


def _import_h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: h5py. Install it in the Python environment used to run this script."
        ) from exc
    return h5py


def _load_wrench(h5_path: Path) -> tuple[np.ndarray, np.ndarray]:
    h5py = _import_h5py()

    with h5py.File(h5_path, "r") as h5:
        wrench_path = "force_sensor/wrench_filtered"
        if wrench_path not in h5:
            raise KeyError(f"{h5_path} is missing /{wrench_path}")

        wrench = np.asarray(h5[wrench_path], dtype=np.float64)
        if wrench.ndim != 2 or wrench.shape[1] != 6:
            raise ValueError(f"Expected /{wrench_path} shape [N, 6], got {wrench.shape}")

        if "force_sensor/relative_time_s" in h5:
            time_s = np.asarray(h5["force_sensor/relative_time_s"], dtype=np.float64)
        elif "force_sensor/timestamp_us" in h5:
            timestamp_us = np.asarray(h5["force_sensor/timestamp_us"], dtype=np.float64)
            time_s = (timestamp_us - timestamp_us[0]) * 1e-6 if timestamp_us.size else timestamp_us
        else:
            time_s = np.arange(wrench.shape[0], dtype=np.float64)

    if time_s.shape[0] != wrench.shape[0]:
        raise ValueError(f"Time length {time_s.shape[0]} does not match wrench length {wrench.shape[0]}")
    if time_s.size:
        time_s = time_s - time_s[0]
    return time_s, wrench


def _import_rerun() -> tuple[Any, Any]:
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: rerun. Run this script with factr_ws/.venv/bin/python or install rerun."
        ) from exc
    return rr, rrb


def _send_blueprint(rr: Any, rrb: Any) -> None:
    force_view = rrb.TimeSeriesView(
        origin="force_sensor/wrench_filtered/force",
        plot_legend=rrb.PlotLegend(visible=True),
    )
    torque_view = rrb.TimeSeriesView(
        origin="force_sensor/wrench_filtered/torque",
        plot_legend=rrb.PlotLegend(visible=True),
    )
    rr.send_blueprint(
        rrb.Vertical(
            contents=[
                force_view,
                torque_view,
                rr.blueprint.TimePanel(state=rrb.PanelState.Collapsed),
            ]
        )
    )


def _log_wrench_to_rerun(
    time_s: np.ndarray,
    wrench: np.ndarray,
    h5_path: Path,
    *,
    save_rrd: Path | None,
    memory_limit: str | None,
    no_spawn: bool,
) -> None:
    rr, rrb = _import_rerun()
    recording_name = f"WrenchFiltered_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    rr.init(recording_name)

    if save_rrd is not None:
        save_rrd.parent.mkdir(parents=True, exist_ok=True)
        rr.save(save_rrd)
    if not no_spawn:
        if memory_limit:
            rr.spawn(memory_limit=memory_limit, hide_welcome_screen=True)
        else:
            rr.spawn(hide_welcome_screen=True)

    _send_blueprint(rr, rrb)
    rr.log("file", rr.TextDocument(str(h5_path)))

    for sample_idx, (t_s, sample) in enumerate(zip(time_s, wrench, strict=True)):
        rr.set_time("sample", sequence=int(sample_idx))
        rr.set_time("time", duration=float(t_s))
        for axis_idx, label in enumerate(WRENCH_LABELS[:3]):
            rr.log(f"force_sensor/wrench_filtered/force/{label}", rr.Scalars(float(sample[axis_idx])))
        for axis_idx, label in enumerate(WRENCH_LABELS[3:], start=3):
            rr.log(f"force_sensor/wrench_filtered/torque/{label}", rr.Scalars(float(sample[axis_idx])))

    if save_rrd is not None:
        print(f"Saved Rerun recording: {save_rrd}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize /force_sensor/wrench_filtered with Rerun.")
    parser.add_argument("h5_path", nargs="?", type=Path, default=DEFAULT_H5_PATH, help="Path to intervention .h5 file")
    parser.add_argument("--save-rrd", type=Path, default=None, help="Also save a .rrd recording to this path")
    parser.add_argument("--no-spawn", action="store_true", help="Do not open the Rerun viewer")
    parser.add_argument("--memory-limit", type=str, default=None, help="Optional Rerun viewer memory limit, e.g. 2GB")
    args = parser.parse_args()

    h5_path = args.h5_path.expanduser().resolve()
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)

    time_s, wrench = _load_wrench(h5_path)
    duration = float(time_s[-1]) if time_s.size else 0.0
    print(f"Loaded {wrench.shape[0]} wrench samples from {h5_path}")
    print(f"Duration: {duration:.3f}s")
    means = {label: float(value) for label, value in zip(WRENCH_LABELS, np.nanmean(wrench, axis=0).round(4))}
    print("Mean:", means)

    _log_wrench_to_rerun(
        time_s,
        wrench,
        h5_path,
        save_rrd=args.save_rrd,
        memory_limit=args.memory_limit,
        no_spawn=args.no_spawn,
    )


if __name__ == "__main__":
    main()
