#!/usr/bin/env python3
"""Replay force-prediction comparison HDF5 recordings with Rerun."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECORD_DIR = ROOT / "data_collection_final" / "runs" / "force_prediction_comparison"
AXIS_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
SERIES = (
    ("original", "original_wrist_filtered"),
    ("corrected", "corrected_wrist"),
    ("external", "external_ground_truth_filtered"),
)


def _import_rerun() -> tuple[Any, Any]:
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: rerun. Run this script with factr_ws/.venv/bin/python."
        ) from exc
    return rr, rrb


def _newest_recording() -> Path:
    candidates = list(DEFAULT_RECORD_DIR.glob("*.h5"))
    if not candidates:
        raise FileNotFoundError(
            f"No comparison HDF5 found under {DEFAULT_RECORD_DIR}; pass h5_path explicitly."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_recording(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as h5:
        schema = str(h5.attrs.get("schema", ""))
        supported_schemas = {
            "force_prediction_comparison_v1",
            "force_prediction_comparison_v2",
        }
        if schema not in supported_schemas:
            raise ValueError(f"Unsupported schema {schema!r} in {path}")
        data = {
            "timestamp_us": np.asarray(h5["time/timestamp_us"], dtype=np.int64),
            "time_s": np.asarray(h5["time/relative_time_s"], dtype=np.float64),
            "attrs": dict(h5.attrs.items()),
        }
        for series_name, dataset_name in SERIES:
            values = np.asarray(h5[f"wrench/{dataset_name}"], dtype=np.float64)
            if values.ndim != 2 or values.shape[1] != 6:
                raise ValueError(f"Expected /wrench/{dataset_name} shape [N, 6], got {values.shape}")
            data[series_name] = values

    n = data["timestamp_us"].shape[0]
    for key in ("time_s", "original", "corrected", "external"):
        if data[key].shape[0] != n:
            raise ValueError(f"{key} length does not match timestamp length {n}")
    return data


def _time_view(rrb: Any, axis: str, visible_window_s: float | None):
    kwargs: dict[str, Any] = {
        "origin": f"comparison/{axis}",
        "plot_legend": rrb.PlotLegend(visible=True),
    }
    if visible_window_s is not None:
        kwargs["time_ranges"] = [
            rrb.VisibleTimeRange(
                "time",
                start=rrb.TimeRangeBoundary.cursor_relative(seconds=-visible_window_s),
                end=rrb.TimeRangeBoundary.cursor_relative(),
            )
        ]
    return rrb.TimeSeriesView(**kwargs)


def send_blueprint(rr: Any, rrb: Any, visible_window_s: float | None) -> None:
    rr.send_blueprint(
        rrb.Vertical(
            contents=[
                rrb.Horizontal(
                    contents=[
                        rrb.Vertical(
                            contents=[
                                _time_view(rrb, axis, visible_window_s)
                                for axis in AXIS_LABELS[:3]
                            ]
                        ),
                        rrb.Vertical(
                            contents=[
                                _time_view(rrb, axis, visible_window_s)
                                for axis in AXIS_LABELS[3:]
                            ]
                        ),
                    ]
                ),
                rr.blueprint.SelectionPanel(state=rrb.PanelState.Collapsed),
                rr.blueprint.TimePanel(state=rrb.PanelState.Collapsed),
            ]
        )
    )


def log_to_rerun(
    data: dict[str, Any],
    path: Path,
    *,
    stride: int,
    visible_window_s: float | None,
    save_rrd: Path | None,
    no_spawn: bool,
    memory_limit: str | None,
) -> None:
    rr, rrb = _import_rerun()
    rr.init(f"ForcePredictionComparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    if save_rrd is not None:
        save_rrd.parent.mkdir(parents=True, exist_ok=True)
        rr.save(save_rrd)
    if not no_spawn:
        spawn_kwargs = {"hide_welcome_screen": True}
        if memory_limit:
            spawn_kwargs["memory_limit"] = memory_limit
        rr.spawn(**spawn_kwargs)

    send_blueprint(rr, rrb, visible_window_s)
    rr.log("file/path", rr.TextDocument(str(path)))
    attrs = "\n".join(f"{key}: {value}" for key, value in sorted(data["attrs"].items()))
    rr.log("file/attrs", rr.TextDocument(attrs))

    for sample_idx in range(0, data["timestamp_us"].shape[0], max(1, int(stride))):
        rr.set_time("sample", sequence=sample_idx)
        rr.set_time("time", duration=float(data["time_s"][sample_idx]))
        for axis_idx, axis in enumerate(AXIS_LABELS):
            rr.log(
                f"comparison/{axis}/original_wrist_reading",
                rr.Scalars(float(data["original"][sample_idx, axis_idx])),
            )
            rr.log(
                f"comparison/{axis}/corrected_wrist_reading",
                rr.Scalars(float(data["corrected"][sample_idx, axis_idx])),
            )
            rr.log(
                f"comparison/{axis}/ground_truth_external_force",
                rr.Scalars(float(data["external"][sample_idx, axis_idx])),
            )

    if save_rrd is not None:
        print(f"Saved Rerun recording: {save_rrd}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay force comparison HDF5 with Rerun.")
    parser.add_argument("h5_path", nargs="?", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--visible-window-s", type=float, default=5.0)
    parser.add_argument("--save-rrd", type=Path)
    parser.add_argument("--no-spawn", action="store_true")
    parser.add_argument("--memory-limit", type=str)
    args = parser.parse_args()

    path = (args.h5_path or _newest_recording()).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    data = load_recording(path)
    n = int(data["timestamp_us"].shape[0])
    duration_s = float(data["time_s"][-1]) if n else 0.0
    print(f"Loaded {n} samples ({duration_s:.2f}s) from {path}")
    log_to_rerun(
        data,
        path,
        stride=max(1, int(args.stride)),
        visible_window_s=None if args.visible_window_s <= 0 else args.visible_window_s,
        save_rrd=args.save_rrd,
        no_spawn=bool(args.no_spawn),
        memory_limit=args.memory_limit,
    )


if __name__ == "__main__":
    main()
