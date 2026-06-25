#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_H5_PATH = Path(
    "/home/hanyu/Code/factr_ws/inference/recordings/wipe_vase/"
    "intervention_0003_20260521_212908.h5"
)

WRENCH_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")


def _import_h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: h5py. Run with factr_ws/.venv/bin/python or install h5py."
        ) from exc
    return h5py


def _import_matplotlib(show: bool) -> Any:
    try:
        import matplotlib

        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: matplotlib. Install it in .venv, e.g. `.venv/bin/pip install matplotlib`."
        ) from exc
    return plt


def _require_dataset(h5: Any, path: str) -> Any:
    if path not in h5:
        raise KeyError(f"Missing required dataset: /{path}")
    return h5[path]

def _load_data(h5_path: Path) -> dict[str, np.ndarray]:
    h5py = _import_h5py()
    with h5py.File(h5_path, "r") as h5:
        force_ts_us = np.asarray(_require_dataset(h5, "force_sensor/timestamp_us"), dtype=np.int64)
        wrench_filtered = np.asarray(_require_dataset(h5, "force_sensor/wrench_filtered"), dtype=np.float64)
        control_ts_us = np.asarray(_require_dataset(h5, "control/timestamp_us"), dtype=np.int64)
        policy_force_pred = np.asarray(_require_dataset(h5, "control/policy_force_pred"), dtype=np.float64)
        policy_chunk_index = np.asarray(_require_dataset(h5, "control/policy_chunk_index"), dtype=np.int64)

    if force_ts_us.ndim != 1:
        raise ValueError(f"Expected /force_sensor/timestamp_us shape [N], got {force_ts_us.shape}")
    if wrench_filtered.ndim != 2 or wrench_filtered.shape[1] != 6:
        raise ValueError(f"Expected /force_sensor/wrench_filtered shape [N, 6], got {wrench_filtered.shape}")
    if force_ts_us.shape[0] != wrench_filtered.shape[0]:
        raise ValueError(
            "Length mismatch: /force_sensor/timestamp_us has "
            f"{force_ts_us.shape[0]} samples, /force_sensor/wrench_filtered has {wrench_filtered.shape[0]}"
        )

    if control_ts_us.ndim != 1:
        raise ValueError(f"Expected /control/timestamp_us shape [M], got {control_ts_us.shape}")
    if policy_force_pred.ndim != 2 or policy_force_pred.shape[1] != 6:
        raise ValueError(f"Expected /control/policy_force_pred shape [M, 6], got {policy_force_pred.shape}")
    if control_ts_us.shape[0] != policy_force_pred.shape[0]:
        raise ValueError(
            "Length mismatch: /control/timestamp_us has "
            f"{control_ts_us.shape[0]} samples, /control/policy_force_pred has {policy_force_pred.shape[0]}"
        )
    if policy_chunk_index.shape[0] != policy_force_pred.shape[0]:
        raise ValueError(
            "Length mismatch: /control/policy_chunk_index has "
            f"{policy_chunk_index.shape[0]} samples, /control/policy_force_pred has {policy_force_pred.shape[0]}"
        )

    return {
        "force_ts_us": force_ts_us,
        "wrench_filtered": wrench_filtered,
        "control_ts_us": control_ts_us,
        "policy_force_pred": policy_force_pred,
        "policy_chunk_index": policy_chunk_index,
    }


def _relative_time_s(timestamp_us: np.ndarray, origin_us: int) -> np.ndarray:
    return (timestamp_us.astype(np.float64) - float(origin_us)) * 1e-6


def _chunk_slices(chunk_index: np.ndarray) -> list[slice]:
    if chunk_index.size == 0:
        return []
    break_points = np.flatnonzero(np.diff(chunk_index) != 0) + 1
    starts = np.r_[0, break_points]
    stops = np.r_[break_points, chunk_index.size]
    return [slice(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _plot(
    data: dict[str, np.ndarray],
    h5_path: Path,
    output_path: Path | None,
    *,
    show: bool,
    dpi: int,
) -> None:
    plt = _import_matplotlib(show)

    force_ts_us = data["force_ts_us"]
    control_ts_us = data["control_ts_us"]
    origin_us = int(force_ts_us[0]) if force_ts_us.size else int(control_ts_us[0])
    force_time_s = _relative_time_s(force_ts_us, origin_us)
    control_time_s = _relative_time_s(control_ts_us, origin_us)

    wrench_filtered = data["wrench_filtered"]
    policy_force_pred = data["policy_force_pred"]
    policy_chunk_index = data["policy_chunk_index"]
    chunk_ranges = _chunk_slices(policy_chunk_index)

    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, constrained_layout=True)
    fig.suptitle(h5_path.name)

    for axis_idx, (ax, label) in enumerate(zip(axes.flat, WRENCH_LABELS)):
        ax.plot(
            force_time_s,
            wrench_filtered[:, axis_idx],
            color="tab:blue",
            linewidth=1.1,
            label="wrench_filtered",
        )
        for range_idx, chunk_slice in enumerate(chunk_ranges):
            ax.plot(
                control_time_s[chunk_slice],
                policy_force_pred[chunk_slice, axis_idx],
                color="tab:orange",
                linewidth=1.2,
                marker=".",
                markersize=3.0,
                label="policy_force_pred" if range_idx == 0 else None,
            )
        ax.set_title(label)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=9)

    for ax in axes[-1, :]:
        ax.set_xlabel("time aligned to /force_sensor/timestamp_us start (s)")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi)
        print(f"Saved figure: {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot /force_sensor/wrench_filtered and /control/policy_force_pred on a shared timestamp axis. "
            "policy_force_pred is connected only within the same /control/policy_chunk_index."
        )
    )
    parser.add_argument("h5_path", nargs="?", type=Path, default=DEFAULT_H5_PATH, help="Path to intervention .h5 file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to <h5_stem>_force_policy_force_pred.png next to the H5 file.",
    )
    parser.add_argument("--show", action="store_true", help="Show the matplotlib window after saving")
    parser.add_argument("--dpi", type=int, default=180, help="Saved image DPI")
    args = parser.parse_args()

    h5_path = args.h5_path.expanduser().resolve()
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)

    output_path = args.output
    if output_path is None:
        output_path = h5_path.with_name(f"{h5_path.stem}_force_policy_force_pred.png")
    else:
        output_path = output_path.expanduser().resolve()

    data = _load_data(h5_path)
    print(f"Loaded force samples: {data['wrench_filtered'].shape[0]}")
    print(f"Loaded control samples: {data['policy_force_pred'].shape[0]}")
    print(f"Policy chunks: {np.unique(data['policy_chunk_index']).size}")
    _plot(data, h5_path, output_path, show=args.show, dpi=args.dpi)


if __name__ == "__main__":
    main()
