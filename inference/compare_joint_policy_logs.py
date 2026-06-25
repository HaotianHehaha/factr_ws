#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class LogBundle:
    label: str
    action_rows: list[dict[str, str]]
    control_rows: list[dict[str, str]]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _vec(row: dict[str, str], prefix: str, width: int = 7) -> np.ndarray:
    return np.asarray([float(row[f"{prefix}_{idx}"]) for idx in range(width)], dtype=np.float64)


def _stack(rows: list[dict[str, str]], prefix: str) -> np.ndarray:
    if not rows:
        return np.zeros((0, 7), dtype=np.float64)
    return np.stack([_vec(row, prefix) for row in rows], axis=0)


def _fmt_vec(vec: np.ndarray) -> str:
    return np.array2string(np.asarray(vec), precision=4, suppress_small=True, floatmode="fixed")


def _norm_stats(values: np.ndarray) -> str:
    if values.size == 0:
        return "n/a"
    return f"mean={values.mean():.4f}, p50={np.median(values):.4f}, max={values.max():.4f}"


def _load_bundle(label: str, directory: Path) -> LogBundle:
    return LogBundle(
        label=label,
        action_rows=_read_csv(directory / "action_debug.csv"),
        control_rows=_read_csv(directory / "control_debug.csv"),
    )


def _make_ik_bridge():
    try:
        from inference.ik_bridge import MuJoCoIKBridge
    except Exception as exc:
        print(f"TCP summary skipped: failed to import MuJoCo IK bridge: {exc}")
        return None

    xml_path = ROOT / "factr_teleoperator" / "franka_fr3" / "fr3_with_hand.xml"
    try:
        return MuJoCoIKBridge(
            xml_path=str(xml_path),
            frame_type="site",
            frame_name="custom_tcp",
            joint_names=[
                "fr3_joint1",
                "fr3_joint2",
                "fr3_joint3",
                "fr3_joint4",
                "fr3_joint5",
                "fr3_joint6",
                "fr3_joint7",
            ],
        )
    except Exception as exc:
        print(f"TCP summary skipped: failed to initialize MuJoCo IK bridge: {exc}")
        return None


def _tcp_delta(ik, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
    if q_from.size == 0 or q_to.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    deltas = []
    for before, after in zip(q_from, q_to, strict=True):
        pose_before = ik.get_current_pose7(before)
        pose_after = ik.get_current_pose7(after)
        deltas.append(pose_after[:3] - pose_before[:3])
    return np.stack(deltas, axis=0)


def summarize(bundle: LogBundle, ik=None) -> None:
    print(f"\n## {bundle.label}")
    print(f"action chunks: {len(bundle.action_rows)}")
    print(f"control steps: {len(bundle.control_rows)}")

    if bundle.action_rows:
        q = _stack(bundle.action_rows, "q")
        target_raw = _stack(bundle.action_rows, "target_raw")
        target_clipped = _stack(bundle.action_rows, "target_clipped")
        delta_raw = target_raw - q
        delta_clipped = target_clipped - q
        saturated = np.any(np.abs(delta_raw - delta_clipped) > 1e-5, axis=1)

        print("chunk first-frame raw delta norm:", _norm_stats(np.linalg.norm(delta_raw, axis=1)))
        print("chunk first-frame clipped delta norm:", _norm_stats(np.linalg.norm(delta_clipped, axis=1)))
        print(f"chunk saturation rate: {saturated.mean() * 100.0:.1f}%")
        print("mean raw delta:", _fmt_vec(delta_raw.mean(axis=0)))
        print("mean clipped delta:", _fmt_vec(delta_clipped.mean(axis=0)))
        print("first q:", _fmt_vec(q[0]))
        print("first target_raw:", _fmt_vec(target_raw[0]))
        print("first delta_raw:", _fmt_vec(delta_raw[0]))

        if ik is not None:
            tcp_raw = _tcp_delta(ik, q, target_raw)
            tcp_clipped = _tcp_delta(ik, q, target_clipped)
            print("chunk first-frame TCP raw delta mean:", _fmt_vec(tcp_raw.mean(axis=0)))
            print("chunk first-frame TCP clipped delta mean:", _fmt_vec(tcp_clipped.mean(axis=0)))

    if bundle.control_rows:
        q_before = _stack(bundle.control_rows, "q_before")
        q_after = _stack(bundle.control_rows, "q_after")
        target_clipped = _stack(bundle.control_rows, "target_clipped")
        delta_raw = _stack(bundle.control_rows, "delta_raw")
        delta_clipped = _stack(bundle.control_rows, "delta_clipped")
        delta_observed = _stack(bundle.control_rows, "delta_observed")
        tracking_error = _stack(bundle.control_rows, "tracking_error")

        print("step raw delta norm:", _norm_stats(np.linalg.norm(delta_raw, axis=1)))
        print("step clipped delta norm:", _norm_stats(np.linalg.norm(delta_clipped, axis=1)))
        print("step observed delta norm:", _norm_stats(np.linalg.norm(delta_observed, axis=1)))
        print("step tracking error norm:", _norm_stats(np.linalg.norm(tracking_error, axis=1)))
        print("total observed q change:", _fmt_vec(q_after[-1] - q_before[0]))
        print("mean observed q delta:", _fmt_vec(delta_observed.mean(axis=0)))
        print("final target_clipped - final q_after:", _fmt_vec(target_clipped[-1] - q_after[-1]))

        if ik is not None:
            tcp_observed = _tcp_delta(ik, q_before, q_after)
            tcp_total = _tcp_delta(ik, q_before[:1], q_after[-1:])[0]
            print("step observed TCP delta norm:", _norm_stats(np.linalg.norm(tcp_observed, axis=1)))
            print("total observed TCP change:", _fmt_vec(tcp_total))


def compare(a: LogBundle, b: LogBundle) -> None:
    if not a.action_rows or not b.action_rows:
        return
    n = min(len(a.action_rows), len(b.action_rows))
    a_delta = _stack(a.action_rows[:n], "delta_raw")
    b_delta = _stack(b.action_rows[:n], "delta_raw")
    print("\n## Direct Chunk Comparison")
    print(f"paired chunks: {n}")
    print(f"{a.label} mean raw delta:", _fmt_vec(a_delta.mean(axis=0)))
    print(f"{b.label} mean raw delta:", _fmt_vec(b_delta.mean(axis=0)))
    print(f"{b.label} - {a.label} mean raw delta:", _fmt_vec((b_delta - a_delta).mean(axis=0)))
    cosine = np.sum(a_delta * b_delta, axis=1) / (
        np.linalg.norm(a_delta, axis=1) * np.linalg.norm(b_delta, axis=1) + 1e-9
    )
    print(f"raw delta cosine similarity: {_norm_stats(cosine)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ForceVLA and TA-VLA joint_qcmd debug logs.")
    parser.add_argument(
        "--forcevla-dir",
        type=Path,
        default=ROOT / "inference" / "recordings" / "forcevla_wipe_board",
    )
    parser.add_argument(
        "--tavla-dir",
        type=Path,
        default=ROOT / "inference" / "recordings" / "tavla_wipe_board",
    )
    parser.add_argument("--no-tcp", action="store_true", help="Skip MuJoCo TCP displacement summaries.")
    args = parser.parse_args()

    forcevla = _load_bundle("ForceVLA", args.forcevla_dir)
    tavla = _load_bundle("TA-VLA", args.tavla_dir)
    ik = None if args.no_tcp else _make_ik_bridge()

    summarize(forcevla, ik=ik)
    summarize(tavla, ik=ik)
    compare(forcevla, tavla)


if __name__ == "__main__":
    main()
