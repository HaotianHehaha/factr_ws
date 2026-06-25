#!/usr/bin/env python3
"""Live 5-second ATI force-torque sensor viewer."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np


_PROJECT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from data_collection_final.config import load_config  # noqa: E402

try:
    import cv2
except ImportError:  # pragma: no cover - checked at runtime
    cv2 = None


CHANNELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
UNITS = ("N", "N", "N", "Nm", "Nm", "Nm")
COLORS = (
    (42, 88, 230),
    (40, 150, 80),
    (198, 92, 30),
    (150, 70, 180),
    (20, 145, 190),
    (120, 120, 35),
)
WINDOW_NAME = "ATI FT live view"


def _parse_args() -> argparse.Namespace:
    default_config = _PROJECT_DIR / "configs" / "example2.yaml"
    parser = argparse.ArgumentParser(
        description="Display the last N seconds of ATI six-axis force-torque data."
    )
    parser.add_argument(
        "--config",
        default=str(default_config),
        help="YAML config containing force_sensor settings.",
    )
    parser.add_argument("--ip", help="Override force_sensor.ip from config.")
    parser.add_argument(
        "--fps",
        type=float,
        help="Override force_sensor.fps from config.",
    )
    parser.add_argument(
        "--test-times",
        type=int,
        help="Override force_sensor.test_times used for startup bias estimation.",
    )
    parser.add_argument(
        "--window-s",
        type=float,
        default=5.0,
        help="Sliding window length in seconds.",
    )
    parser.add_argument(
        "--display-hz",
        type=float,
        default=30.0,
        help="OpenCV plot refresh rate.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Display window canvas width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=820,
        help="Display window canvas height.",
    )
    return parser.parse_args()


def _sensor_settings(args: argparse.Namespace) -> tuple[str, float, int]:
    config = load_config(args.config)
    sensor = config.force_sensor
    ip = args.ip or sensor.ip
    fps = args.fps if args.fps is not None else sensor.fps
    test_times = args.test_times if args.test_times is not None else sensor.test_times

    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if test_times <= 0:
        raise ValueError(f"test_times must be positive, got {test_times}")
    return ip, fps, test_times


def _create_sensor(ip: str, test_times: int):
    from data_collection_final.FT_base.FT_collection import AtiFt

    return AtiFt({"ip": ip, "test_times": test_times})


def _put_text(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float = 0.55,
    color: tuple[int, int, int] = (40, 40, 40),
    thickness: int = 1,
) -> None:
    if cv2 is None:
        return
    cv2.putText(
        canvas,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _axis_limits(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return -1.0, 1.0
    y_min = float(np.min(values))
    y_max = float(np.max(values))
    y_min = min(y_min, 0.0)
    y_max = max(y_max, 0.0)
    span = y_max - y_min
    if span < 1e-6:
        center = 0.5 * (y_min + y_max)
        return center - 1.0, center + 1.0
    pad = max(0.08 * span, 0.05)
    return y_min - pad, y_max + pad


def _polyline_points(
    samples: Iterable[tuple[float, np.ndarray]],
    channel_index: int,
    now_s: float,
    window_s: float,
    rect: tuple[int, int, int, int],
    y_min: float,
    y_max: float,
) -> np.ndarray:
    x0, y0, x1, y1 = rect
    width = max(1, x1 - x0)
    height = max(1, y1 - y0)
    y_span = max(1e-12, y_max - y_min)
    points = []
    for sample_t, wrench in samples:
        age_s = now_s - sample_t
        if age_s < 0.0 or age_s > window_s:
            continue
        x = x1 - int(round((age_s / window_s) * width))
        normalized = (float(wrench[channel_index]) - y_min) / y_span
        y = y1 - int(round(normalized * height))
        points.append((x, y))
    return np.asarray(points, dtype=np.int32)


def _draw_channel(
    canvas: np.ndarray,
    samples: list[tuple[float, np.ndarray]],
    channel_index: int,
    now_s: float,
    window_s: float,
    rect: tuple[int, int, int, int],
) -> None:
    if cv2 is None:
        return

    x0, y0, x1, y1 = rect
    values = (
        np.asarray([sample[1][channel_index] for sample in samples], dtype=np.float64)
        if samples
        else np.asarray([], dtype=np.float64)
    )
    y_min, y_max = _axis_limits(values)

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (205, 205, 205), 1)
    for frac in (0.25, 0.5, 0.75):
        y = y0 + int(round(frac * (y1 - y0)))
        cv2.line(canvas, (x0, y), (x1, y), (232, 232, 232), 1, cv2.LINE_AA)
    for frac in (0.2, 0.4, 0.6, 0.8):
        x = x0 + int(round(frac * (x1 - x0)))
        cv2.line(canvas, (x, y0), (x, y1), (238, 238, 238), 1, cv2.LINE_AA)

    if y_min <= 0.0 <= y_max:
        zero_y = y1 - int(round((-y_min / (y_max - y_min)) * (y1 - y0)))
        cv2.line(canvas, (x0, zero_y), (x1, zero_y), (185, 185, 185), 1, cv2.LINE_AA)

    label = f"{CHANNELS[channel_index]} ({UNITS[channel_index]})"
    _put_text(canvas, label, (x0 + 10, y0 + 24), 0.62, (35, 35, 35), 2)
    _put_text(canvas, f"{y_max:.3g}", (x0 + 10, y0 + 48), 0.45, (90, 90, 90))
    _put_text(canvas, f"{y_min:.3g}", (x0 + 10, y1 - 10), 0.45, (90, 90, 90))

    if samples:
        latest = samples[-1][1][channel_index]
        _put_text(
            canvas,
            f"now {latest:.3f}",
            (x1 - 120, y0 + 24),
            0.55,
            COLORS[channel_index],
            2,
        )
        points = _polyline_points(
            samples, channel_index, now_s, window_s, rect, y_min, y_max
        )
        if len(points) >= 2:
            cv2.polylines(
                canvas,
                [points],
                False,
                COLORS[channel_index],
                2,
                cv2.LINE_AA,
            )
    else:
        _put_text(canvas, "waiting for samples", (x0 + 10, y0 + 72), 0.55, (90, 90, 90))


def _render(
    samples: deque[tuple[float, np.ndarray]],
    now_s: float,
    window_s: float,
    fps: float,
    width: int,
    height: int,
    ip: str,
) -> np.ndarray:
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    sample_list = list(samples)

    _put_text(canvas, "ATI force-torque sensor", (24, 36), 0.78, (28, 28, 28), 2)
    _put_text(
        canvas,
        f"{ip}   last {window_s:.1f}s   target {fps:.1f} Hz   samples {len(sample_list)}   q/ESC quit   z re-zero",
        (24, 64),
        0.52,
        (70, 70, 70),
    )

    left = 24
    right = width - 24
    top = 90
    bottom = height - 30
    gap_x = 18
    gap_y = 22
    panel_w = (right - left - gap_x) // 2
    panel_h = (bottom - top - 2 * gap_y) // 3

    for idx in range(6):
        row = idx // 2
        col = idx % 2
        x0 = left + col * (panel_w + gap_x)
        y0 = top + row * (panel_h + gap_y)
        rect = (x0, y0, x0 + panel_w, y0 + panel_h)
        _draw_channel(canvas, sample_list, idx, now_s, window_s, rect)

    return canvas


def main() -> int:
    if cv2 is None:
        raise RuntimeError("OpenCV is required for live display. Install opencv-python.")

    args = _parse_args()
    ip, fps, test_times = _sensor_settings(args)
    window_s = max(args.window_s, 0.1)
    display_interval_s = 1.0 / max(args.display_hz, 1.0)
    sample_interval_s = 1.0 / fps

    print(
        f"[FT live] Initializing ATI sensor at {ip}. "
        f"Bias samples: {test_times}. Keep the sensor unloaded."
    )
    sensor = _create_sensor(ip, test_times)
    samples: deque[tuple[float, np.ndarray]] = deque()
    start_s = time.perf_counter()
    next_sample_s = start_s
    next_display_s = start_s

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            now_perf_s = time.perf_counter()

            if now_perf_s >= next_sample_s:
                measurement = sensor.get_ft_data()
                if measurement is not None:
                    wrench, stamp_s = measurement
                    rel_s = stamp_s - start_s
                    samples.append((rel_s, np.asarray(wrench, dtype=np.float64)))
                    cutoff_s = rel_s - window_s
                    while samples and samples[0][0] < cutoff_s:
                        samples.popleft()

                next_sample_s += sample_interval_s
                if next_sample_s < now_perf_s - sample_interval_s:
                    next_sample_s = now_perf_s + sample_interval_s

            if now_perf_s >= next_display_s:
                now_rel_s = now_perf_s - start_s
                frame = _render(
                    samples,
                    now_rel_s,
                    window_s,
                    fps,
                    args.width,
                    args.height,
                    ip,
                )
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("z"):
                    print("[FT live] Re-zeroing sensor. Keep it unloaded.")
                    sensor.update_bias()
                    samples.clear()
                    start_s = time.perf_counter()
                    next_sample_s = start_s
                    next_display_s = start_s
                    continue

                next_display_s += display_interval_s
                if next_display_s < now_perf_s - display_interval_s:
                    next_display_s = now_perf_s + display_interval_s

            sleep_until_s = min(next_sample_s, next_display_s)
            time.sleep(max(0.0002, min(0.005, sleep_until_s - time.perf_counter())))
    except KeyboardInterrupt:
        pass
    finally:
        sensor.close()
        cv2.destroyWindow(WINDOW_NAME)
        cv2.waitKey(1)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
