"""CLI for config-driven multimodal collection."""

from __future__ import annotations

import argparse
from datetime import datetime
import logging
from pathlib import Path
import select
import sys
import termios
import tty
from typing import Callable

import numpy as np

from data_collection_final.collector import MultiModalDataCollector
from data_collection_final.config import load_config

try:
    import cv2
except ImportError:  # pragma: no cover - import checked at runtime
    cv2 = None


_PREVIEW_WINDOW_NAME = "data_collection_final camera preview"
_UI_POLL_TIMEOUT_S = 0.03


class _KeyReader:
    def __enter__(self):
        if not sys.stdin.isatty():
            raise RuntimeError("Interactive key controls require a TTY.")
        self._fd = sys.stdin.fileno()
        self._old_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, exc_type, exc, tb):
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)

    def read_key(self, timeout_s: float = 0.1) -> str | None:
        ready, _, _ = select.select([sys.stdin], [], [], timeout_s)
        if not ready:
            return None
        return sys.stdin.read(1)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="collect-final-data",
        description="Record teleop + cameras + force sensor episodes to HDF5.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def _resolve_output_dir(config_path: Path, output_dir: str) -> Path:
    path = Path(output_dir)
    if path.is_absolute():
        return path
    return (config_path.parent / path).resolve()


def _next_episode_index(output_dir: Path, prefix: str) -> int:
    max_index = -1
    for path in output_dir.glob(f"{prefix}_*.h5"):
        stem = path.stem
        prefix_token = f"{prefix}_"
        if not stem.startswith(prefix_token):
            continue
        remainder = stem[len(prefix_token):]
        index_str = remainder.split("_", 1)[0]
        try:
            max_index = max(max_index, int(index_str))
        except ValueError:
            continue
    return max_index + 1


def _next_episode_path(output_dir: Path, prefix: str, index: int) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"{prefix}_{index:04d}_{timestamp}.h5"


class _LivePreviewWindow:
    def __init__(self, collector: MultiModalDataCollector):
        self._collector = collector
        self._window_open = False
        self._enabled = cv2 is not None and any(
            camera.enabled for camera in collector.config.cameras
        )
        self._failed = False

    def update(self, recording: bool, prompt_text: str | None = None) -> None:
        if not self._enabled or self._failed:
            return

        try:
            preview_frames = self._collector.get_latest_camera_frames()
            if not preview_frames:
                if self._window_open and cv2 is not None:
                    cv2.waitKey(1)
                return

            status_text = "RECORDING" if recording else "LIVE VIEW"
            if prompt_text is None:
                prompt_text = (
                    "Space: stop episode"
                    if recording
                    else "r: start  q: quit"
                )

            montage = _build_preview_montage(
                preview_frames,
                status_text=status_text,
                prompt_text=prompt_text,
            )
            cv2.namedWindow(_PREVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.imshow(_PREVIEW_WINDOW_NAME, montage)
            cv2.waitKey(1)
            self._window_open = True
        except Exception as exc:
            print(f"[Collector] Warning: failed to update preview window: {exc}")
            self._failed = True
            self.close()

    def close(self) -> None:
        if self._window_open and cv2 is not None:
            cv2.destroyWindow(_PREVIEW_WINDOW_NAME)
            cv2.waitKey(1)
        self._window_open = False


def _confirm_keep_episode(
    key_reader: _KeyReader,
    episode_index: int,
    preview_callback: Callable[[], None] | None = None,
) -> bool:
    print(
        f"[Collector] Keep episode {episode_index:04d}? "
        "Press 'y' to save or 'n' to discard."
    )
    while True:
        if preview_callback is not None:
            preview_callback()
        key = key_reader.read_key(timeout_s=_UI_POLL_TIMEOUT_S)
        if key is None:
            continue
        lower = key.lower()
        if lower == "y":
            return True
        if lower == "n":
            return False


def _frame_to_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return np.repeat(frame[..., None], 3, axis=2)
    if frame.ndim == 3 and frame.shape[2] == 1:
        return np.repeat(frame, 3, axis=2)
    if frame.ndim == 3 and frame.shape[2] >= 3:
        return frame[..., :3][..., ::-1].copy()
    raise ValueError(f"Unsupported preview frame shape: {frame.shape}")


def _save_preview_frames(
    preview_frames: dict[str, np.ndarray],
    preview_dir: Path,
) -> list[Path]:
    if cv2 is None:
        return []

    preview_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_paths = []
    for camera_name, frame in preview_frames.items():
        path = preview_dir / f"{timestamp}_{camera_name}.png"
        cv2.imwrite(str(path), _frame_to_bgr(frame))
        saved_paths.append(path)
    return saved_paths


def _build_preview_montage(
    preview_frames: dict[str, np.ndarray],
    status_text: str | None = None,
    prompt_text: str | None = None,
) -> np.ndarray:
    if cv2 is None:
        raise RuntimeError("OpenCV is required to show the camera preview window.")

    prepared_tiles = []
    max_height = 0
    for camera_name, frame in preview_frames.items():
        display = _frame_to_bgr(frame)
        cv2.putText(
            display,
            camera_name,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        prepared_tiles.append(display)
        max_height = max(max_height, display.shape[0])

    resized_tiles = []
    for tile in prepared_tiles:
        if tile.shape[0] != max_height:
            scale = max_height / tile.shape[0]
            new_width = max(1, int(round(tile.shape[1] * scale)))
            tile = cv2.resize(tile, (new_width, max_height))
        resized_tiles.append(tile)

    montage = np.concatenate(resized_tiles, axis=1)

    banner_lines = [line for line in (status_text, prompt_text) if line]
    if not banner_lines:
        return montage

    line_height = 30
    banner_height = 12 + line_height * len(banner_lines)
    banner = np.zeros((banner_height, montage.shape[1], 3), dtype=np.uint8)

    for line_idx, line in enumerate(banner_lines):
        color = (0, 255, 0)
        if line_idx == 0 and status_text is not None and "record" in status_text.lower():
            color = (0, 0, 255)
        y = 28 + line_idx * line_height
        cv2.putText(
            banner,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8 if line_idx == 0 else 0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    return np.concatenate([banner, montage], axis=0)


def _confirm_camera_preview(
    collector: MultiModalDataCollector,
    key_reader: _KeyReader,
    output_dir: Path,
    preview_window: _LivePreviewWindow,
) -> None:
    print("[Collector] Capturing one preview frame from each enabled camera ...")
    preview_frames = collector.get_camera_preview_frames(timeout_s=5.0)
    if not preview_frames:
        print("[Collector] No enabled cameras found. Skipping camera preview.")
        return

    preview_dir = output_dir / "_camera_preview"
    saved_paths = _save_preview_frames(preview_frames, preview_dir)

    if saved_paths:
        print(f"[Collector] Preview images saved to {preview_dir}")

    print(
        "[Collector] Check the three camera views, then press 'y' to continue "
        "or 'q' to quit."
    )

    while True:
        preview_window.update(
            recording=False,
            prompt_text="Check the three views  y: continue  q: quit",
        )
        key = key_reader.read_key(timeout_s=_UI_POLL_TIMEOUT_S)
        if key is None:
            continue
        lower = key.lower()
        if lower == "y":
            print("[Collector] Camera preview confirmed.")
            return
        if lower == "q":
            raise SystemExit(0)


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
    )

    config_path = Path(args.config).resolve()
    config_text = config_path.read_text(encoding="utf-8")
    config = load_config(config_path)
    output_dir = _resolve_output_dir(config_path, config.output.directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    collector = MultiModalDataCollector(config=config, config_text=config_text)
    print(
        f"[Collector] Connecting to teleop relay "
        f"tcp://{config.teleop.relay_ip}:{config.teleop.relay_port} ..."
    )
    if not collector.connect(timeout=config.teleop.connect_timeout_s):
        print("[Collector] ✗ Could not connect to TeleopFrame relay.")
        raise SystemExit(1)

    print("[Collector] ✓ Connected.")
    print(f"[Collector] Output directory: {output_dir}")

    episode_index = _next_episode_index(output_dir, config.output.prefix)

    recording = False
    preview_window = _LivePreviewWindow(collector)
    try:
        with _KeyReader() as key_reader:
            _confirm_camera_preview(collector, key_reader, output_dir, preview_window)
            print(
                "[Collector] Controls: press 'r' to start, space to stop, "
                "'y'/'n' to confirm save, 'q' to quit."
            )
            while True:
                preview_window.update(recording=recording)
                key = key_reader.read_key(timeout_s=_UI_POLL_TIMEOUT_S)
                if key is None:
                    continue

                lower = key.lower()
                if not recording and lower == "r":
                    collector.start_episode()
                    recording = True
                    print(f"[Collector] ▶ Episode {episode_index:04d} started.")
                    continue

                if recording and key == " ":
                    episode = collector.stop_episode()
                    if episode is None:
                        print("[Collector] ✗ No teleop data recorded.")
                    else:
                        keep_episode = _confirm_keep_episode(
                            key_reader,
                            episode_index,
                            preview_callback=lambda: preview_window.update(
                                recording=False,
                                prompt_text="Episode stopped  y: save  n: discard",
                            ),
                        )
                        if keep_episode:
                            episode_path = _next_episode_path(
                                output_dir,
                                config.output.prefix,
                                episode_index,
                            )
                            collector.save_episode_hdf5(
                                episode,
                                episode_path,
                                config_text=config_text,
                            )
                            print(f"[Collector] ■ Episode saved to {episode_path}")
                            episode_index += 1
                        else:
                            print(f"[Collector] ✗ Episode {episode_index:04d} discarded.")
                    recording = False
                    continue

                if lower == "q":
                    if recording:
                        print("[Collector] Stopping current episode before exit ...")
                        episode = collector.stop_episode()
                        if episode is not None:
                            episode_path = _next_episode_path(
                                output_dir,
                                config.output.prefix,
                                episode_index,
                            )
                            collector.save_episode_hdf5(
                                episode,
                                episode_path,
                                config_text=config_text,
                            )
                            print(f"[Collector] ■ Episode saved to {episode_path}")
                    break
    finally:
        preview_window.close()
        collector.disconnect()
        print("[Collector] Done.")


if __name__ == "__main__":
    main()
