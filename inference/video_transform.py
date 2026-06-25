from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None
    from PIL import Image

try:
    import yaml
except ImportError:
    yaml = None


def _safe_load_yaml(path: Path) -> dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load video_transform config")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def resolve_optional_path(path_value: Any, base_dir: Path | None) -> Path | None:
    if path_value in (None, ""):
        return None
    path = Path(path_value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


def _parse_video_crop(value: Any, name: str) -> tuple[int, int | None, int, int | None] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be [y0, y1, x0, x1], got {value!r}")

    y0, y1, x0, x1 = value
    return (
        int(y0),
        None if y1 is None else int(y1),
        int(x0),
        None if x1 is None else int(x1),
    )


def _parse_video_output_size(value: Any, name: str) -> tuple[int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be [width, height], got {value!r}")

    width, height = value
    return (int(width), int(height))


def _parse_video_transform_entry(raw: Any, name: str) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a mapping, got {type(raw).__name__}")

    return {
        "crop": _parse_video_crop(raw.get("crop"), f"{name}.crop"),
        "output_size": _parse_video_output_size(raw.get("output_size"), f"{name}.output_size"),
    }


def load_video_transform_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {
            "defaults": {"crop": None, "output_size": None},
            "cameras": {},
        }

    raw = _safe_load_yaml(path)
    if not isinstance(raw, dict):
        raise ValueError(f"video_transform config must load to a mapping, got {type(raw).__name__}")

    defaults = _parse_video_transform_entry(raw.get("defaults"), "defaults")
    cameras_raw = raw.get("cameras") or {}
    cameras: dict[str, dict[str, Any]] = {}

    if isinstance(cameras_raw, list):
        for idx, item in enumerate(cameras_raw):
            if not isinstance(item, dict):
                raise ValueError(
                    f"cameras[{idx}] in video_transform config must be a mapping, got {type(item).__name__}"
                )
            cam_name = item.get("name")
            if not cam_name:
                raise ValueError(f"cameras[{idx}] in video_transform config is missing a camera name")
            cameras[str(cam_name)] = _parse_video_transform_entry(item, f"cameras[{cam_name}]")
    elif isinstance(cameras_raw, dict):
        for cam_name, item in cameras_raw.items():
            cameras[str(cam_name)] = _parse_video_transform_entry(item, f"cameras[{cam_name}]")
    else:
        raise ValueError(
            f"video_transform config cameras must be a list or mapping, got {type(cameras_raw).__name__}"
        )

    return {
        "defaults": defaults,
        "cameras": cameras,
    }


class VideoTransformPreprocessor:
    def __init__(
        self,
        *,
        image_size: tuple[int, int],
        config_path: Path | None,
        display_preprocessed_image: bool = False,
        display_window_name: str = "Policy Input Preview",
        section_name: str = "policy",
    ) -> None:
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.config_path = config_path
        self.display_preprocessed_image = bool(display_preprocessed_image)
        self.display_window_name = str(display_window_name)
        self.section_name = section_name
        self.config = load_video_transform_config(config_path)
        self._validate_config()

    def resize_image(self, image: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
        height, width = size_hw
        if cv2 is not None:
            return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        return np.array(Image.fromarray(image).resize((width, height), resample=Image.BILINEAR))

    def _validate_config(self) -> None:
        target_size_wh = (int(self.image_size[1]), int(self.image_size[0]))
        entries = [("defaults", self.config["defaults"])]
        entries.extend((f"cameras[{cam_name}]", entry) for cam_name, entry in self.config["cameras"].items())

        for entry_name, entry in entries:
            output_size = entry.get("output_size")
            if output_size is None:
                continue
            if tuple(output_size) != target_size_wh:
                raise ValueError(
                    f"{entry_name}.output_size={list(output_size)} must match {self.section_name}.image_size "
                    f"interpreted as [W, H]={list(target_size_wh)} for inference-time cropping"
                )

    def _get_camera_transform(self, cam_name: str) -> dict[str, Any]:
        defaults = self.config["defaults"]
        camera_cfg = self.config["cameras"].get(cam_name, {})
        crop_cfg = camera_cfg.get("crop")
        output_size = camera_cfg.get("output_size")
        if crop_cfg is None:
            crop_cfg = defaults.get("crop")
        if output_size is None:
            output_size = defaults.get("output_size")
        return {
            "crop": crop_cfg,
            "output_size": output_size,
        }

    def _apply_crop(self, image: np.ndarray, crop_cfg: Any, cam_name: str) -> np.ndarray:
        if crop_cfg is None:
            return image

        image_h, image_w = image.shape[:2]
        y0, y1, x0, x1 = crop_cfg
        y1 = image_h if y1 is None else y1
        x1 = image_w if x1 is None else x1

        if not (0 <= y0 < y1 <= image_h):
            raise ValueError(
                f"Invalid crop rows for camera {cam_name!r}: {[y0, y1]} outside resized image height {image_h}"
            )
        if not (0 <= x0 < x1 <= image_w):
            raise ValueError(
                f"Invalid crop cols for camera {cam_name!r}: {[x0, x1]} outside resized image width {image_w}"
            )

        if y0 == 0 and y1 == image_h and x0 == 0 and x1 == image_w:
            return image

        cropped = image[y0:y1, x0:x1]
        return self.resize_image(cropped, (image_h, image_w))

    def process_image(self, image: np.ndarray, cam_name: str) -> np.ndarray:
        height, width = self.image_size
        img = np.asarray(image)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=-1)
        if img.shape[0] != height or img.shape[1] != width:
            img = self.resize_image(img, (height, width))

        if self.config_path is not None:
            transform = self._get_camera_transform(cam_name)
            img = self._apply_crop(img, transform["crop"], cam_name)

        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img

    def show_images(self, image_items: list[tuple[str, np.ndarray]]) -> None:
        if not self.display_preprocessed_image or cv2 is None or not image_items:
            return

        display_frames: list[np.ndarray] = []
        for cam_name, image_rgb in image_items:
            frame_bgr = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            cv2.putText(
                frame_bgr,
                cam_name,
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            display_frames.append(frame_bgr)

        cv2.imshow(self.display_window_name, np.concatenate(display_frames, axis=1))
        cv2.waitKey(1)

    def close(self) -> None:
        if self.display_preprocessed_image and cv2 is not None:
            cv2.destroyWindow(self.display_window_name)
