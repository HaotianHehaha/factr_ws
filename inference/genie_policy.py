#!/usr/bin/env python3
"""
Genie-Envisioner Policy Client

Handles connection to Genie WebSocket server and inference.
Supports both local mode (with Genie code) and remote mode (pure WebSocket client).
"""

import os
import sys
import time
import signal
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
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


def _safe_load_yaml(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_optional_path(path_value: Any, base_dir: Optional[Path]) -> Optional[Path]:
    if path_value in (None, ""):
        return None
    path = Path(path_value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


def _parse_video_crop(value: Any, name: str) -> Optional[Tuple[int, Optional[int], int, Optional[int]]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be [y0, y1, x0, x1], got {value!r}")

    y0, y1, x0, x1 = value
    y0 = int(y0)
    x0 = int(x0)
    y1 = None if y1 is None else int(y1)
    x1 = None if x1 is None else int(x1)
    return (y0, y1, x0, x1)


def _parse_video_output_size(value: Any, name: str) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be [width, height], got {value!r}")

    width, height = value
    return (int(width), int(height))


def _parse_video_transform_entry(raw: Any, name: str) -> Dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a mapping, got {type(raw).__name__}")

    return {
        "crop": _parse_video_crop(raw.get("crop"), f"{name}.crop"),
        "output_size": _parse_video_output_size(raw.get("output_size"), f"{name}.output_size"),
    }


def _load_video_transform_config(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {
            "defaults": {"crop": None, "output_size": None},
            "cameras": {},
        }

    raw = _safe_load_yaml(str(path))
    if not isinstance(raw, dict):
        raise ValueError(f"video_transform config must load to a mapping, got {type(raw).__name__}")

    defaults = _parse_video_transform_entry(raw.get("defaults"), "defaults")
    cameras_raw = raw.get("cameras") or {}
    cameras: Dict[str, Dict[str, Any]] = {}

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


def _find_genie_root(*paths: str) -> Optional[Path]:
    """Find Genie-Envisioner root directory from given paths."""
    for p in paths:
        if not p:
            continue
        cand = Path(p).expanduser().resolve()
        for parent in [cand] + list(cand.parents):
            if parent.name == "Genie-Envisioner":
                return parent
    return None


def _add_genie_to_syspath(genie_root: Path) -> None:
    """Add Genie paths to sys.path for imports."""
    genie_root = genie_root.resolve()
    genie_utils = genie_root / "web_infer_utils"
    for p in [genie_utils, genie_root]:
        p_str = str(p)
        if p_str not in sys.path:
            sys.path.insert(0, p_str)


class GeniePolicy:
    """
    Genie-Envisioner Policy Client.
    
    Connects to Genie WebSocket server and performs inference.
    Supports two modes:
    - Local mode (auto_start=True): Starts local Genie server, requires Genie code
    - Remote mode (auto_start=False, remote_only=True): Pure WebSocket client, no Genie code needed
    """
    
    def __init__(self, config: Dict[str, Any], config_base_dir: Optional[str | Path] = None):
        """
        Initialize Genie policy.
        
        Args:
            config: Configuration dictionary containing genie settings
        """
        genie_cfg = config.get("genie", {})
        self._config_base_dir = None if config_base_dir is None else Path(config_base_dir).resolve()
        
        # Server settings
        self._host = genie_cfg.get("host", "127.0.0.1")
        self._port = genie_cfg.get("port", 8001)
        self._auto_start = genie_cfg.get("auto_start", True)
        self._kill_previous = genie_cfg.get("kill_previous", True)
        self._remote_only = genie_cfg.get("remote_only", False)  # Pure client mode
        
        # Inference settings (can be configured without local Genie code)
        self._prompt = genie_cfg.get("prompt", "Move the robot arm to the target position")
        self._camera_order = genie_cfg.get("camera_order", ["wrist", "side_1", "side_2"])
        self._image_size = tuple(genie_cfg.get("image_size", [192, 256]))  # H, W
        self._execution_step = genie_cfg.get("execution_step", 54)
        self._action_dim = genie_cfg.get("action_dim", 3)
        self._display_preprocessed_image = bool(genie_cfg.get("display_preprocessed_image", False))
        self._display_window_name = str(genie_cfg.get("display_window_name", "Genie Input Preview"))
        self._video_transform_config_path = _resolve_optional_path(
            genie_cfg.get("video_transform_config_path"),
            self._config_base_dir,
        )
        self._video_transform_config = _load_video_transform_config(self._video_transform_config_path)
        
        self._policy = None
        self._server_process: Optional[subprocess.Popen] = None
        self._need_reset = True
        self._genie_root = None
        self._validate_video_transform_config()
        
        # Find Genie root for imports (needed for both modes)
        genie_root_hint = genie_cfg.get("genie_root", "")
        # self._genie_root = _find_genie_root(
        #     genie_root_hint,
        #     genie_cfg.get("config_path", ""),
        #     genie_cfg.get("weight_path", "")
        # )
        # if self._genie_root is None:
        #     raise ValueError(
        #         "Unable to locate Genie-Envisioner root. "
        #         "Please set genie.genie_root in config or ensure config_path/weight_path are under Genie-Envisioner."
        #     )
        
        # _add_genie_to_syspath(self._genie_root)
        
        # Import websocket client 
        current_dir = Path(__file__).parent.resolve()
        web_infer_utils_path = current_dir / "web_infer_utils"
        if web_infer_utils_path.exists() and str(web_infer_utils_path) not in sys.path:
            sys.path.insert(0, str(web_infer_utils_path))

        from web_infer_utils.openpi_client import websocket_client_policy
        self._websocket_policy_cls = websocket_client_policy.WebsocketClientPolicy
        
        # Remote-only mode: use WebSocket client without starting server
        if self._remote_only or (not self._auto_start):
            print(f"Genie Policy: Remote-only mode, connecting to {self._host}:{self._port}")
            self._connect()
        else:
            # Local mode: need additional config paths
            self._config_path = genie_cfg.get("config_path", "")
            self._weight_path = genie_cfg.get("weight_path", "")
            self._domain_name = genie_cfg.get("domain_name", "box_pivoting_lerobot")
            self._denoise_step = genie_cfg.get("denoise_step", 5)
            
            if not self._config_path or not self._weight_path:
                raise ValueError("genie.config_path and genie.weight_path are required for local mode")
            
            # Load Genie model config
            self._genie_cfg = _safe_load_yaml(self._config_path)
            
            # Start server and connect
            if self._auto_start:
                self._start_server()
            self._connect()
    
    def _kill_previous_processes(self) -> None:
        """Kill any existing Genie server processes."""
        patterns = [
            "web_infer_scripts/main_server.py",
            "Genie-Envisioner",
        ]
        try:
            output = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
        except Exception as e:
            print(f"Warning: Failed to scan processes: {e}")
            return
        
        current_pid = os.getpid()
        to_kill: List[int] = []
        
        for line in output.splitlines()[1:]:
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            pid_str, cmd = parts
            try:
                pid = int(pid_str)
            except ValueError:
                continue
            if pid == current_pid:
                continue
            if any(pat in cmd for pat in patterns):
                to_kill.append(pid)
        
        for pid in to_kill:
            try:
                os.kill(pid, signal.SIGTERM)
                print(f"Killed process {pid}")
            except Exception:
                pass
        
        if to_kill:
            time.sleep(1.0)
            for pid in to_kill:
                try:
                    os.kill(pid, 0)
                except Exception:
                    continue
                try:
                    os.kill(pid, signal.SIGKILL)
                except Exception:
                    pass
    
    def _start_server(self) -> None:
        """Start Genie WebSocket server."""
        if self._server_process is not None:
            return
        
        if self._kill_previous:
            self._kill_previous_processes()
        
        server_cmd = [
            sys.executable,
            "web_infer_scripts/main_server.py",
            "--config", self._config_path,
            "--weight", self._weight_path,
            "--host", self._host,
            "--port", str(self._port),
            "--domain_name", str(self._domain_name),
            "--action_dim", str(self._action_dim),
            "--denoise_step", str(self._denoise_step),
        ]
        
        print(f"Starting Genie server: {' '.join(server_cmd)}")
        # print(f"Working directory: {self._genie_root}")
        
        self._server_process = subprocess.Popen(
            server_cmd,
            # cwd=str(self._genie_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        
        # Wait for server to start
        print("Waiting for server to start...")
        time.sleep(5.0)
        print("Server should be ready")
    
    def _connect(self) -> None:
        """Connect to Genie server using Genie's WebSocket client."""
        if self._policy is not None:
            return
        
        max_retries = 10
        retry_delay = 2.0
        
        for i in range(max_retries):
            try:
                self._policy = self._websocket_policy_cls(
                    host=self._host,
                    port=self._port
                )
                metadata = self._policy.get_server_metadata()
                print(f"Connected to Genie server: {metadata}")
                return
            except Exception as e:
                if i < max_retries - 1:
                    print(f"Connection attempt {i+1} failed: {e}, retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                else:
                    raise RuntimeError(f"Failed to connect to Genie server after {max_retries} attempts")
    
    def _resize_image(self, image: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
        """Resize image to target size."""
        height, width = size_hw
        if cv2 is not None:
            return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        else:
            return np.array(Image.fromarray(image).resize((width, height), resample=Image.BILINEAR))

    def _validate_video_transform_config(self) -> None:
        target_size_wh = (int(self._image_size[1]), int(self._image_size[0]))
        entries = [("defaults", self._video_transform_config["defaults"])]
        entries.extend(
            (f"cameras[{cam_name}]", entry)
            for cam_name, entry in self._video_transform_config["cameras"].items()
        )

        for entry_name, entry in entries:
            output_size = entry.get("output_size")
            if output_size is None:
                continue
            if tuple(output_size) != target_size_wh:
                raise ValueError(
                    f"{entry_name}.output_size={list(output_size)} must match genie.image_size "
                    f"interpreted as [W, H]={list(target_size_wh)} for inference-time cropping"
                )

    def _get_camera_video_transform(self, cam_name: str) -> Dict[str, Any]:
        defaults = self._video_transform_config["defaults"]
        camera_cfg = self._video_transform_config["cameras"].get(cam_name, {})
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

    def _apply_video_transform_crop(self, image: np.ndarray, crop_cfg: Any, cam_name: str) -> np.ndarray:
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
        return self._resize_image(cropped, (image_h, image_w))

    def _build_preprocessed_display_canvas(self, image_items: List[Tuple[str, np.ndarray]]) -> Optional[np.ndarray]:
        if not image_items:
            return None

        display_frames: List[np.ndarray] = []
        for cam_name, image_rgb in image_items:
            frame = np.asarray(image_rgb, dtype=np.uint8)
            if cv2 is not None:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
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
            else:
                display_frames.append(frame)

        return np.concatenate(display_frames, axis=1)

    def _show_preprocessed_images(self, image_items: List[Tuple[str, np.ndarray]]) -> None:
        if not self._display_preprocessed_image or cv2 is None:
            return

        canvas = self._build_preprocessed_display_canvas(image_items)
        if canvas is None:
            return

        cv2.imshow(self._display_window_name, canvas)
        cv2.waitKey(1)
    
    def reset(self) -> None:
        """Mark that policy needs reset (will prepend <reset> to next prompt)."""
        self._need_reset = True
    
    def _prepare_prompt(self) -> str:
        """Prepare prompt string, adding <reset> prefix if needed."""
        if self._need_reset:
            self._need_reset = False
            return "<reset>" + self._prompt
        return self._prompt
    
    def prepare_observation(
        self,
        state: np.ndarray,
        images: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Prepare observation for Genie inference.
        
        Args:
            state: State vector (e.g., tcp_pose_euler [6])
            images: Dict of camera images {camera_name: [H, W, 3]}
        
        Returns:
            Dict with "state" and "obs" ready for Genie
        """
        height, width = self._image_size
        
        # Stack images in correct order
        image_list = []
        display_items: List[Tuple[str, np.ndarray]] = []
        for cam_name in self._camera_order:
            if cam_name in images:
                img = images[cam_name]
            else:
                print(f"Warning: Camera '{cam_name}' not found, using black image")
                img = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Ensure correct format
            img = np.asarray(img)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=-1)
            
            # Resize if needed
            if img.shape[0] != height or img.shape[1] != width:
                img = self._resize_image(img, (height, width))

            if self._video_transform_config_path is not None:
                video_transform = self._get_camera_video_transform(cam_name)
                img = self._apply_video_transform_crop(img, video_transform["crop"], cam_name)

            
            
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            
            image_list.append(img)
            display_items.append((cam_name, img))

        self._show_preprocessed_images(display_items)
        
        obs_images = np.stack(image_list, axis=0)  # [N_cameras, H, W, 3]
        state_vec = np.asarray(state, dtype=np.float32).flatten()
        
        return {
            "state": state_vec,
            "obs": obs_images
        }

    def _build_payload(self, obs: Dict[str, np.ndarray], use_ft_data: bool) -> Dict[str, Any]:
        return {
            "state": obs["state"],
            "obs": obs["obs"],
            "prompt": self._prepare_prompt(),
            "execution_step": self._execution_step,
            "ft_data": obs['ee_ft'] if use_ft_data else None,
        }

    def _normalize_actions(self, actions: Any) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.float32)

        if actions.ndim == 1:
            actions = actions[None, :]

        if actions.shape[0] > self._execution_step:
            actions = actions[:self._execution_step]

        return actions

    def infer_with_response(self, obs: Dict[str, np.ndarray], use_ft_data: bool = False) -> Dict[str, Any]:
        payload = self._build_payload(obs, use_ft_data)
        response = self._policy.infer(payload)
        if not isinstance(response, dict):
            raise TypeError(f'Expected policy response to be dict, got {type(response)!r}')

        normalized_response = dict(response)
        normalized_response["actions"] = self._normalize_actions(response.get("actions"))
        return normalized_response

    def infer(self, obs: Dict[str, np.ndarray], use_ft_data: bool = False) -> np.ndarray:
        """
        Run inference on Genie model.
        
        Args:
            obs: Observation dict with "state" and "obs" keys
        
        Returns:
            Action chunk array [execution_step, action_dim]
        """
        response = self.infer_with_response(obs, use_ft_data)
        return response["actions"]
    
    def close(self) -> None:
        """Clean up resources."""
        if self._server_process is not None:
            try:
                self._server_process.terminate()
                self._server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._server_process.kill()
            except Exception:
                pass
            self._server_process = None
        
        self._policy = None
        if self._display_preprocessed_image and cv2 is not None:
            try:
                cv2.destroyWindow(self._display_window_name)
            except Exception:
                pass
        print("Genie policy closed")
