#!/usr/bin/env python3
from __future__ import annotations

import shlex
import socket
import subprocess
import sys
import time
import os
from pathlib import Path
from typing import Any

import numpy as np
import websockets.sync.client

from inference.video_transform import VideoTransformPreprocessor, resolve_optional_path


class TavlaPolicyClient:
    def __init__(self, config: dict[str, Any], config_base_dir: str | Path | None = None):
        tavla_cfg = config.get("tavla", {})
        tunnel_cfg = config.get("ssh_tunnel", {})
        config_base_dir_path = None if config_base_dir is None else Path(config_base_dir).resolve()

        self._host = str(tavla_cfg.get("host", "127.0.0.1"))
        self._port = int(tavla_cfg.get("port", 18001))
        self._prompt = str(tavla_cfg.get("prompt", "Erase the whiteboard."))
        self._include_prompt = bool(tavla_cfg.get("include_prompt", True))
        self._camera_order = list(tavla_cfg.get("camera_order", ["wrist", "side_1", "side_2"]))
        self._image_size = tuple(tavla_cfg.get("image_size", [224, 224]))
        self._base_camera = str(tavla_cfg.get("base_camera", "side_1"))
        self._wrist_camera = str(tavla_cfg.get("wrist_camera", "wrist"))
        right_camera = tavla_cfg.get("right_camera", "side_2")
        self._right_camera = None if right_camera in (None, "") else str(right_camera)
        self._execution_step = int(tavla_cfg.get("execution_step", 30))
        self._action_dim = int(tavla_cfg.get("action_dim", 7))
        self._api_key = tavla_cfg.get("api_key")
        self._connect_timeout_s = float(tavla_cfg.get("connect_timeout_s", 5.0))
        self._include_execution_step = bool(tavla_cfg.get("include_execution_step", False))
        self._image_preprocessor = VideoTransformPreprocessor(
            image_size=self._image_size,
            config_path=resolve_optional_path(tavla_cfg.get("video_transform_config_path"), config_base_dir_path),
            display_preprocessed_image=bool(tavla_cfg.get("display_preprocessed_image", False)),
            display_window_name=str(tavla_cfg.get("display_window_name", "TA-VLA Input Preview")),
            section_name="tavla",
        )

        self._enable_tunnel = bool(tunnel_cfg.get("enable", True))
        self._tunnel_target = str(tunnel_cfg.get("ssh_target", "a100-062"))
        self._tunnel_local_port = int(tunnel_cfg.get("local_port", self._port))
        self._tunnel_remote_host = str(tunnel_cfg.get("remote_host", "127.0.0.1"))
        self._tunnel_remote_port = int(tunnel_cfg.get("remote_port", 8001))
        self._tunnel_startup_timeout_s = float(tunnel_cfg.get("startup_timeout_s", 20.0))

        self._policy = None
        self._own_tunnel = False

        current_dir = Path(__file__).parent.resolve()
        web_infer_utils_path = current_dir / "web_infer_utils"
        for path in [current_dir, web_infer_utils_path]:
            if path.exists() and str(path) not in sys.path:
                sys.path.insert(0, str(path))

        from web_infer_utils.openpi_client import websocket_client_policy

        self._websocket_policy_cls = websocket_client_policy.WebsocketClientPolicy

        if self._enable_tunnel:
            self._ensure_tunnel()
            self._host = "127.0.0.1"
            self._port = self._tunnel_local_port
        self._connect()

    @staticmethod
    def _local_port_open(host: str, port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            return sock.connect_ex((host, port)) == 0

    def _local_server_ready(self, host: str, port: int) -> bool:
        headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
        try:
            conn = websockets.sync.client.connect(
                f"ws://{host}:{port}",
                compression=None,
                max_size=None,
                open_timeout=self._connect_timeout_s,
                additional_headers=headers,
                proxy=None,
            )
            msg = conn.recv(timeout=self._connect_timeout_s)
            conn.close()
            return isinstance(msg, (bytes, bytearray))
        except Exception:
            return False

    def _ensure_tunnel(self) -> None:
        if self._local_port_open("127.0.0.1", self._tunnel_local_port):
            if self._local_server_ready("127.0.0.1", self._tunnel_local_port):
                print(f"Reusing existing SSH tunnel on localhost:{self._tunnel_local_port}")
                return
            raise RuntimeError(
                f"localhost:{self._tunnel_local_port} is already in use, "
                "but it is not serving the expected TA-VLA websocket endpoint."
            )

        tunnel_spec = f"{self._tunnel_local_port}:{self._tunnel_remote_host}:{self._tunnel_remote_port}"
        print(
            f"Opening SSH tunnel localhost:{self._tunnel_local_port} -> "
            f"{self._tunnel_target}:{self._tunnel_remote_host}:{self._tunnel_remote_port}"
        )
        ssh_env = os.environ.copy()
        ssh_env.pop("LD_LIBRARY_PATH", None)
        subprocess.run(
            [
                "ssh",
                "-f",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=30",
                "-L",
                tunnel_spec,
                self._tunnel_target,
                "-N",
            ],
            check=True,
            env=ssh_env,
        )
        self._own_tunnel = True

        deadline = time.time() + self._tunnel_startup_timeout_s
        while time.time() < deadline:
            if self._local_server_ready("127.0.0.1", self._tunnel_local_port):
                return
            time.sleep(0.2)
        raise TimeoutError(f"Timed out waiting for SSH tunnel on localhost:{self._tunnel_local_port}")

    def _connect(self) -> None:
        if self._policy is not None:
            return
        if not self._local_server_ready(self._host, self._port):
            raise RuntimeError(f"TA-VLA websocket endpoint is not ready at ws://{self._host}:{self._port}")

        self._policy = self._websocket_policy_cls(
            host=self._host,
            port=self._port,
            api_key=self._api_key,
            open_timeout=self._connect_timeout_s,
            ping_interval=None,
            ping_timeout=None,
        )
        metadata = self._policy.get_server_metadata()
        print(f"Connected to TA-VLA server: {metadata}")

    def reset(self) -> None:
        return

    def prepare_observation(
        self,
        *,
        q: np.ndarray | None = None,
        ee_pose: np.ndarray,
        gripper_state: np.ndarray,
        images: dict[str, np.ndarray],
        wrench_chunk: np.ndarray,
        wrench_valid_len: int | None = None,
    ) -> dict[str, Any]:
        height, width = self._image_size
        prepared_images: dict[str, np.ndarray] = {}
        display_items: list[tuple[str, np.ndarray]] = []
        for cam_name in self._camera_order:
            if cam_name in images:
                img = images[cam_name]
            else:
                print(f"Warning: Camera '{cam_name}' not found, using black image")
                img = np.zeros((height, width, 3), dtype=np.uint8)

            img = self._image_preprocessor.process_image(img, cam_name)
            prepared_images[cam_name] = img
            display_items.append((cam_name, img))

        self._image_preprocessor.show_images(display_items)

        payload: dict[str, Any] = {
            self._base_camera: prepared_images[self._base_camera],
            self._wrist_camera: prepared_images[self._wrist_camera],
            "observation.state.ee_pose": np.asarray(ee_pose, dtype=np.float32).reshape(7),
            "observation.state.gripper_state": np.asarray(gripper_state, dtype=np.float32).reshape(1),
            "observation.state.wrench_filtered_chunk": np.asarray(wrench_chunk, dtype=np.float32).reshape(-1),
        }
        if q is not None:
            payload["observation.state.q"] = np.asarray(q, dtype=np.float32).reshape(-1)
        if self._right_camera is not None:
            payload[self._right_camera] = prepared_images[self._right_camera]
        if wrench_valid_len is not None:
            payload["observation.state.wrench_chunk_valid_len"] = np.asarray([wrench_valid_len], dtype=np.int32)
        if self._include_prompt:
            payload["prompt"] = self._prompt
        if self._include_execution_step:
            payload["execution_step"] = self._execution_step
        return payload

    def _normalize_actions(self, actions: Any) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[0] > self._execution_step:
            actions = actions[: self._execution_step].copy()
        if actions.shape[1] < self._action_dim:
            raise ValueError(f"Expected TA-VLA action dim >= {self._action_dim}, got {actions.shape}")
        if actions.shape[1] > self._action_dim:
            actions = actions[:, : self._action_dim]
        return actions

    def infer(self, obs: dict[str, Any]) -> np.ndarray:
        if self._policy is None:
            raise RuntimeError("TA-VLA policy client is not connected")
        response = self._policy.infer(obs)
        if isinstance(response, dict):
            if "actions" in response:
                actions = response["actions"]
            elif "action" in response:
                actions = response["action"]
            else:
                available = ", ".join(sorted(response.keys()))
                raise KeyError(f"Policy response missing action key. Available keys: {available}")
        else:
            actions = response
        return self._normalize_actions(actions)

    def close(self) -> None:
        if self._policy is not None:
            ws = getattr(self._policy, "_ws", None)
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
        self._policy = None

        if self._enable_tunnel and self._own_tunnel:
            try:
                subprocess.run(
                    [
                        "bash",
                        "-lc",
                        (
                            "pkill -f "
                            + shlex.quote(
                                f"{self._tunnel_local_port}:{self._tunnel_remote_host}:{self._tunnel_remote_port} "
                                f"{self._tunnel_target}"
                            )
                            + " >/dev/null 2>&1 || true"
                        ),
                    ],
                    check=False,
                )
            except Exception:
                pass
        if hasattr(self, "_image_preprocessor"):
            self._image_preprocessor.close()
        print("TA-VLA policy closed")
