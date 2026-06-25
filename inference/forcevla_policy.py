#!/usr/bin/env python3
from __future__ import annotations

import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import websockets.sync.client

from inference.video_transform import VideoTransformPreprocessor, resolve_optional_path


class ForceVLAPolicyClient:
    def __init__(self, config: dict[str, Any], config_base_dir: str | Path | None = None):
        forcevla_cfg = config.get("forcevla", {})
        tunnel_cfg = config.get("ssh_tunnel", {})
        remote_server_cfg = config.get("remote_server", {})
        config_base_dir_path = None if config_base_dir is None else Path(config_base_dir).resolve()

        self._host = str(forcevla_cfg.get("host", "127.0.0.1"))
        self._port = int(forcevla_cfg.get("port", 18000))
        self._prompt = str(forcevla_cfg.get("prompt", "Erase the whiteboard."))
        self._include_prompt = bool(forcevla_cfg.get("include_prompt", True))
        self._camera_order = list(forcevla_cfg.get("camera_order", ["wrist", "side_1", "side_2"]))
        self._image_size = tuple(forcevla_cfg.get("image_size", [224, 224]))
        self._base_camera = str(forcevla_cfg.get("base_camera", "side_1"))
        self._wrist_camera = str(forcevla_cfg.get("wrist_camera", "wrist"))
        right_camera = forcevla_cfg.get("right_camera")
        self._right_camera = None if right_camera in (None, "") else str(right_camera)
        self._execution_step = int(forcevla_cfg.get("execution_step", 30))
        self._action_dim = int(forcevla_cfg.get("action_dim", 7))
        self._api_key = forcevla_cfg.get("api_key")
        self._connect_timeout_s = float(forcevla_cfg.get("connect_timeout_s", 5.0))
        self._include_execution_step = bool(forcevla_cfg.get("include_execution_step", True))
        self._image_preprocessor = VideoTransformPreprocessor(
            image_size=self._image_size,
            config_path=resolve_optional_path(forcevla_cfg.get("video_transform_config_path"), config_base_dir_path),
            display_preprocessed_image=bool(forcevla_cfg.get("display_preprocessed_image", False)),
            display_window_name=str(forcevla_cfg.get("display_window_name", "ForceVLA Input Preview")),
            section_name="forcevla",
        )

        self._enable_tunnel = bool(tunnel_cfg.get("enable", True))
        self._tunnel_target = str(tunnel_cfg.get("ssh_target", "a100-062"))
        self._tunnel_local_port = int(tunnel_cfg.get("local_port", self._port))
        self._tunnel_remote_host = str(tunnel_cfg.get("remote_host", "127.0.0.1"))
        self._tunnel_remote_port = int(tunnel_cfg.get("remote_port", 8000))
        self._tunnel_startup_timeout_s = float(tunnel_cfg.get("startup_timeout_s", 20.0))

        self._auto_start_remote_server = bool(remote_server_cfg.get("auto_start", True))
        self._remote_server_target = str(remote_server_cfg.get("ssh_target", self._tunnel_target))
        self._remote_server_port = int(remote_server_cfg.get("port", self._tunnel_remote_port))
        self._remote_server_workdir = str(remote_server_cfg.get("workdir", "/data/ForceVLA"))
        self._remote_server_python = str(
            remote_server_cfg.get("python_bin", "/data/miniconda3-yanzeyu/envs/forcevla/bin/python")
        )
        self._remote_policy_config = str(
            remote_server_cfg.get("policy_config", "forcevla_wipe_board_lora_traverse")
        )
        self._remote_checkpoint_dir = str(
            remote_server_cfg.get(
                "checkpoint_dir",
                "/data/ForceVLA/checkpoints/forcevla_wipe_board_lora_traverse/"
                "wipe_board_traverse_8gpu_20260415/10000",
            )
        )
        self._remote_default_prompt = remote_server_cfg.get("default_prompt")
        self._remote_record = bool(remote_server_cfg.get("record", False))
        self._remote_log_file = str(remote_server_cfg.get("log_file", "/tmp/forcevla_wipe_board_8000.log"))
        self._remote_startup_timeout_s = float(remote_server_cfg.get("startup_timeout_s", 180.0))
        self._reuse_existing_remote_server = bool(remote_server_cfg.get("reuse_existing", True))

        self._policy = None
        self._own_tunnel = False

        current_dir = Path(__file__).parent.resolve()
        web_infer_utils_path = current_dir / "web_infer_utils"
        for path in [current_dir, web_infer_utils_path]:
            if path.exists() and str(path) not in sys.path:
                sys.path.insert(0, str(path))

        from web_infer_utils.openpi_client import websocket_client_policy

        self._websocket_policy_cls = websocket_client_policy.WebsocketClientPolicy

        if self._auto_start_remote_server:
            self._ensure_remote_server()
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

    def _run_remote_command(
        self,
        ssh_target: str,
        *remote_args: str,
        capture_output: bool = False,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        remote_cmd = " ".join(shlex.quote(arg) for arg in remote_args)
        ssh_env = os.environ.copy()
        ssh_env.pop("LD_LIBRARY_PATH", None)
        return subprocess.run(
            ["ssh", ssh_target, remote_cmd],
            check=check,
            capture_output=capture_output,
            text=True,
            env=ssh_env,
        )

    def _remote_port_open(self, ssh_target: str, port: int) -> bool:
        result = self._run_remote_command(
            ssh_target,
            self._remote_server_python,
            "-c",
            (
                "import socket; "
                "s=socket.socket(); "
                "s.settimeout(1.0); "
                f"print(int(s.connect_ex(('127.0.0.1', {port})) == 0))"
            ),
            capture_output=True,
        )
        return result.returncode == 0 and result.stdout.strip().endswith("1")

    def _remote_server_process_running(self) -> bool:
        pattern = f"scripts/serve_policy.py --port {self._remote_server_port}"
        result = self._run_remote_command(
            self._remote_server_target,
            "bash",
            "-lc",
            f"pgrep -af {shlex.quote(pattern)} || true",
            capture_output=True,
        )
        if result.returncode != 0:
            return False

        for line in result.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            # `pgrep -af <pattern>` can match the pgrep invocation itself on the remote host.
            if "pgrep -af" in line:
                continue
            if pattern in line:
                return True
        return False

    def _remote_server_ready(self) -> bool:
        api_key = None if self._api_key is None else str(self._api_key)
        probe_code = (
            "import websockets.sync.client\n"
            f"api_key = {api_key!r}\n"
            "headers = {'Authorization': f'Api-Key {api_key}'} if api_key else None\n"
            "try:\n"
            "    conn = websockets.sync.client.connect(\n"
            f"        'ws://127.0.0.1:{self._remote_server_port}',\n"
            "        compression=None,\n"
            "        max_size=None,\n"
            f"        open_timeout={self._connect_timeout_s},\n"
            "        additional_headers=headers,\n"
            "    )\n"
            f"    msg = conn.recv(timeout={self._connect_timeout_s})\n"
            "    conn.close()\n"
            "    print(int(isinstance(msg, (bytes, bytearray))))\n"
            "except Exception:\n"
            "    print(0)\n"
        )
        result = self._run_remote_command(
            self._remote_server_target,
            self._remote_server_python,
            "-c",
            probe_code,
            capture_output=True,
        )
        return result.returncode == 0 and result.stdout.strip().endswith("1")

    def _local_server_ready(self, host: str, port: int) -> bool:
        headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
        uri = f"ws://{host}:{port}"
        try:
            conn = websockets.sync.client.connect(
                uri,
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

    def _tail_remote_log(self, lines: int = 40) -> str:
        result = self._run_remote_command(
            self._remote_server_target,
            "tail",
            "-n",
            str(lines),
            self._remote_log_file,
            capture_output=True,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip()
            return stderr or f"Failed to read remote log {self._remote_log_file}"
        return result.stdout.strip()

    def _wait_for_remote_server_ready(self, timeout_s: float, *, reason: str) -> bool:
        deadline = time.time() + timeout_s
        print(reason)
        while time.time() < deadline:
            if self._remote_server_ready():
                print("ForceVLA remote server is ready")
                return True
            time.sleep(2.0)
        return False

    def _ensure_remote_server(self) -> None:
        if self._reuse_existing_remote_server:
            if self._remote_server_ready():
                print(
                    f"ForceVLA remote server already ready on "
                    f"{self._remote_server_target}:127.0.0.1:{self._remote_server_port}"
                )
                return
            if self._remote_server_process_running():
                if self._wait_for_remote_server_ready(
                    self._remote_startup_timeout_s,
                    reason=(
                        "ForceVLA remote server process already exists; "
                        "waiting for websocket readiness..."
                    ),
                ):
                    return
                log_tail = self._tail_remote_log()
                raise TimeoutError(
                    "Timed out waiting for existing remote ForceVLA server process to become ready.\n"
                    f"Remote log tail ({self._remote_log_file}):\n{log_tail}"
                )
            if self._remote_port_open(self._remote_server_target, self._remote_server_port):
                log_tail = self._tail_remote_log()
                raise RuntimeError(
                    f"Remote port {self._remote_server_port} on {self._remote_server_target} is already in use, "
                    "but no ready ForceVLA websocket server responded.\n"
                    f"Remote log tail ({self._remote_log_file}):\n{log_tail}"
                )

        record_flag = " --record" if self._remote_record else ""
        prompt_flag = (
            f" --default-prompt={shlex.quote(str(self._remote_default_prompt))}"
            if self._remote_default_prompt
            else ""
        )
        remote_cmd = (
            f"cd {shlex.quote(self._remote_server_workdir)} && "
            f"nohup {shlex.quote(self._remote_server_python)} scripts/serve_policy.py "
            f"--port {self._remote_server_port}"
            f"{record_flag}{prompt_flag} "
            f"policy:checkpoint "
            f"--policy.config={shlex.quote(self._remote_policy_config)} "
            f"--policy.dir={shlex.quote(self._remote_checkpoint_dir)} "
            f">{shlex.quote(self._remote_log_file)} 2>&1 < /dev/null &"
        )
        print(
            f"Starting ForceVLA remote server on {self._remote_server_target} "
            f"(port {self._remote_server_port})"
        )
        self._run_remote_command(self._remote_server_target, "bash", "-lc", remote_cmd, check=True)

        if self._wait_for_remote_server_ready(
            self._remote_startup_timeout_s,
            reason="Waiting for ForceVLA remote server websocket endpoint to become ready...",
        ):
            return
        log_tail = self._tail_remote_log()
        raise TimeoutError(
            f"Timed out waiting for remote ForceVLA server on "
            f"{self._remote_server_target}:{self._remote_server_port}\n"
            f"Remote log tail ({self._remote_log_file}):\n{log_tail}"
        )

    def _ensure_tunnel(self) -> None:
        if self._local_port_open("127.0.0.1", self._tunnel_local_port):
            if self._local_server_ready("127.0.0.1", self._tunnel_local_port):
                print(f"Reusing existing SSH tunnel on localhost:{self._tunnel_local_port}")
                return
            raise RuntimeError(
                f"localhost:{self._tunnel_local_port} is already in use, "
                "but it is not serving the expected ForceVLA websocket endpoint."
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
            raise RuntimeError(f"ForceVLA websocket endpoint is not ready at ws://{self._host}:{self._port}")

        try:
            self._policy = self._websocket_policy_cls(
                host=self._host,
                port=self._port,
                api_key=self._api_key,
                open_timeout=self._connect_timeout_s,
                ping_interval=None,
                ping_timeout=None,
            )
            metadata = self._policy.get_server_metadata()
            print(f"Connected to ForceVLA server: {metadata}")
        except Exception as exc:
            raise RuntimeError(f"Failed to connect to ForceVLA server at ws://{self._host}:{self._port}") from exc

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
            raise ValueError(f"Expected ForceVLA action dim >= {self._action_dim}, got {actions.shape}")
        if actions.shape[1] > self._action_dim:
            actions = actions[:, : self._action_dim]
        return actions

    def infer(self, obs: dict[str, Any]) -> np.ndarray:
        if self._policy is None:
            raise RuntimeError("ForceVLA policy client is not connected")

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

        print("ForceVLA policy closed")
