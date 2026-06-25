#!/usr/bin/env python3
from __future__ import annotations

import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import websockets.sync.client

from inference.video_transform import VideoTransformPreprocessor, resolve_optional_path


class FastWAMPolicyClient:
    def __init__(self, config: dict[str, Any], config_base_dir: str | Path | None = None):
        fastwam_cfg = config.get("fastwam", {})
        tunnel_cfg = config.get("ssh_tunnel", {})
        remote_server_cfg = config.get("remote_server", {})
        config_base_dir_path = None if config_base_dir is None else Path(config_base_dir).resolve()

        self._host = str(fastwam_cfg.get("host", "127.0.0.1"))
        self._port = int(fastwam_cfg.get("port", 18035))
        self._api_key = fastwam_cfg.get("api_key")
        self._prompt = str(fastwam_cfg.get("prompt", "Erase the whiteboard."))
        self._include_prompt = bool(fastwam_cfg.get("include_prompt", True))
        self._include_execution_step = bool(fastwam_cfg.get("include_execution_step", False))
        self._execution_step = int(fastwam_cfg.get("execution_step", 32))
        self._camera_order = list(fastwam_cfg.get("camera_order", ["side_1", "side_2", "wrist"]))
        self._image_keys_from_config = "image_keys" in fastwam_cfg
        self._state_keys_from_config = "state_keys" in fastwam_cfg
        self._action_dim_from_config = "action_dim" in fastwam_cfg
        self._image_keys = list(fastwam_cfg.get("image_keys", self._camera_order))
        self._state_keys = list(fastwam_cfg.get("state_keys", ["ee_pose", "gripper_state"]))
        self._state_key_sources = dict(fastwam_cfg.get("state_key_sources", {}))
        self._image_key_prefix = str(fastwam_cfg.get("image_key_prefix", "observation"))
        self._state_key_prefix = str(fastwam_cfg.get("state_key_prefix", "observation/state"))
        self._image_size = tuple(fastwam_cfg.get("image_size", [224, 224]))
        self._action_dim = int(fastwam_cfg.get("action_dim", 8))
        self._connect_timeout_s = float(fastwam_cfg.get("connect_timeout_s", 5.0))
        self._image_preprocessor = VideoTransformPreprocessor(
            image_size=self._image_size,
            config_path=resolve_optional_path(fastwam_cfg.get("video_transform_config_path"), config_base_dir_path),
            display_preprocessed_image=bool(fastwam_cfg.get("display_preprocessed_image", False)),
            display_window_name=str(fastwam_cfg.get("display_window_name", "FastWAM Input Preview")),
            section_name="fastwam",
        )

        self._enable_tunnel = bool(tunnel_cfg.get("enable", True))
        self._tunnel_target = str(tunnel_cfg.get("ssh_target", "a100-035"))
        self._tunnel_local_port = int(tunnel_cfg.get("local_port", self._port))
        self._tunnel_remote_host = str(tunnel_cfg.get("remote_host", "127.0.0.1"))
        self._tunnel_remote_port = int(tunnel_cfg.get("remote_port", 8000))
        self._tunnel_startup_timeout_s = float(tunnel_cfg.get("startup_timeout_s", 20.0))

        self._auto_start_remote_server = bool(remote_server_cfg.get("auto_start", False))
        self._remote_server_target = str(remote_server_cfg.get("ssh_target", self._tunnel_target))
        self._remote_server_port = int(remote_server_cfg.get("port", self._tunnel_remote_port))
        self._remote_server_workdir = str(remote_server_cfg.get("workdir", "/data/FastWAM"))
        self._remote_server_python = str(remote_server_cfg.get("python_bin", "python"))
        self._remote_task = str(remote_server_cfg.get("task", "wipe_board_uncond_3cam224_1e-4"))
        self._remote_checkpoint_path = remote_server_cfg.get("checkpoint_path", remote_server_cfg.get("ckpt"))
        self._remote_dataset_stats = remote_server_cfg.get("dataset_stats")
        self._remote_default_prompt = remote_server_cfg.get("default_prompt")
        self._remote_device = str(remote_server_cfg.get("device", "cuda"))
        self._remote_mixed_precision = str(remote_server_cfg.get("mixed_precision", "bf16"))
        self._remote_action_horizon = remote_server_cfg.get("action_horizon")
        self._remote_num_inference_steps = int(remote_server_cfg.get("num_inference_steps", 10))
        self._remote_sigma_shift = remote_server_cfg.get("sigma_shift")
        self._remote_seed = remote_server_cfg.get("seed")
        self._remote_rand_device = str(remote_server_cfg.get("rand_device", "cpu"))
        self._remote_tiled = bool(remote_server_cfg.get("tiled", False))
        self._remote_load_text_encoder = bool(remote_server_cfg.get("load_text_encoder", False))
        self._remote_return_normalized_actions = bool(remote_server_cfg.get("return_normalized_actions", False))
        self._remote_log_file = str(remote_server_cfg.get("log_file", "/tmp/fastwam_policy_8000.log"))
        self._remote_startup_timeout_s = float(remote_server_cfg.get("startup_timeout_s", 240.0))
        self._reuse_existing_remote_server = bool(remote_server_cfg.get("reuse_existing", True))

        self._policy = None
        self._own_tunnel = False
        self._server_metadata: dict[str, Any] = {}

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

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def server_metadata(self) -> dict[str, Any]:
        return dict(self._server_metadata)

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
        pattern = "scripts/serve_policy.py"
        port_arg = f"--port {self._remote_server_port}"
        port_arg_equals = f"--port={self._remote_server_port}"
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
            if not line or "pgrep -af" in line:
                continue
            if pattern in line and (port_arg in line or port_arg_equals in line):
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
                print("FastWAM remote server is ready")
                return True
            time.sleep(2.0)
        return False

    def _build_remote_server_command(self) -> str:
        if not self._remote_checkpoint_path:
            raise ValueError("remote_server.checkpoint_path is required when remote_server.auto_start=true")

        args = [
            self._remote_server_python,
            "scripts/serve_policy.py",
            "--task",
            self._remote_task,
            "--ckpt",
            str(self._remote_checkpoint_path),
            "--host",
            "0.0.0.0",
            "--port",
            str(self._remote_server_port),
            "--device",
            self._remote_device,
            "--mixed-precision",
            self._remote_mixed_precision,
            "--num-inference-steps",
            str(self._remote_num_inference_steps),
            "--rand-device",
            self._remote_rand_device,
        ]
        if self._remote_dataset_stats not in (None, ""):
            args.extend(["--dataset-stats", str(self._remote_dataset_stats)])
        if self._remote_default_prompt not in (None, ""):
            args.extend(["--default-prompt", str(self._remote_default_prompt)])
        if self._remote_action_horizon not in (None, ""):
            args.extend(["--action-horizon", str(self._remote_action_horizon)])
        if self._remote_sigma_shift not in (None, ""):
            args.extend(["--sigma-shift", str(self._remote_sigma_shift)])
        if self._remote_seed not in (None, ""):
            args.extend(["--seed", str(self._remote_seed)])
        if self._remote_tiled:
            args.append("--tiled")
        if self._remote_load_text_encoder:
            args.append("--load-text-encoder")
        if self._remote_return_normalized_actions:
            args.append("--return-normalized-actions")

        command = " ".join(shlex.quote(arg) for arg in args)
        return (
            f"cd {shlex.quote(self._remote_server_workdir)} && "
            f"mkdir -p {shlex.quote(str(Path(self._remote_log_file).parent))} && "
            f"nohup {command} >{shlex.quote(self._remote_log_file)} 2>&1 < /dev/null &"
        )

    def _ensure_remote_server(self) -> None:
        if self._reuse_existing_remote_server:
            if self._remote_server_ready():
                print(
                    f"FastWAM remote server already ready on "
                    f"{self._remote_server_target}:127.0.0.1:{self._remote_server_port}"
                )
                return
            if self._remote_server_process_running():
                if self._wait_for_remote_server_ready(
                    self._remote_startup_timeout_s,
                    reason="FastWAM remote server process already exists; waiting for websocket readiness...",
                ):
                    return
                log_tail = self._tail_remote_log()
                raise TimeoutError(
                    "Timed out waiting for existing remote FastWAM server process to become ready.\n"
                    f"Remote log tail ({self._remote_log_file}):\n{log_tail}"
                )
            if self._remote_port_open(self._remote_server_target, self._remote_server_port):
                log_tail = self._tail_remote_log()
                raise RuntimeError(
                    f"Remote port {self._remote_server_port} on {self._remote_server_target} is already in use, "
                    "but no ready FastWAM websocket server responded.\n"
                    f"Remote log tail ({self._remote_log_file}):\n{log_tail}"
                )

        remote_cmd = self._build_remote_server_command()
        print(
            f"Starting FastWAM remote server on {self._remote_server_target} "
            f"(port {self._remote_server_port})"
        )
        self._run_remote_command(self._remote_server_target, "bash", "-lc", remote_cmd, check=True)

        if self._wait_for_remote_server_ready(
            self._remote_startup_timeout_s,
            reason="Waiting for FastWAM remote server websocket endpoint to become ready...",
        ):
            return
        log_tail = self._tail_remote_log()
        raise TimeoutError(
            f"Timed out waiting for remote FastWAM server on "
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
                "but it is not serving the expected FastWAM websocket endpoint."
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
            raise RuntimeError(f"FastWAM websocket endpoint is not ready at ws://{self._host}:{self._port}")

        try:
            self._policy = self._websocket_policy_cls(
                host=self._host,
                port=self._port,
                api_key=self._api_key,
                open_timeout=self._connect_timeout_s,
                ping_interval=None,
                ping_timeout=None,
            )
            self._server_metadata = dict(self._policy.get_server_metadata())
            self._apply_server_metadata(self._server_metadata)
            print(f"Connected to FastWAM server: {self._server_metadata}")
        except Exception as exc:
            raise RuntimeError(f"Failed to connect to FastWAM server at ws://{self._host}:{self._port}") from exc

    def _apply_server_metadata(self, metadata: dict[str, Any]) -> None:
        if not self._image_keys_from_config and isinstance(metadata.get("image_keys"), list):
            self._image_keys = [str(x) for x in metadata["image_keys"]]
        if not self._state_keys_from_config and isinstance(metadata.get("state_keys"), list):
            self._state_keys = [str(x) for x in metadata["state_keys"]]
        if not self._action_dim_from_config and metadata.get("action_dim") is not None:
            self._action_dim = int(metadata["action_dim"])

        if len(self._camera_order) != len(self._image_keys):
            raise ValueError(
                "fastwam.camera_order and FastWAM image_keys must have the same length: "
                f"camera_order={self._camera_order}, image_keys={self._image_keys}"
            )

    def reset(self) -> None:
        if self._policy is not None:
            self._policy.reset()

    @staticmethod
    def _state_value(
        source: str,
        *,
        q: np.ndarray,
        ee_pose: np.ndarray,
        gripper_state: np.ndarray,
    ) -> np.ndarray:
        source = source.strip()
        if source in {"ee_pose", "pose", "cartesian_pose"}:
            return np.asarray(ee_pose, dtype=np.float32).reshape(7)
        if source in {"gripper_state", "gripper"}:
            return np.asarray(gripper_state, dtype=np.float32).reshape(1)
        if source in {"q", "joint_positions", "joint_position"}:
            return np.asarray(q, dtype=np.float32).reshape(7)
        if source in {"q_gripper", "joint_positions_gripper"}:
            return np.concatenate(
                [
                    np.asarray(q, dtype=np.float32).reshape(7),
                    np.asarray(gripper_state, dtype=np.float32).reshape(1),
                ],
                axis=0,
            )
        if source in {"ee_pose_gripper", "pose_gripper"}:
            return np.concatenate(
                [
                    np.asarray(ee_pose, dtype=np.float32).reshape(7),
                    np.asarray(gripper_state, dtype=np.float32).reshape(1),
                ],
                axis=0,
            )
        raise KeyError(f"Unsupported FastWAM state source {source!r}")

    def prepare_observation(
        self,
        *,
        q: np.ndarray,
        ee_pose: np.ndarray,
        gripper_state: np.ndarray,
        images: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        height, width = self._image_size
        payload: dict[str, Any] = {}
        display_items: list[tuple[str, np.ndarray]] = []

        for cam_name, image_key in zip(self._camera_order, self._image_keys, strict=True):
            if cam_name in images:
                img = images[cam_name]
            else:
                print(f"Warning: Camera '{cam_name}' not found, using black image")
                img = np.zeros((height, width, 3), dtype=np.uint8)

            img = self._image_preprocessor.process_image(img, cam_name)
            payload[f"{self._image_key_prefix}/{image_key}"] = img
            display_items.append((image_key, img))

        self._image_preprocessor.show_images(display_items)

        for state_key in self._state_keys:
            source = str(self._state_key_sources.get(state_key, state_key))
            value = self._state_value(source, q=q, ee_pose=ee_pose, gripper_state=gripper_state)
            payload[f"{self._state_key_prefix}/{state_key}"] = value.astype(np.float32, copy=False)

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
            raise ValueError(f"Expected FastWAM action dim >= {self._action_dim}, got {actions.shape}")
        if actions.shape[1] > self._action_dim:
            actions = actions[:, : self._action_dim]
        return actions

    def infer(self, obs: dict[str, Any]) -> np.ndarray:
        if self._policy is None:
            raise RuntimeError("FastWAM policy client is not connected")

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

        print("FastWAM policy closed")
