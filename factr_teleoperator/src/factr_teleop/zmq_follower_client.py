"""
zmq_follower_client.py

Handles ZMQ communication between FACTR Leader and Franka Follower.
Implements the "PUB bind, SUB connect" pattern.

Channels:
1. LeaderCommand (PUB bind): Desired joint positions for Franka.
2. LeaderState (PUB bind): Full leader state for recording.
3. FollowerState (SUB connect): Feedback from Franka (tau_ext, q, dq, pose).
4. GripperAction (REQ connect): OPEN/CLOSE service call to franka_gripper_server (REP).
"""

import threading
import time
import logging
import numpy as np
import zmq

# Protobuf generated from teleop.proto
from factr_teleop.proto import teleop_pb2

logger = logging.getLogger(__name__)


class ZMQFollowerStateClient:
    """Read-only Franka feedback client for inference-side use.

    Subscribes to follower state and sends gripper REQ commands without binding
    any of the teleop publisher ports owned by `pixi run real`.
    """

    def __init__(
        self,
        franka_ip="172.16.0.1",
        state_port=5556,
        gripper_port=5558,
    ):
        self._ctx = zmq.Context()

        self._franka_ip = franka_ip
        self._gripper_port = gripper_port
        self._gripper_req = self._ctx.socket(zmq.REQ)
        gripper_addr = f"tcp://{franka_ip}:{gripper_port}"
        self._gripper_req.connect(gripper_addr)
        logger.info(f"[ZMQ] GripperAction REQ connected to {gripper_addr}")

        self._follower_sub = self._ctx.socket(zmq.SUB)
        self._follower_sub.setsockopt(zmq.CONFLATE, 1)
        follower_addr = f"tcp://{franka_ip}:{state_port}"
        self._follower_sub.connect(follower_addr)
        self._follower_sub.setsockopt(zmq.SUBSCRIBE, b"")
        logger.info(f"[ZMQ] FollowerState SUB connected to {follower_addr}")

        self._lock = threading.Lock()
        self._latest_follower_state = None
        self._last_recv_time = None

        self._running = True
        self._sub_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._sub_thread.start()

    def _receive_loop(self):
        while self._running:
            try:
                msg = self._follower_sub.recv(flags=zmq.NOBLOCK)
                proto_state = teleop_pb2.FollowerState()
                if proto_state.ParseFromString(msg):
                    with self._lock:
                        self._latest_follower_state = proto_state
                        self._last_recv_time = time.monotonic()
            except zmq.Again:
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"[ZMQ] FollowerState sub error: {e}")

    def send_gripper_action(self, open: bool, timeout_ms: int = 5000):
        proto_action = teleop_pb2.GripperAction()
        proto_action.command = (
            teleop_pb2.GripperAction.OPEN if open else teleop_pb2.GripperAction.CLOSE
        )
        proto_action.timestamp_us = int(time.time() * 1e6)
        try:
            self._gripper_req.send(proto_action.SerializeToString())
            if self._gripper_req.poll(timeout_ms, zmq.POLLIN):
                raw = self._gripper_req.recv()
                state = teleop_pb2.GripperState()
                if state.ParseFromString(raw):
                    return state
            else:
                logger.warning("[ZMQ] GripperAction: no reply within timeout")
                self._gripper_req.setsockopt(zmq.LINGER, 0)
                self._gripper_req.close()
                self._gripper_req = self._ctx.socket(zmq.REQ)
                self._gripper_req.connect(
                    f"tcp://{self._franka_ip}:{self._gripper_port}"
                )
        except Exception as e:
            logger.error(f"[ZMQ] GripperAction send error: {e}")
        return None

    def get_follower_tau_ext(self):
        with self._lock:
            if self._latest_follower_state is None:
                return np.zeros(7)
            return np.array(self._latest_follower_state.tau_ext)

    def get_follower_state(self):
        with self._lock:
            return self._latest_follower_state

    def is_connected(self, timeout: float = 1.0) -> bool:
        with self._lock:
            if self._last_recv_time is None:
                return False
            return (time.monotonic() - self._last_recv_time) < timeout

    def stop(self):
        self._running = False
        self._sub_thread.join()
        self._gripper_req.close()
        self._follower_sub.close()
        self._ctx.term()


class ZMQFollowerClient:
    def __init__(
        self,
        factr_ip="*",
        franka_ip="172.16.0.1",
        cmd_port=5555,
        state_port=5556,
        log_port=5557,
        gripper_port=5558,
        relay_port=5560,
        inference_ip="127.0.0.1",
        inference_sub_port=None,
    ):
        self._ctx = zmq.Context()
        self._cmd_pub = None
        self._state_pub = None
        self._relay_pub = None

        # 1. leader_cmd_pub (PUB bind)
        if cmd_port is not None:
            self._cmd_pub = self._ctx.socket(zmq.PUB)
            self._cmd_pub.setsockopt(zmq.CONFLATE, 1)
            cmd_addr = f"tcp://{factr_ip}:{cmd_port}"
            self._cmd_pub.bind(cmd_addr)
            logger.info(f"[ZMQ] LeaderCommand PUB bound to {cmd_addr}")

        # 2. leader_state_pub (PUB bind) - for recording
        if log_port is not None:
            self._state_pub = self._ctx.socket(zmq.PUB)
            self._state_pub.setsockopt(zmq.CONFLATE, 1)
            log_addr = f"tcp://{factr_ip}:{log_port}"
            self._state_pub.bind(log_addr)
            logger.info(f"[ZMQ] LeaderState PUB bound to {log_addr}")

        # 3. relay_pub (PUB bind) - aligned TeleopFrame for data collection
        if relay_port is not None:
            self._relay_pub = self._ctx.socket(zmq.PUB)
            self._relay_pub.setsockopt(zmq.CONFLATE, 0)  # keep every frame
            relay_addr = f"tcp://{factr_ip}:{relay_port}"
            self._relay_pub.bind(relay_addr)
            logger.info(f"[ZMQ] TeleopFrame relay PUB bound to {relay_addr}")

        # 3. gripper_req (REQ connect) -> franka_gripper_server REP
        #    Sends GripperAction (OPEN/CLOSE), blocks until GripperState reply.
        self._franka_ip = franka_ip
        self._gripper_port = gripper_port
        self._gripper_req = self._ctx.socket(zmq.REQ)
        gripper_addr = f"tcp://{franka_ip}:{gripper_port}"
        self._gripper_req.connect(gripper_addr)
        logger.info(f"[ZMQ] GripperAction REQ connected to {gripper_addr}")

        # 4. follower_state_sub (SUB connect)
        self._follower_sub = self._ctx.socket(zmq.SUB)
        self._follower_sub.setsockopt(zmq.CONFLATE, 1)
        follower_addr = f"tcp://{franka_ip}:{state_port}"
        self._follower_sub.connect(follower_addr)
        self._follower_sub.setsockopt(zmq.SUBSCRIBE, b"")
        logger.info(f"[ZMQ] FollowerState SUB connected to {follower_addr}")

        # Shared data
        self._lock = threading.Lock()
        self._latest_follower_state = None
        self._last_recv_time = None   # wall-clock time of last received message
        self._latest_inference_command = None
        self._last_inference_recv_time = None
        self._inference_sub = None

        self._running = True
        self._sub_thread = threading.Thread(target=self._receive_loop, daemon=True)
        self._sub_thread.start()

        self._inference_thread = None
        if inference_sub_port is not None:
            self._inference_sub = self._ctx.socket(zmq.SUB)
            self._inference_sub.setsockopt(zmq.CONFLATE, 1)
            inference_addr = f"tcp://{inference_ip}:{inference_sub_port}"
            self._inference_sub.connect(inference_addr)
            self._inference_sub.setsockopt(zmq.SUBSCRIBE, b"")
            logger.info(f"[ZMQ] InferenceCommand SUB connected to {inference_addr}")
            self._inference_thread = threading.Thread(
                target=self._receive_inference_loop,
                daemon=True,
            )
            self._inference_thread.start()

    def _receive_loop(self):
        while self._running:
            try:
                msg = self._follower_sub.recv(flags=zmq.NOBLOCK)
                proto_state = teleop_pb2.FollowerState()
                if proto_state.ParseFromString(msg):
                    with self._lock:
                        self._latest_follower_state = proto_state
                        self._last_recv_time = time.monotonic()
            except zmq.Again:
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"[ZMQ] Sub error: {e}")

    def _receive_inference_loop(self):
        while self._running:
            try:
                msg = self._inference_sub.recv(flags=zmq.NOBLOCK)
                proto_cmd = teleop_pb2.LeaderCommand()
                if proto_cmd.ParseFromString(msg):
                    if proto_cmd.joint_positions and len(proto_cmd.joint_positions) == 7:
                        with self._lock:
                            self._latest_inference_command = np.array(
                                proto_cmd.joint_positions, dtype=float
                            )
                            self._last_inference_recv_time = time.monotonic()
            except zmq.Again:
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"[ZMQ] Inference sub error: {e}")

    def send_command(self, q_target, control_mode=None):
        if self._cmd_pub is None:
            logger.warning("[ZMQ] LeaderCommand PUB is disabled; command not sent")
            return
        proto_cmd = teleop_pb2.LeaderCommand()
        proto_cmd.joint_positions.extend(q_target)
        proto_cmd.timestamp_us = int(time.time() * 1e6)
        if control_mode is None:
            control_mode = teleop_pb2.LeaderCommand.MODE_TELEOP
        proto_cmd.control_mode = control_mode
        try:
            self._cmd_pub.send(proto_cmd.SerializeToString(), flags=zmq.NOBLOCK)
        except Exception as e:
            logger.error(f"[ZMQ] Cmd send error: {e}")

    def send_leader_state(self, q, dq, tau):
        if self._state_pub is None:
            logger.warning("[ZMQ] LeaderState PUB is disabled; state not sent")
            return
        proto_state = teleop_pb2.LeaderState()
        proto_state.joint_positions.extend(q)
        proto_state.joint_velocities.extend(dq)
        proto_state.joint_torques.extend(tau)
        proto_state.timestamp_us = int(time.time() * 1e6)
        try:
            self._state_pub.send(proto_state.SerializeToString(), flags=zmq.NOBLOCK)
        except Exception as e:
            logger.error(f"[ZMQ] LeaderState send error: {e}")

    def send_teleop_frame(
        self,
        q_cmd,
        q_leader,
        dq_leader,
        tau_leader,
        follower_state,         # teleop_pb2.FollowerState or None
        gripper_action: int = 0,
        active_mode: int = 0,
    ):
        """Pack one aligned control tick into a TeleopFrame and publish on relay_pub.

        Args:
            q_cmd:          7-element array — joint position command sent to Franka.
            q_leader:       7-element array — leader measured joint positions [rad].
            dq_leader:      7-element array — leader measured joint velocities [rad/s].
            tau_leader:     7-element array — leader applied torques [N·m].
            follower_state: latest teleop_pb2.FollowerState snapshot (may be None).
            gripper_action: 0=none, 1=OPEN fired, 2=CLOSE fired this tick.
            active_mode:    0=unknown, 1=teleop, 2=inference/follow_external.
        """
        if self._relay_pub is None:
            logger.warning("[ZMQ] TeleopFrame relay PUB is disabled; frame not sent")
            return
        frame = teleop_pb2.TeleopFrame()
        frame.cmd_joint_positions.extend(q_cmd)
        frame.leader_joint_positions.extend(q_leader)
        frame.leader_joint_velocities.extend(dq_leader)
        frame.leader_joint_torques.extend(tau_leader)
        if follower_state is not None:
            frame.follower_joint_positions.extend(follower_state.joint_positions)
            frame.follower_joint_velocities.extend(follower_state.joint_velocities)
            frame.follower_tau_ext.extend(follower_state.tau_ext)
            frame.follower_ee_pose.extend(follower_state.ee_pose)
        frame.gripper_action = gripper_action
        frame.timestamp_us = int(time.time() * 1e6)
        frame.active_mode = int(active_mode)
        try:
            self._relay_pub.send(frame.SerializeToString(), flags=zmq.NOBLOCK)
        except Exception as e:
            logger.error(f"[ZMQ] TeleopFrame relay send error: {e}")

    def send_gripper_action(self, open: bool, timeout_ms: int = 5000):
        """Send an OPEN or CLOSE service request to franka_gripper_server.

        Blocks until the server replies with a GripperState (move complete),
        or until timeout_ms elapses.

        Args:
            open:       True → OPEN, False → CLOSE.
            timeout_ms: How long to wait for the reply [ms] (default 5 s).

        Returns:
            teleop_pb2.GripperState on success, None on timeout/error.
        """
        proto_action = teleop_pb2.GripperAction()
        proto_action.command = (
            teleop_pb2.GripperAction.OPEN if open else teleop_pb2.GripperAction.CLOSE
        )
        proto_action.timestamp_us = int(time.time() * 1e6)
        try:
            self._gripper_req.send(proto_action.SerializeToString())
            # Poll for reply so we respect the timeout
            if self._gripper_req.poll(timeout_ms, zmq.POLLIN):
                raw = self._gripper_req.recv()
                state = teleop_pb2.GripperState()
                if state.ParseFromString(raw):
                    return state
            else:
                logger.warning("[ZMQ] GripperAction: no reply within timeout")
                # REQ socket is now stuck in SEND state; reset it
                self._gripper_req.setsockopt(zmq.LINGER, 0)
                self._gripper_req.close()
                self._gripper_req = self._ctx.socket(zmq.REQ)
                self._gripper_req.connect(
                    f"tcp://{self._franka_ip}:{self._gripper_port}"
                )
        except Exception as e:
            logger.error(f"[ZMQ] GripperAction send error: {e}")
        return None

    def get_follower_tau_ext(self):
        with self._lock:
            if self._latest_follower_state is None:
                return np.zeros(7)
            return np.array(self._latest_follower_state.tau_ext)

    def get_follower_state(self):
        with self._lock:
            return self._latest_follower_state

    def get_inference_command(self, timeout_s: float = 0.2):
        with self._lock:
            if (
                self._latest_inference_command is None
                or self._last_inference_recv_time is None
            ):
                return None
            age = time.monotonic() - self._last_inference_recv_time
            if age > timeout_s:
                return None
            return self._latest_inference_command.copy()

    def get_inference_age(self):
        with self._lock:
            if self._last_inference_recv_time is None:
                return None
            return time.monotonic() - self._last_inference_recv_time

    def is_connected(self, timeout: float = 1.0) -> bool:
        """Returns True if a FollowerState message was received within `timeout` seconds."""
        with self._lock:
            if self._last_recv_time is None:
                return False
            return (time.monotonic() - self._last_recv_time) < timeout

    def stop(self):
        self._running = False
        self._sub_thread.join()
        if self._inference_thread is not None:
            self._inference_thread.join()
        if self._cmd_pub is not None:
            self._cmd_pub.close()
        if self._state_pub is not None:
            self._state_pub.close()
        if self._relay_pub is not None:
            self._relay_pub.close()
        self._gripper_req.close()
        self._follower_sub.close()
        if self._inference_sub is not None:
            self._inference_sub.close()
        self._ctx.term()
