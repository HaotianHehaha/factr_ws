"""
factr_teleop_franka_real.py

Concrete implementation of FACTRTeleop for the real Franka FR3 robot.
Uses ZMQ and Protobuf for communication.

Follows the abstract interface of FACTRTeleop.
"""

import logging
import select
import sys
import termios
import threading
import time

import numpy as np
from factr_teleop.factr_teleop import FACTRTeleop
from factr_teleop.dynamixel.driver import CURRENT_CONTROL_MODE, POSITION_CONTROL_MODE
from factr_teleop.zmq_follower_client import ZMQFollowerClient

logger = logging.getLogger(__name__)

# How long without a FollowerState message before we declare franka_server dead
_DISCONNECT_TIMEOUT_S = 1.0
# Print applied torques at this interval (seconds)
_TORQUE_PRINT_INTERVAL_S = 1.0
_CMD_MODE_UNSPECIFIED = 0
_CMD_MODE_TELEOP = 1
_CMD_MODE_INFERENCE = 2


class FACTRTeleopFrankaReal(FACTRTeleop):
    def __init__(self, config_path: str, force_recalibrate: bool = False):
        self._force_recalibrate = force_recalibrate
        super().__init__(config_path)

        # Additional state for leader logging
        self.leader_arm_tau = np.zeros(7)
        self._first_cmd = True   # for one-shot startup print
        self._last_torque_print = 0.0  # wall-clock time of last torque print

        # Torque feedback scale: read from config (default 1.0 = unchanged)
        self.torque_feedback_scale = (
            self.config.get("controller", {})
                       .get("torque_feedback", {})
                       .get("scale", 1.0)
        )
        print(f"[FrankaReal] torque_feedback_scale = {self.torque_feedback_scale:.3f}")

    def _get_dynamixel_offsets(self, verbose=True):
        """
        Load joint offsets saved by `pixi run calibrate-real` from the yaml config.
        Falls back to live re-calibration if no saved offsets are found,
        or if force_recalibrate=True (used by test_06_calibration).

        Run `pixi run calibrate-real` once before running `pixi run real`.
        """
        stored = self.config.get("dynamixel", {}).get("joint_offsets", [])
        if stored and len(stored) == self.num_motors and not self._force_recalibrate:
            self.joint_offsets = np.array(stored, dtype=float)
            if verbose:
                print("[FrankaReal] Loaded saved calibration offsets from config:")
                print(f"             offsets (rad): {[f'{x:.4f}' for x in self.joint_offsets]}")
                print(f"             offsets (π/2): [{', '.join(f'{int(round(x/(np.pi/2)))}*π/2' for x in self.joint_offsets)}]")
            return

        # Live calibration — either no saved offsets or force_recalibrate=True.
        if self._force_recalibrate:
            print("[FrankaReal] force_recalibrate=True — running live calibration (ignoring yaml offsets).")
        else:
            print("[FrankaReal] ⚠  No saved offsets found — running live calibration.")
            print("              Tip: run `pixi run calibrate-real` once to save offsets to yaml.")
        super()._get_dynamixel_offsets(verbose=verbose)

    def set_up_communication(self):
        """
        Initializes ZMQ sockets and waits for the first follower state message.
        Requires franka_server to be running and publishing on state_port.
        """
        cfg = self.config.get("franka_real", {})
        franka_ip = cfg.get("franka_ip", "172.16.0.1")
        factr_ip = cfg.get("factr_ip", "*")
        cmd_port = cfg.get("cmd_port", 5555)
        state_port = cfg.get("state_port", 5556)
        log_port = cfg.get("log_port", 5557)
        gripper_port = cfg.get("gripper_port", 5558)
        inference_ip = cfg.get("inference_ip", "127.0.0.1")
        inference_sub_port = cfg.get("inference_sub_port")

        print(f"[FrankaReal] Connecting to franka_server at {franka_ip}:{state_port} ...")
        self._zmq_client = ZMQFollowerClient(
            factr_ip=factr_ip,
            franka_ip=franka_ip,
            cmd_port=cmd_port,
            state_port=state_port,
            log_port=log_port,
            gripper_port=gripper_port,
            inference_ip=inference_ip,
            inference_sub_port=inference_sub_port,
        )

        # Wait for the first state message to confirm connectivity
        print(f"[FrankaReal] Waiting for FollowerState (cmd PUB bound to *:{cmd_port}) ...")
        start_time = time.time()
        while self._zmq_client.get_follower_state() is None:
            if time.time() - start_time > 10.0:
                print("[FrankaReal] ✗ Timeout — no message after 10 s.")
                print(f"              Is `franka_server {franka_ip} ... {state_port}` running?")
                break
            time.sleep(0.1)

        state = self._zmq_client.get_follower_state()
        if state is not None:
            q   = np.round(list(state.joint_positions),  3)
            dq  = np.round(list(state.joint_velocities), 3)
            tau = np.round(list(state.tau_ext),          3)
            print("[FrankaReal] ✓ Follower state received — ZMQ communication OK")
            print(f"             q   (rad): {q}")
            print(f"             dq  (r/s): {dq}")
            print(f"             tau (Nm):  {tau}")
        else:
            print("[FrankaReal] ✗ No follower state received — franka_server may not be running")

    def get_leader_arm_external_joint_torque(self):
        """Returns the external joint torques measured by the Franka arm."""
        return self._zmq_client.get_follower_tau_ext()

    def _match_start_pos(self):
        """
        Waits for the leader arm to be physically aligned with the Franka home position
        (using the calibrated offsets saved by `pixi run calibrate-real`), then
        pre-seeds franka_server's EMA filter with the robot's actual joint positions
        for 500 ms to guarantee a smooth start without a cartesian_reflex.

        Move your leader arm until the per-joint-norm error drops below 0.8 rad (~46°).
        """
        target = self.initial_match_joint_pos[:self.num_arm_joints]

        print("\n[FrankaReal] ── Step: Match Start Position ──────────────────────────────")
        print(f"             Target (rad): {np.round(target, 3)}")
        print(f"             Target (deg): {np.round(np.degrees(target), 1)}")
        print("             Move the leader arm until the norm error drops below 0.8 rad\n")

        curr_pos, _, _, _ = self.get_leader_joint_states()
        while np.linalg.norm(curr_pos - target) > 0.9:
            per_joint_deg = np.round(np.degrees(curr_pos - target), 1)
            total_err = np.linalg.norm(curr_pos - target)
            print(f"  leader q (deg): {np.round(np.degrees(curr_pos), 1)}")
            print(f"  error   (deg):  {per_joint_deg}  |  norm: {total_err:.3f} rad  (need < 0.8)")
            curr_pos, _, _, _ = self.get_leader_joint_states()
            time.sleep(0.5)

        print("[FrankaReal] ✓ Start position matched.\n")

        # Pre-seed franka_server's EMA filter with the robot's actual position for 500 ms
        # so the first torque command has zero error and no cartesian_reflex fires.
        follower_state = self._zmq_client.get_follower_state()
        if follower_state is None:
            print("[FrankaReal] ✗ No follower state for pre-seeding — skipping warm-up.")
            return

        franka_q = np.array(follower_state.joint_positions)
        print(f"[FrankaReal] Pre-seeding franka_server EMA filter for 500 ms")
        print(f"             Franka q: {np.round(franka_q, 3)}")
        print(f"             Leader q: {np.round(curr_pos, 3)}")
        t_end = time.time() + 0.5
        while time.time() < t_end:
            self._zmq_client.send_command(
                franka_q,
                control_mode=_CMD_MODE_TELEOP,
            )
            time.sleep(0.001)
        print("[FrankaReal] ✓ Warm-up complete. Starting teleoperation.\n")

    def update_communication(
        self,
        leader_arm_pos,
        leader_gripper_pos,
        command_mode: int = _CMD_MODE_TELEOP,
        active_mode: int | None = None,
    ):
        """Sends leader joint positions to Franka and publishes full leader state."""
        if active_mode is None:
            active_mode = _CMD_MODE_TELEOP if command_mode == _CMD_MODE_TELEOP else command_mode

        # ── Disconnect detection ──────────────────────────────────────────────
        if not self._zmq_client.is_connected(timeout=_DISCONNECT_TIMEOUT_S):
            print(
                f"\n[FrankaReal] ✗ No FollowerState received for >{_DISCONNECT_TIMEOUT_S:.1f}s "
                f"— franka_server appears to have stopped. Shutting down."
            )
            self._running = False
            return

        if self._first_cmd:
            print(f"[FrankaReal] ✓ Teleoperation loop running at {1/self.dt:.0f} Hz")
            print(f"             Sending leader q → franka_server")
            print(f"             First cmd (rad): {np.round(leader_arm_pos, 3)}")
            print(f"             torque_feedback_scale: {self.torque_feedback_scale:.3f}")
            self._first_cmd = False

        # ── Periodic torque print ─────────────────────────────────────────────
        now = time.monotonic()
        if now - self._last_torque_print >= _TORQUE_PRINT_INTERVAL_S:
            tau = np.round(self.leader_arm_tau, 3)
            logger.debug(f"[FrankaReal] applied τ (Nm): {tau}")
            self._last_torque_print = now

        # 1. Send joint position command to Franka
        self._zmq_client.send_command(leader_arm_pos, control_mode=command_mode)

        # 2. Edge-triggered OPEN/CLOSE for franka_gripper_server.
        #    leader_gripper_pos is already offset-corrected by get_leader_joint_states():
        #      gripper_pos = (raw_pos - joint_offsets[-1]) * joint_signs[-1]
        #    So the neutral/open position is always 0.0 in this frame.
        #
        #    Fire OPEN  only if: last action was CLOSE
        #                    and current_pos > +threshold
        #                    (operator has released the trigger past neutral)
        #    Fire CLOSE only if: last action was OPEN
        #                    and current_pos < -threshold
        #                    (operator has squeezed the trigger past neutral)
        #    Otherwise: do nothing.
        gripper_zero = 0.0  # neutral in the offset-corrected frame

        # Dead-band on each side of neutral: 15 deg in radians
        _GRIPPER_THRESHOLD = np.deg2rad(15.0)  # 0.262 rad

        if not hasattr(self, "_last_gripper_action"):
            self._last_gripper_action = None  # None = no command sent yet

        current_pos = float(leader_gripper_pos)
        last = self._last_gripper_action

        fire_open  = (last != "open"  and (current_pos - gripper_zero) >  _GRIPPER_THRESHOLD)
        fire_close = (last != "close" and (gripper_zero - current_pos) >  _GRIPPER_THRESHOLD)

        gripper_action_code = 0  # 0=none, 1=OPEN fired, 2=CLOSE fired
        if fire_open or fire_close:
            import threading
            want_open = fire_open
            action_str = "OPEN" if want_open else "CLOSE"
            delta = current_pos - gripper_zero
            def _send():
                self._zmq_client.send_gripper_action(open=want_open)
            threading.Thread(target=_send, daemon=True).start()
            self._last_gripper_action = "open" if want_open else "close"
            gripper_action_code = 1 if want_open else 2
            logger.info(
                f"[Gripper] {action_str} triggered "
                f"(pos={current_pos:.3f}, zero={gripper_zero:.3f}, "
                f"delta={delta:+.3f}, threshold=±{_GRIPPER_THRESHOLD:.3f})"
            )

        # 3. Publish aligned TeleopFrame for data collection (port 5560)
        #    One timestamp covers q_cmd, leader state, forwarded follower state,
        #    and the gripper edge event — no offline alignment needed.
        q, dq, _, _ = self.get_leader_joint_states()
        follower_state = self._zmq_client.get_follower_state()
        self._zmq_client.send_teleop_frame(
            q_cmd=leader_arm_pos,
            q_leader=q,
            dq_leader=dq,
            tau_leader=self.leader_arm_tau,
            follower_state=follower_state,
            gripper_action=gripper_action_code,
            active_mode=active_mode,
        )

        # 4. Also publish LeaderState on port 5557 (legacy / other subscribers)
        self._zmq_client.send_leader_state(q, dq, self.leader_arm_tau)

    def set_leader_joint_torque(self, torque_arm, torque_gripper):
        """Override to scale feedback torque and capture values for logging.
        Gripper torque is forced to zero — the gripper servo is read-only for
        triggering OPEN/CLOSE; applying torque to it would move the servo away
        from the calibrated neutral and cause false threshold crossings."""
        scaled_arm = torque_arm * self.torque_feedback_scale
        ##
        scaled_arm[3] *= 0.5
        scaled_arm[1] *= 0.5
        # scaled_arm[0] *= 0.3
        ##
        self.leader_arm_tau = scaled_arm
        if getattr(self, "_log_next_teleop_torque", False):
            motor_torque = np.append(scaled_arm, 0.0) * self.joint_signs
            motor_current_ma = self.driver.torque_to_current_map * motor_torque
            logger.info(
                "[FrankaReal-HIL-DIAG] first teleop torque after switch | "
                f"controller_tau={np.round(torque_arm, 3)} | "
                f"scaled_tau={np.round(scaled_arm, 3)} | "
                f"motor_current_ma={np.round(motor_current_ma, 1)}"
            )
            self._log_next_teleop_torque = False
        super().set_leader_joint_torque(scaled_arm, 0.0)

    def friction_compensation(self, arm_joint_vel):
        """Disabled: friction compensation is not needed for real Franka."""
        return np.zeros(self.num_arm_joints)

    def get_leader_gripper_feedback(self):
        """No gripper feedback from Franka for now."""
        return 0.0

    def gripper_feedback(self, leader_gripper_pos, leader_gripper_vel, gripper_feedback):
        return 0.0

    def shut_down(self):
        super().shut_down()
        if hasattr(self, "_zmq_client"):
            self._zmq_client.stop()
            logger.info("[FrankaReal] ZMQ client stopped.")


class FACTRHILTeleopFrankaReal(FACTRTeleopFrankaReal):
    """Hardware-in-the-loop real teleop with runtime mode switching."""

    MODE_TELEOP = "teleop"
    MODE_FOLLOW_EXTERNAL = "follow_external"

    def __init__(self, config_path: str, force_recalibrate: bool = False):
        self._mode_lock = threading.Lock()
        self._active_mode = self.MODE_TELEOP
        self._pending_mode = None
        self._keyboard_stop = threading.Event()
        self._keyboard_thread = None
        self._stdin_fd = None
        self._stdin_old_attrs = None
        super().__init__(config_path=config_path, force_recalibrate=force_recalibrate)

        hil_cfg = self.config.get("hil_mode", {})
        initial_mode = hil_cfg.get("initial_mode", self.MODE_TELEOP)
        self._inference_timeout_s = float(hil_cfg.get("inference_timeout_s", 0.2))
        self._follow_max_step_rad = float(hil_cfg.get("follow_max_step_rad", 0.015))
        self._follow_ema_alpha = float(hil_cfg.get("follow_ema_alpha", 0.2))
        self._follow_filtered_goal = None
        self._last_inference_goal = None
        self._last_hil_diag_print = 0.0
        self._log_next_teleop_torque = False
        print("[FrankaReal-HIL] keyboard controls: t -> teleop, f -> follow_external")
        print(
            f"[FrankaReal-HIL] inference timeout: {self._inference_timeout_s:.3f}s "
            "(waiting for external LeaderCommand MODE_INFERENCE)"
        )
        print(
            f"[FrankaReal-HIL] follow smoothing: max_step={self._follow_max_step_rad:.4f} rad, "
            f"ema_alpha={self._follow_ema_alpha:.3f}"
        )
        self._start_keyboard_listener()
        self._switch_mode(initial_mode)

    def _start_keyboard_listener(self):
        if not sys.stdin.isatty():
            logger.warning("[FrankaReal-HIL] stdin is not a TTY; keyboard mode switching disabled.")
            return
        self._keyboard_thread = threading.Thread(
            target=self._keyboard_listener_loop,
            daemon=True,
        )
        self._keyboard_thread.start()

    def _keyboard_listener_loop(self):
        try:
            self._stdin_fd = sys.stdin.fileno()
            self._stdin_old_attrs = termios.tcgetattr(self._stdin_fd)
            tty_attrs = termios.tcgetattr(self._stdin_fd)
            tty_attrs[3] = tty_attrs[3] & ~(termios.ICANON | termios.ECHO)
            termios.tcsetattr(self._stdin_fd, termios.TCSANOW, tty_attrs)

            while not self._keyboard_stop.is_set():
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready:
                    continue
                key = sys.stdin.read(1).strip().lower()
                if key == "t":
                    with self._mode_lock:
                        self._pending_mode = self.MODE_TELEOP
                elif key == "f":
                    with self._mode_lock:
                        self._pending_mode = self.MODE_FOLLOW_EXTERNAL
        except Exception as exc:
            logger.warning(f"[FrankaReal-HIL] keyboard listener stopped: {exc}")
        finally:
            if self._stdin_fd is not None and self._stdin_old_attrs is not None:
                termios.tcsetattr(self._stdin_fd, termios.TCSANOW, self._stdin_old_attrs)

    def _process_pending_mode_switch(self):
        with self._mode_lock:
            requested = self._pending_mode
            self._pending_mode = None
        if requested is not None:
            self._switch_mode(requested)

    def _log_hil_joint_snapshot(
        self,
        label: str,
        raw_goal: np.ndarray | None = None,
        q_goal: np.ndarray | None = None,
        force: bool = False,
    ):
        now = time.monotonic()
        if not force and now - self._last_hil_diag_print < 1.0:
            return
        self._last_hil_diag_print = now

        raw = getattr(self, "_last_raw_joint_pos", None)
        unwrapped = getattr(self, "_last_raw_joint_pos_unwrapped", None)
        wrap_delta = getattr(self, "_last_raw_wrap_delta", None)

        parts = [f"[FrankaReal-HIL-DIAG] {label}"]
        if raw is not None:
            parts.append(f"raw={np.round(raw[:self.num_arm_joints], 3)}")
        if unwrapped is not None:
            q = (
                unwrapped[: self.num_arm_joints]
                - self.joint_offsets[: self.num_arm_joints]
            ) * self.joint_signs[: self.num_arm_joints]
            parts.append(f"q={np.round(q, 3)}")
        if wrap_delta is not None and np.max(np.abs(wrap_delta)) > 1e-4:
            parts.append(f"wrap_delta={np.round(wrap_delta[:self.num_arm_joints], 3)}")
        if raw_goal is not None:
            parts.append(f"raw_goal={np.round(raw_goal[:self.num_arm_joints], 3)}")
            if unwrapped is not None:
                parts.append(
                    "raw_goal_delta="
                    f"{np.round(raw_goal[:self.num_arm_joints] - unwrapped[:self.num_arm_joints], 3)}"
                )
        if q_goal is not None and unwrapped is not None:
            q = (
                unwrapped[: self.num_arm_joints]
                - self.joint_offsets[: self.num_arm_joints]
            ) * self.joint_signs[: self.num_arm_joints]
            parts.append(f"q_goal={np.round(q_goal[:self.num_arm_joints], 3)}")
            parts.append(f"q_goal_delta={np.round(q_goal[:self.num_arm_joints] - q, 3)}")

        logger.info(" | ".join(parts))

    def _switch_mode(self, mode: str):
        if mode not in (self.MODE_TELEOP, self.MODE_FOLLOW_EXTERNAL):
            logger.warning(f"[FrankaReal-HIL] unsupported mode: {mode}")
            return
        if mode == self._active_mode:
            return

        previous_mode = self._active_mode
        try:
            self.get_leader_joint_states()
            self._log_hil_joint_snapshot(
                f"before switch {previous_mode}->{mode}",
                force=True,
            )
        except Exception as exc:
            logger.warning(f"[FrankaReal-HIL] pre-switch diagnostic read failed: {exc}")

        target_driver_mode = (
            CURRENT_CONTROL_MODE
            if mode == self.MODE_TELEOP
            else POSITION_CONTROL_MODE
        )
        try:
            self.driver.set_torque_mode(False)
            self.driver.set_operating_mode(target_driver_mode)
            self.driver.verify_operating_mode(target_driver_mode)
            self.driver.set_torque_mode(True)
            if mode == self.MODE_TELEOP:
                self.driver.set_current([0.0] * self.num_motors)
                self._log_next_teleop_torque = True
        except Exception as exc:
            logger.error(f"[FrankaReal-HIL] failed to switch to {mode}: {exc}")
            self._running = False
            return

        self._active_mode = mode
        if mode != self.MODE_FOLLOW_EXTERNAL:
            self._follow_filtered_goal = None
            self._last_inference_goal = None
        logger.info(
            f"[FrankaReal-HIL] mode switched to {self._active_mode} "
            f"(driver mode={target_driver_mode})"
        )
        try:
            self.get_leader_joint_states()
            self._log_hil_joint_snapshot(
                f"after switch {previous_mode}->{mode}",
                force=True,
            )
        except Exception as exc:
            logger.warning(f"[FrankaReal-HIL] post-switch diagnostic read failed: {exc}")

    def _get_smoothed_follow_goal(self, raw_goal: np.ndarray) -> np.ndarray:
        if self._follow_filtered_goal is None:
            self._follow_filtered_goal = raw_goal.copy()
            return self._follow_filtered_goal

        delta = raw_goal - self._follow_filtered_goal
        delta = np.clip(
            delta,
            -self._follow_max_step_rad,
            self._follow_max_step_rad,
        )
        stepped_goal = self._follow_filtered_goal + delta
        self._follow_filtered_goal = (
            self._follow_ema_alpha * stepped_goal
            + (1.0 - self._follow_ema_alpha) * self._follow_filtered_goal
        )
        return self._follow_filtered_goal

    def _follow_external_step(self):

        leader_arm_pos, _, leader_gripper_pos, _ = self.get_leader_joint_states()
        follower_state = self._zmq_client.get_follower_state()

        inference_joint_pos = self._zmq_client.get_inference_command(
            timeout_s=self._inference_timeout_s
        )
        if inference_joint_pos is None:
            logger.debug(
                "[FrankaReal-HIL] no fresh inference command; using fallback follow goal"
            )
            # leader_joint_goal = (
            #     leader_arm_pos / self.joint_signs[: self.num_arm_joints]
            #     + self.joint_offsets[: self.num_arm_joints]
            # )
            # leader_joint_goal = self._last_inference_goal

            if self._last_inference_goal is None and follower_state is not None:
                follower_joint_pos = np.array(
                    follower_state.joint_positions[: self.num_arm_joints], dtype=float
                )
                leader_joint_goal = (
                    follower_joint_pos / self.joint_signs[: self.num_arm_joints]
                    + self.joint_offsets[: self.num_arm_joints]
                )
                q_goal = follower_joint_pos
                goal_source = "follower_state"

            elif self._last_inference_goal is None:
                leader_joint_goal = (
                    leader_arm_pos / self.joint_signs[: self.num_arm_joints]
                    + self.joint_offsets[: self.num_arm_joints]
                )
                q_goal = leader_arm_pos
                goal_source = "current_leader"

            else:
                leader_joint_goal = self._last_inference_goal
                q_goal = (
                    leader_joint_goal - self.joint_offsets[: self.num_arm_joints]
                ) * self.joint_signs[: self.num_arm_joints]
                goal_source = "last_inference"
                

        else:
            leader_joint_goal = (
                inference_joint_pos / self.joint_signs[: self.num_arm_joints]
                + self.joint_offsets[: self.num_arm_joints]
            )
            self._last_inference_goal = leader_joint_goal.copy()
            q_goal = inference_joint_pos
            goal_source = "inference"

        smoothed_goal = self._get_smoothed_follow_goal(leader_joint_goal)
        gripper_raw = leader_gripper_pos / self.joint_signs[-1] + self.joint_offsets[-1]
        full_goal = np.concatenate([smoothed_goal, [gripper_raw]])
        smoothed_q_goal = (
            smoothed_goal - self.joint_offsets[: self.num_arm_joints]
        ) * self.joint_signs[: self.num_arm_joints]
        self._log_hil_joint_snapshot(
            f"follow_external source={goal_source}",
            raw_goal=full_goal,
            q_goal=smoothed_q_goal,
        )
        self.driver.set_joints(full_goal)
        self.leader_arm_tau = np.zeros(self.num_arm_joints)

        self.update_communication(
            leader_arm_pos,
            leader_gripper_pos,
            command_mode=_CMD_MODE_UNSPECIFIED,
            active_mode=_CMD_MODE_INFERENCE,
        )


    def control_loop_callback(self):
        self._process_pending_mode_switch()
        if self._active_mode == self.MODE_FOLLOW_EXTERNAL:
            self._follow_external_step()
            return
        super().control_loop_callback()

    def shut_down(self):
        self._keyboard_stop.set()
        if self._keyboard_thread is not None:
            self._keyboard_thread.join(timeout=0.5)
        super().shut_down()
