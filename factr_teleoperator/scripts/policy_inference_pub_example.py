#!/usr/bin/env python3
"""Minimal policy publisher example for inference target_q."""

import time

import zmq

from proto import teleop_pb2
import copy
import numpy as np


class PolicyInferencePublisher:
    def __init__(self, bind_ip="*", port=5561):
        self._ctx = zmq.Context()
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.setsockopt(zmq.CONFLATE, 1)
        self._addr = f"tcp://{bind_ip}:{port}"
        self._pub.bind(self._addr)

    def send_command(self, target_q):
        cmd = teleop_pb2.LeaderCommand()
        cmd.joint_positions.extend(target_q)
        cmd.timestamp_us = int(time.time() * 1e6)
        cmd.control_mode = teleop_pb2.LeaderCommand.MODE_INFERENCE
        self._pub.send(cmd.SerializeToString(), flags=zmq.NOBLOCK)

    def close(self):
        self._pub.close()
        self._ctx.term()


def main():
    bind_ip = "*"
    port = 5561
    hz = 100.0
    period = 1.0 / hz
    target_q_origin = [0.2, -0.7854, 0.0, -2.356, 0.0, 1.5708, 0.7854]

    publisher = PolicyInferencePublisher(bind_ip=bind_ip, port=port)
    print(f"[PolicyPub] LeaderCommand PUB bound to {publisher._addr}")
    print(f"[PolicyPub] hz={hz:.1f}, control_mode=MODE_INFERENCE")
    # Give subscribers a brief time window to connect.
    time.sleep(0.2)

    try:
        i = 0
        while True:
            t_loop = time.monotonic()
            target_q = target_q_origin.copy()
            target_q[3] += 0.3 * np.sin(i/100)
            i = i +1
            publisher.send_command(target_q)

            dt = time.monotonic() - t_loop
            if dt < period:
                time.sleep(period - dt)
    except KeyboardInterrupt:
        print("\n[PolicyPub] stopped")
    finally:
        publisher.close()


if __name__ == "__main__":
    main()