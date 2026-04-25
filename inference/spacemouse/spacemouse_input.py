from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from inference.spacemouse import pyspacemouse


@dataclass
class SpaceMouseSample:
    motion: np.ndarray
    buttons: list[int]


class SpaceMouseInput:
    def __init__(self, poll_hz: float = 100.0):
        self.poll_hz = float(poll_hz)
        self.poll_period = 1.0 / self.poll_hz if self.poll_hz > 0 else 0.01
        self._lock = threading.Lock()
        self._motion = np.zeros(6, dtype=np.float32)
        self._buttons = [0, 0]
        self._running = False

        pyspacemouse.open()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            motion = np.zeros(6, dtype=np.float32)
            buttons = [0, 0]
            try:
                states = pyspacemouse.read_all()
                if states:
                    state = states[0]
                    if state is not None:
                        motion = np.array(
                            [-state.y, state.x, state.z, -state.roll, -state.pitch, -state.yaw],
                            dtype=np.float32,
                        )
                        buttons = list(state.buttons)
            except Exception as exc:  # pragma: no cover
                print(f'SpaceMouse read failed: {exc}')

            with self._lock:
                self._motion = motion
                self._buttons = buttons
            time.sleep(self.poll_period)

    def get_sample(self) -> SpaceMouseSample:
        with self._lock:
            return SpaceMouseSample(motion=self._motion.copy(), buttons=list(self._buttons))

    def close(self) -> None:
        self._running = False
        if hasattr(self, '_thread') and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            pyspacemouse.close()
        except Exception:
            pass
