# =============================================================================
# controller.py  —  PD steering controller
# =============================================================================
import time

import numpy as np

from config import KP, KD, BASE_SPEED, MIN_SPEED, MAX_SPEED, K_SPEED


class PDController:
    """Proportional-Derivative controller that converts a lateral pixel error
    into differential wheel speeds.

    error > 0  →  car is to the right of the lane centre  →  steer left
    error < 0  →  car is to the left                      →  steer right
    """

    def __init__(self):
        self.prev_error: float = 0.0
        self.prev_time: float  = time.time()
        self.lost_frames: int  = 0          # consecutive frames with no lane

    # ------------------------------------------------------------------
    def compute(self, error) -> tuple[float, float]:
        """Return (left_speed, right_speed) as percentages [0, 100].

        Pass *error=None* when no lane is detected; the car will gradually
        slow down and hold the last steering direction.
        """
        now = time.time()
        dt  = now - self.prev_time
        if dt <= 0:
            dt = 1e-3

        if error is None:
            # No lane visible: hold last correction, reduce speed
            self.lost_frames += 1
            error = self.prev_error * 0.8   # decay toward straight
        else:
            self.lost_frames = 0

        # PD terms
        derivative = (error - self.prev_error) / dt
        correction = KP * error + KD * derivative

        # Speed: slow down proportionally to the magnitude of the turn
        speed = BASE_SPEED - K_SPEED * abs(error)
        speed = float(np.clip(speed, MIN_SPEED, MAX_SPEED))

        # If the lane has been lost for many frames, come to a stop
        if self.lost_frames > 30:
            speed = 0.0

        left  = float(np.clip(speed + correction, -MAX_SPEED, MAX_SPEED))
        right = float(np.clip(speed - correction, -MAX_SPEED, MAX_SPEED))

        self.prev_error = error
        self.prev_time  = now

        return left, right

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Reset internal state (e.g. after a pause)."""
        self.prev_error = 0.0
        self.prev_time  = time.time()
        self.lost_frames = 0
