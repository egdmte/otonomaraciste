# =============================================================================
# motor.py  —  Low-level H-bridge motor driver  (gpiozero — Pi 5 compatible)
# =============================================================================
try:
    from gpiozero import DigitalOutputDevice, PWMOutputDevice
    _HAS_GPIO = True
except ImportError:
    _HAS_GPIO = False
    print("[motor] gpiozero not found — running in simulation mode (no movement)")

    class DigitalOutputDevice:  # type: ignore[no-redef]
        def __init__(self, pin): pass
        def on(self):  pass
        def off(self): pass
        def close(self): pass

    class PWMOutputDevice:      # type: ignore[no-redef]
        def __init__(self, pin): self.value = 0.0
        def close(self): pass

from config import (
    RIGHT_IN1, RIGHT_IN2, LEFT_IN1, LEFT_IN2,
    LEFT_PWM_PIN, RIGHT_PWM_PIN,
    LEFT_TRIM, RIGHT_TRIM,
)


class MotorDriver:
    """Controls two DC motors through an H-bridge (e.g. L298N / L9110).

    Speed values are in the range [-100, 100]:
      positive -> forward, negative -> reverse, 0 -> coast.
    On non-Pi systems (no gpiozero) all calls are silent no-ops.
    """

    def __init__(self):
        if not _HAS_GPIO:
            return
        self._right_in1 = DigitalOutputDevice(RIGHT_IN1)
        self._right_in2 = DigitalOutputDevice(RIGHT_IN2)
        self._left_in1  = DigitalOutputDevice(LEFT_IN1)
        self._left_in2  = DigitalOutputDevice(LEFT_IN2)

        # PWMOutputDevice value range is 0.0 – 1.0
        self._right_pwm = PWMOutputDevice(RIGHT_PWM_PIN)
        self._left_pwm  = PWMOutputDevice(LEFT_PWM_PIN)

    # ------------------------------------------------------------------
    def set_speed(self, left: float, right: float) -> None:
        """Apply wheel speeds in the range [-100, 100]."""
        if not _HAS_GPIO:
            return
        left  = max(-100.0, min(100.0, float(left)  * LEFT_TRIM))
        right = max(-100.0, min(100.0, float(right) * RIGHT_TRIM))

        self._apply(self._right_in1, self._right_in2, self._right_pwm, right)
        self._apply(self._left_in1,  self._left_in2,  self._left_pwm,  left)

    # ------------------------------------------------------------------
    def brake(self) -> None:
        """Active brake: drive both direction pins HIGH, PWM off."""
        if not _HAS_GPIO:
            return
        for pin in (self._right_in1, self._right_in2,
                    self._left_in1,  self._left_in2):
            pin.on()
        self._right_pwm.value = 0
        self._left_pwm.value  = 0

    # ------------------------------------------------------------------
    def stop(self) -> None:
        """Coast to stop and release all GPIO resources."""
        if not _HAS_GPIO:
            return
        self._right_pwm.value = 0
        self._left_pwm.value  = 0
        for dev in (self._right_in1, self._right_in2,
                    self._left_in1,  self._left_in2,
                    self._right_pwm, self._left_pwm):
            dev.close()

    # ------------------------------------------------------------------
    @staticmethod
    def _apply(
        pin_fwd: DigitalOutputDevice,
        pin_rev: DigitalOutputDevice,
        pwm:     PWMOutputDevice,
        speed:   float,
    ) -> None:
        if speed >= 0:
            pin_fwd.on()
            pin_rev.off()
        else:
            pin_fwd.off()
            pin_rev.on()
        pwm.value = abs(speed) / 100.0
