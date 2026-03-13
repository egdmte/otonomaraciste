# =============================================================================
# camtester.py  —  Interactive motor & drivetrain test (no camera needed)
#
# Run directly:  python camtester.py
# Keys:  w=forward  s=backward  a=turn-left  d=turn-right
#        SPACE=stop  q=quit
# Adjust TEST_SPEED below to a safe value before running.
# =============================================================================
from gpiozero import DigitalOutputDevice, PWMOutputDevice
from time import sleep
import sys

TEST_SPEED = 0.5   # 0.0 - 1.0
TURN_SPEED = 0.45

# --- Pin setup (matches config.py) --------------------------------------
right_in1 = DigitalOutputDevice(17)
right_in2 = DigitalOutputDevice(27)
left_in1  = DigitalOutputDevice(22)
left_in2  = DigitalOutputDevice(23)
right_pwm = PWMOutputDevice(13)
left_pwm  = PWMOutputDevice(12)


# --- Primitives ---------------------------------------------------------
def stop():
    right_pwm.value = 0
    left_pwm.value  = 0
    for p in (right_in1, right_in2, left_in1, left_in2):
        p.off()


def forward(speed=TEST_SPEED):
    right_in1.on();  right_in2.off();  right_pwm.value = speed
    left_in1.on();   left_in2.off();   left_pwm.value  = speed


def backward(speed=TEST_SPEED):
    right_in1.off(); right_in2.on();  right_pwm.value = speed
    left_in1.off();  left_in2.on();   left_pwm.value  = speed


def turn_left(speed=TURN_SPEED):
    """Pivot left: right wheel forward, left wheel backward."""
    right_in1.on();  right_in2.off(); right_pwm.value = speed
    left_in1.off();  left_in2.on();   left_pwm.value  = speed


def turn_right(speed=TURN_SPEED):
    """Pivot right: left wheel forward, right wheel backward."""
    right_in1.off(); right_in2.on();  right_pwm.value = speed
    left_in1.on();   left_in2.off();  left_pwm.value  = speed


# --- Automated smoke test -----------------------------------------------
def run_smoke_test():
    print("=== Motor Smoke Test ===")
    steps = [
        ("Forward 1 s",   forward,     1.0),
        ("Stop     0.5 s", stop,        0.5),
        ("Backward 1 s",  backward,    1.0),
        ("Stop     0.5 s", stop,        0.5),
        ("Left     0.8 s", turn_left,   0.8),
        ("Stop     0.3 s", stop,        0.3),
        ("Right    0.8 s", turn_right,  0.8),
        ("Stop",           stop,        0.0),
    ]
    for label, fn, dur in steps:
        print(f"  {label}")
        fn()
        if dur:
            sleep(dur)
    print("=== Test complete ===")


# --- Interactive keyboard control ---------------------------------------
def run_interactive():
    try:
        import tty
        import termios
    except ImportError:
        print("Interactive mode requires a real terminal.  Running smoke test instead.")
        run_smoke_test()
        return

    fd   = sys.stdin.fileno()
    old  = termios.tcgetattr(fd)
    print("Interactive mode: w/a/s/d = drive | SPACE = stop | q = quit")
    try:
        tty.setraw(fd)
        while True:
            ch = sys.stdin.read(1)
            if ch == 'w':     forward()
            elif ch == 's':   backward()
            elif ch == 'a':   turn_left()
            elif ch == 'd':   turn_right()
            elif ch == ' ':   stop()
            elif ch == 'q':   break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        stop()
        print("\nMotors stopped. Bye.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Motor tester")
    parser.add_argument("--smoke", action="store_true",
                        help="Run automated smoke test instead of interactive mode")
    args = parser.parse_args()

    try:
        if args.smoke:
            run_smoke_test()
        else:
            run_interactive()
    except KeyboardInterrupt:
        stop()
        print("\nInterrupted.")
