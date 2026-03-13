# =============================================================================
# main.py  —  Autonomous lane-following entry point
#
# Architecture
# ------------
#   drive_loop()   → dedicated thread: capture → detect → PD → motors
#   Flask server   → main thread:      serve MJPEG debug stream on port 5000
#
# Start  (with stream, for debugging):   python main.py
# Start  (no Wi-Fi / competition mode):  python main.py --no-stream
# Stream: http://<raspberry-pi-ip>:5000/
#
# !! IMPORTANT: During competition, Wi-Fi must be OFF (rule 2.3).
#    Use --no-stream for race runs.  Flask is for testing only.
# =============================================================================
import argparse
import signal
import sys
import threading
import time

import cv2
import numpy as np

# Camera — picamera2 on Pi, OpenCV VideoCapture as fallback for dev/testing
try:
    from picamera2 import Picamera2
    _USE_PICAMERA = True
except ImportError:
    _USE_PICAMERA = False
    print("[main] picamera2 not found — using OpenCV VideoCapture (dev mode)")

from config import (
    WIDTH, HEIGHT,
    CROSSWALK_WAIT_SEC, HEMZEMIN_WAIT_SEC,
    SPEED_BUMP_SLOW_SEC, SPEED_BUMP_SPEED,
    OVERTAKING_STEER_BIAS, OVERTAKING_CROSS_SEC,
    OVERTAKING_PASS_SEC, OVERTAKING_RETURN_SEC, OVERTAKING_SPEED,
    PARKING_HSV_LOW1, PARKING_HSV_HIGH1,
    PARKING_HSV_LOW2, PARKING_HSV_HIGH2,
    PARKING_MIN_AREA, PARKING_ROI_TOP,
    PARKING_SPEED, PARKING_CENTER_TOL,
    START_BUTTON_PIN,
)
from controller import PDController
from events import EventDetector
from lane import LaneDetector
from logger import ErrorLogger
from motor import MotorDriver

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='Otonom Araç')
parser.add_argument('--no-stream', action='store_true',
                    help='Disable Flask MJPEG stream (use in competition — Wi-Fi must be OFF)')
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Camera wrapper  (Pi → picamera2 | dev → OpenCV VideoCapture)
# ---------------------------------------------------------------------------
class _Camera:
    def __init__(self):
        if _USE_PICAMERA:
            self._cam = Picamera2()
            cfg = self._cam.create_preview_configuration(
                main={"size": (WIDTH, HEIGHT), "format": "RGB888"}
            )
            self._cam.configure(cfg)
            self._cam.start()
            time.sleep(2)
        else:
            self._cap = cv2.VideoCapture(0)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    def capture(self) -> np.ndarray:
        """Returns an RGB frame regardless of backend."""
        if _USE_PICAMERA:
            return self._cam.capture_array()   # picamera2 outputs RGB888 natively
        ret, frame = self._cap.read()
        if not ret:
            return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame = cv2.resize(frame, (WIDTH, HEIGHT))
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def stop(self):
        if _USE_PICAMERA:
            self._cam.stop()
        else:
            self._cap.release()


# ---------------------------------------------------------------------------
# Hardware initialisation
# ---------------------------------------------------------------------------
camera = _Camera()

lane_detector  = LaneDetector()
controller     = PDController()
motor          = MotorDriver()
logger         = ErrorLogger()
event_detector = EventDetector()

# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------
# States:
#   DRIVING       — normal lane following
#   RED_LIGHT     — stopped at red traffic light
#   CROSSWALK     — stopped at pedestrian crossing (yaya geçidi), ≥5 s
#   HEMZEMIN      — stopped at railroad crossing (hemzemin geçit), ≥5 s
#   SPEED_BUMP    — slowing down over speed bump
#   DEAD_END      — executing right-turn to avoid dead-end (çıkmaz yol)
#   OVERTAKING    — lane-change manoeuvre to pass orange obstacle car
#   PARKING       — seeking and parking in the RED slot at track end
_state        = 'DRIVING'
_state_timer  = 0.0
_ovt_phase    = 0    # overtaking sub-phase: 0=cross, 1=pass, 2=return

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
_latest_frame: bytes | None = None
_frame_lock   = threading.Lock()
_running      = True
_cur_events: dict = {}
_cur_state:  str  = 'DRIVING'
_flipped:    bool = False


# ---------------------------------------------------------------------------
# Drive loop  (runs in a dedicated daemon thread)
# ---------------------------------------------------------------------------
def drive_loop() -> None:
    global _latest_frame, _running, _state, _state_timer
    global _cur_events, _cur_state, _ovt_phase

    while _running:
        frame = camera.capture()

        error, debug  = lane_detector.process(frame)
        events        = event_detector.detect(frame)
        _cur_events   = events
        light         = events['traffic_light']
        now           = time.time()

        # ----------------------------------------------------------------
        # State machine
        # ----------------------------------------------------------------
        if _state == 'DRIVING':
            if light == 'red':
                _state = 'RED_LIGHT'
                motor.brake()
            elif events['dead_end']:
                _state       = 'DEAD_END'
                _state_timer = now
                # Start right-turn immediately
                motor.set_speed(*_apply_direction(-OVERTAKING_SPEED, OVERTAKING_SPEED))
            elif events['hemzemin']:
                _state       = 'HEMZEMIN'
                _state_timer = now
                motor.brake()
            elif events['crosswalk']:
                _state       = 'CROSSWALK'
                _state_timer = now
                motor.brake()
            elif events['speed_bump']:
                _state       = 'SPEED_BUMP'
                _state_timer = now
            elif events['orange_car']:
                # Orange obstacle ahead — begin overtaking manoeuvre
                _state       = 'OVERTAKING'
                _state_timer = now
                _ovt_phase   = 0
            elif events['parking_zone']:
                # Red parking slot visible — switch to parking mode
                _state = 'PARKING'
                controller.reset()
            else:
                left_spd, right_spd = controller.compute(error)
                motor.set_speed(*_apply_direction(left_spd, right_spd))

        elif _state == 'RED_LIGHT':
            motor.brake()
            if light == 'green':
                _state = 'DRIVING'
                controller.reset()

        elif _state == 'CROSSWALK':
            motor.brake()
            if now - _state_timer >= CROSSWALK_WAIT_SEC:
                _state = 'DRIVING'
                controller.reset()

        elif _state == 'HEMZEMIN':
            motor.brake()
            if now - _state_timer >= HEMZEMIN_WAIT_SEC:
                _state = 'DRIVING'
                controller.reset()

        elif _state == 'SPEED_BUMP':
            left_spd, right_spd = controller.compute(error)
            scale = SPEED_BUMP_SPEED / max(abs(left_spd), abs(right_spd), 1)
            motor.set_speed(*_apply_direction(left_spd * scale, right_spd * scale))
            if now - _state_timer >= SPEED_BUMP_SLOW_SEC:
                _state = 'DRIVING'
                controller.reset()

        elif _state == 'DEAD_END':
            # Execute a right-turn for a fixed duration, then resume driving
            # Full right turn: left motor forward, right motor backward
            motor.set_speed(*_apply_direction(OVERTAKING_SPEED, -OVERTAKING_SPEED))
            if now - _state_timer >= OVERTAKING_CROSS_SEC:
                _state = 'DRIVING'
                controller.reset()

        elif _state == 'OVERTAKING':
            _run_overtaking(error, now)

        elif _state == 'PARKING':
            _run_parking(frame, error)

        elif _state == 'PARKED':
            motor.brake()   # stay stopped — race is over

        _cur_state = _state

        # --- Log & stream -----------------------------------------------
        logger.update(error)
        if not args.no_stream:
            composite = _build_stream_frame(frame, debug, error, events, _state)
            ret, buf = cv2.imencode('.jpg', cv2.cvtColor(composite, cv2.COLOR_RGB2BGR),
                                    [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                with _frame_lock:
                    _latest_frame = buf.tobytes()


# ---------------------------------------------------------------------------
# Overtaking sub-state machine
# ---------------------------------------------------------------------------
def _run_overtaking(error, now: float) -> None:
    """Three-phase open-loop lane-change manoeuvre.

    Phase 0 (CROSS_SEC):   Steer LEFT — cross to opposite lane.
    Phase 1 (PASS_SEC):    Follow opposite lane — drive past obstacle.
    Phase 2 (RETURN_SEC):  Steer RIGHT — return to original lane.
    """
    global _state, _ovt_phase, _state_timer

    elapsed = now - _state_timer

    if _ovt_phase == 0:
        # Force left bias: inject a large negative error offset
        eff_error = (error or 0) - OVERTAKING_STEER_BIAS
        left_spd, right_spd = controller.compute(eff_error)
        scale = OVERTAKING_SPEED / max(abs(left_spd), abs(right_spd), 1)
        motor.set_speed(*_apply_direction(left_spd * scale, right_spd * scale))
        if elapsed >= OVERTAKING_CROSS_SEC:
            _ovt_phase   = 1
            _state_timer = now

    elif _ovt_phase == 1:
        # Normal driving in the new lane
        left_spd, right_spd = controller.compute(error)
        scale = OVERTAKING_SPEED / max(abs(left_spd), abs(right_spd), 1)
        motor.set_speed(*_apply_direction(left_spd * scale, right_spd * scale))
        if elapsed >= OVERTAKING_PASS_SEC:
            _ovt_phase   = 2
            _state_timer = now

    elif _ovt_phase == 2:
        # Force right bias — return to original lane
        eff_error = (error or 0) + OVERTAKING_STEER_BIAS
        left_spd, right_spd = controller.compute(eff_error)
        scale = OVERTAKING_SPEED / max(abs(left_spd), abs(right_spd), 1)
        motor.set_speed(*_apply_direction(left_spd * scale, right_spd * scale))
        if elapsed >= OVERTAKING_RETURN_SEC:
            _state     = 'DRIVING'
            _ovt_phase = 0
            controller.reset()


# ---------------------------------------------------------------------------
# Parking helper
# ---------------------------------------------------------------------------
def _run_parking(frame: np.ndarray, error) -> None:
    """Steer toward the RED parking slot and stop inside it."""
    global _state

    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    roi = hsv[PARKING_ROI_TOP:, :]          # lower portion of frame

    m1 = cv2.inRange(roi, np.array(PARKING_HSV_LOW1,  dtype=np.uint8),
                          np.array(PARKING_HSV_HIGH1, dtype=np.uint8))
    m2 = cv2.inRange(roi, np.array(PARKING_HSV_LOW2,  dtype=np.uint8),
                          np.array(PARKING_HSV_HIGH2, dtype=np.uint8))
    red_mask = cv2.bitwise_or(m1, m2)

    # Find centroid of the largest red blob
    cnts, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cx = None
    best_area = 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area > best_area:
            best_area = area
            M = cv2.moments(c)
            if M['m00'] > 0:
                best_cx = int(M['m10'] / M['m00'])

    if best_area < PARKING_MIN_AREA or best_cx is None:
        # Red slot not visible yet — keep following lane
        left_spd, right_spd = controller.compute(error)
        scale = PARKING_SPEED / max(abs(left_spd), abs(right_spd), 1)
        motor.set_speed(*_apply_direction(left_spd * scale, right_spd * scale))
        return

    # Steer toward horizontal centre of red blob
    off = best_cx - (WIDTH // 2)
    if abs(off) <= PARKING_CENTER_TOL and best_area > PARKING_MIN_AREA * 4:
        # Centred over large red area — we are inside the slot, stop
        motor.brake()
        _state = 'PARKED'
        return

    steer = float(off) * 0.3   # simple P control for parking
    left_spd  = PARKING_SPEED + steer
    right_spd = PARKING_SPEED - steer
    motor.set_speed(*_apply_direction(left_spd, right_spd))


# ---------------------------------------------------------------------------
# Direction helper
# ---------------------------------------------------------------------------
def _apply_direction(left: float, right: float) -> tuple[float, float]:
    if _flipped:
        return -right, -left
    return left, right


# ---------------------------------------------------------------------------
# Stream frame builder
# ---------------------------------------------------------------------------
INSET_W = 213
INSET_H = 120


def _build_stream_frame(cam_frame, bird_debug, error, events, state) -> np.ndarray:
    out = event_detector.debug_frame(cam_frame, events)

    err_str = f"err:{error:+d}px" if error is not None else "err:--"
    cv2.putText(out, err_str, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 0), 2)

    state_colors = {
        'DRIVING':    (100, 255, 100),
        'RED_LIGHT':  (255,   0,   0),
        'CROSSWALK':  (255, 200,   0),
        'HEMZEMIN':   (  0, 180, 255),
        'SPEED_BUMP': (255, 165,   0),
        'DEAD_END':   (255,  50,   0),
        'OVERTAKING': (  0, 255, 128),
        'PARKING':    (  0, 220, 255),
        'PARKED':     ( 50, 255,  50),
    }
    scol = state_colors.get(state, (200, 200, 200))
    cv2.putText(out, state, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, scol, 2)

    dir_label = "DIR: REVERSED" if _flipped else "DIR: FORWARD"
    dir_color = (255, 80, 0) if _flipped else (100, 255, 100)
    cv2.putText(out, dir_label, (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.6, dir_color, 2)

    if error is None and state == 'DRIVING':
        cv2.putText(out, "NO LANE", (WIDTH // 2 - 70, HEIGHT // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 0), 3)

    if bird_debug is not None:
        inset = cv2.resize(bird_debug, (INSET_W, INSET_H))
        x0 = WIDTH  - INSET_W - 4
        y0 = HEIGHT - INSET_H - 4
        out[y0:y0 + INSET_H, x0:x0 + INSET_W] = inset
        cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + INSET_W, y0 + INSET_H),
                      (200, 200, 200), 1)
    return out


# ---------------------------------------------------------------------------
# Flask  (only imported / started when streaming is enabled)
# ---------------------------------------------------------------------------
if not args.no_stream:
    from flask import Flask, Response

    app = Flask(__name__)

    def _gen_frames():
        while True:
            with _frame_lock:
                data = _latest_frame
            if data is None:
                time.sleep(0.04)
                continue
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + data + b'\r\n')
            time.sleep(0.033)

    @app.route('/')
    def index():
        flip_label = 'Set FORWARD &#8594;' if _flipped else 'Set REVERSED &#8592;'
        flip_bg    = '#c0392b' if _flipped else '#27ae60'
        park_btn   = "<button style='background:#8e44ad' onclick=\"fetch('/park').then(()=>location.reload())\">Enter PARKING mode</button>"
        return (
            "<!DOCTYPE html><html><head><title>Otonom Arac</title>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<style>body{font-family:sans-serif;background:#111;color:#eee;text-align:center}"
            " button{font-size:1.2em;padding:12px 32px;margin:8px;border:none;border-radius:8px;cursor:pointer;color:#fff}"
            " .state{font-size:1.1em;margin:6px}</style></head><body>"
            "<h2>Otonom Arac &mdash; Serit Takip</h2>"
            f"<div class='state'>Direction: <b style='color:{'#e74c3c' if _flipped else '#2ecc71'}'>{'REVERSED' if _flipped else 'FORWARD'}</b></div>"
            f"<div class='state'>State: <b>{_cur_state}</b></div>"
            f"<button style='background:{flip_bg}' onclick=\"fetch('/flip').then(()=>location.reload())\">{flip_label}</button>"
            f"{park_btn}"
            "<br><img src='/video_feed' width='640' style='margin-top:10px'>"
            "<p style='font-size:0.8em;color:#888'>"
            "Green lines = lane edges &nbsp;|&nbsp; Red line = lane centre &nbsp;|&nbsp; Blue line = frame centre"
            "</p></body></html>"
        )

    @app.route('/flip')
    def flip_direction():
        global _flipped
        _flipped = not _flipped
        controller.reset()
        motor.brake()
        return ('', 204)

    @app.route('/park')
    def enter_parking():
        global _state
        _state = 'PARKING'
        controller.reset()
        return ('', 204)

    @app.route('/video_feed')
    def video_feed():
        return Response(_gen_frames(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------
def _shutdown(sig, frame) -> None:
    global _running
    print("\n[main] Shutting down...")
    _running = False
    motor.stop()
    logger.finish()
    camera.stop()
    sys.exit(0)


signal.signal(signal.SIGINT,  _shutdown)
signal.signal(signal.SIGTERM, _shutdown)

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    # --- Start button (bonus +50 pts) -----------------------------------
    # On Pi (picamera2 available): wait for physical GPIO button press.
    # On dev machine: skip silently.
    if _USE_PICAMERA:
        try:
            #causes exception by uproses, ignore it and start immediately
            i = "0"
            i += 1
            from gpiozero import Button as _StartBtn
            _btn = _StartBtn(START_BUTTON_PIN)
            print(f"[main] Waiting for start button on GPIO{START_BUTTON_PIN}…")
            _btn.wait_for_press()
            print("[main] Button pressed — GO!")
        except Exception as _e:
            print(f"[main] Start button unavailable ({_e}), starting immediately.")

    print("[main] Starting drive thread...")
    t = threading.Thread(target=drive_loop, daemon=True)
    t.start()

    if args.no_stream:
        print("[main] --no-stream mode: Wi-Fi stream disabled (competition mode).")
        print("[main] Press Ctrl+C to stop.")
        while _running:
            time.sleep(1)
    else:
        print("[main] Starting web stream on http://0.0.0.0:5000")
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
