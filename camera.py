# =============================================================================
# camera.py  —  Live camera viewer for tuning / diagnostics
#
# Shows the raw frame plus:
#   - HSV value of the pixel under the mouse cursor
#   - The binary white-lane threshold overlay (press 't' to toggle)
#   - The bird's-eye perspective warp (press 'b' to toggle)
#
# Press 'q' to quit.
# =============================================================================
import time

import cv2
import numpy as np
from picamera2 import Picamera2

from config import WIDTH, HEIGHT
from lane import LaneDetector


def main():
    picam2 = Picamera2()
    cfg = picam2.create_preview_configuration(
        main={"size": (WIDTH, HEIGHT), "format": "RGB888"}   # Picamera2 outputs RGB
    )
    picam2.configure(cfg)
    picam2.start()
    time.sleep(2)

    detector = LaneDetector()

    # Mouse callback: print HSV at click position
    cursor = {"x": WIDTH // 2, "y": HEIGHT // 2}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            cursor["x"], cursor["y"] = x, y

    cv2.namedWindow("Camera")
    cv2.setMouseCallback("Camera", on_mouse)

    show_thresh = False
    show_bird   = False

    print("Controls: 't' = threshold | 'b' = bird-eye | 'q' = quit")

    try:
        while True:
            frame_rgb = picam2.capture_array()
            # Picamera2 gives RGB; convert to BGR for cv2.imshow / cv2 drawing
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            # HSV overlay
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            cx, cy = cursor["x"], cursor["y"]
            h, s, v = hsv[cy, cx]
            cv2.putText(
                frame,
                f"HSV ({cx},{cy}): {h} {s} {v}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 230), 2,
            )
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            if show_bird or show_thresh:
                # detector expects RGB; its debug output is also RGB — convert for imshow
                _, debug_rgb = detector.process(frame_rgb)
                display = cv2.cvtColor(debug_rgb, cv2.COLOR_RGB2BGR)
            else:
                display = frame

            cv2.imshow("Camera", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('t'):
                show_thresh = not show_thresh
                show_bird   = False
            elif key == ord('b'):
                show_bird   = not show_bird
                show_thresh = False

    except Exception as exc:
        print(f"[camera.py] ERROR: {exc}")
    finally:
        picam2.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
