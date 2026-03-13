# ==================================================
# =============================================================================
# calibrate.py  —  Interactive perspective-warp calibration tool
#                  (Raspberry Pi / Picamera2 version)
#
# Drag the four green handles to the corners of the road trapezoid visible
# in the camera frame.  Press ENTER to print the updated PERSP_SRC values
# ready to paste into config.py.  Press 'q' to quit without saving.
#
# Order of points:  top-left, top-right, bottom-left, bottom-right
# =============================================================================
import cv2
import numpy as np
from picamera2 import Picamera2
from config import WIDTH, HEIGHT, PERSP_SRC

POINT_RADIUS   = 8
POINT_COLOR    = (0, 255, 0)
SELECTED_COLOR = (0, 0, 255)
LINE_COLOR     = (255, 200, 0)


def draw_overlay(frame: np.ndarray, pts: list, selected: int) -> np.ndarray:
    vis = frame.copy()
    order = [0, 1, 3, 2, 0]             # draw a closed quadrilateral
    for i in range(len(order) - 1):
        p1 = tuple(pts[order[i]])
        p2 = tuple(pts[order[i + 1]])
        cv2.line(vis, p1, p2, LINE_COLOR, 1)
    for i, (x, y) in enumerate(pts):
        color = SELECTED_COLOR if i == selected else POINT_COLOR
        cv2.circle(vis, (x, y), POINT_RADIUS, color, -1)
        cv2.putText(vis, str(i), (x + 10, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.putText(vis, "Drag points | ENTER=save | q=quit",
                (8, HEIGHT - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return vis


def main():
    # --- Picamera2 initialisation -------------------------------------------
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"format": "RGB888", "size": (WIDTH, HEIGHT)}
    )
    picam2.configure(config)
    picam2.start()
    # -------------------------------------------------------------------------

    pts      = [list(p) for p in PERSP_SRC]   # mutable copy
    selected = -1
    dragging = False

    def on_mouse(event, x, y, flags, param):
        nonlocal selected, dragging
        if event == cv2.EVENT_LBUTTONDOWN:
            dists = [abs(x - p[0]) + abs(y - p[1]) for p in pts]
            idx   = int(np.argmin(dists))
            if dists[idx] < POINT_RADIUS * 3:
                selected = idx
                dragging = True
        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            pts[selected] = [np.clip(x, 0, WIDTH - 1), np.clip(y, 0, HEIGHT - 1)]
        elif event == cv2.EVENT_LBUTTONUP:
            dragging = False

    cv2.namedWindow("Calibrate")
    cv2.setMouseCallback("Calibrate", on_mouse)

    print("Drag the four corner handles onto the lane boundaries.")
    print("Point order:  0=top-left  1=top-right  2=bottom-left  3=bottom-right")
    print("Press ENTER to save, 'q' to quit without saving.")

    try:
        while True:
            # Picamera2 returns an RGB888 numpy array directly
            frame = picam2.capture_array()

            # Picamera2 RGB888 → OpenCV BGR
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # Guard: resize if the sensor delivered a different resolution
            if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
                frame = cv2.resize(frame, (WIDTH, HEIGHT))

            vis = draw_overlay(frame, pts, selected if dragging else -1)
            cv2.imshow("Calibrate", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Calibration cancelled.")
                break
            elif key in (13, 10):   # ENTER
                print("\n# Paste this into config.py:")
                print(f"PERSP_SRC = {pts}")
                break
    finally:
        picam2.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
