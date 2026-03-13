# =============================================================================
# events.py  —  Visual event detector
#
# Detects:
#   • Traffic light     → 'red' | 'green' | None
#   • Crosswalk         → bool  (alternating white/dark horizontal stripes)
#   • Hemzemin geçit    → bool  (railroad crossing — similar stripe pattern)
#   • Speed bump        → bool  (strong horizontal edge across road ROI)
#   • Orange car        → bool  (orange obstacle car ahead in road ROI)
#   • Dead-end          → bool  (blocking object in center road ROI)
#
# NOTE: There is NO stop sign in the competition rules (MEB 2026 PDF).
#
# All detections are debounced: an event must appear in N consecutive frames
# before it is reported as True.
# =============================================================================
import cv2
import numpy as np

from config import (
    WIDTH, HEIGHT,
    SIGNAL_ROI_TOP, SIGNAL_ROI_BOTTOM,
    ROAD_ROI_TOP, ROAD_ROI_BOTTOM,
    RED_HSV_LOW1, RED_HSV_HIGH1,
    RED_HSV_LOW2, RED_HSV_HIGH2,
    GREEN_HSV_LOW, GREEN_HSV_HIGH,
    WHITE_HSV_LOW, WHITE_HSV_HIGH,
    SIGNAL_MIN_AREA, CROSSWALK_MIN_STRIPES, HEMZEMIN_DIAG_MIN_LINES,
    EVENT_DEBOUNCE_FRAMES,
    ORANGE_HSV_LOW, ORANGE_HSV_HIGH, ORANGE_MIN_AREA,
    DEAD_END_MIN_AREA,
    DEAD_END_ROI_LEFT, DEAD_END_ROI_RIGHT,
    DEAD_END_ROI_TOP, DEAD_END_ROI_BOTTOM,
    DEAD_END_FWD_WHITE_MAX, DEAD_END_NEAR_WHITE_MIN,
    PARKING_HSV_LOW1, PARKING_HSV_HIGH1,
    PARKING_HSV_LOW2, PARKING_HSV_HIGH2,
    PARKING_TRIGGER_AREA, PARKING_ROI_TOP,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _circularity(contour: np.ndarray) -> float:
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    if peri < 1:
        return 0.0
    return (4 * np.pi * area) / (peri * peri)


def _red_mask(hsv: np.ndarray) -> np.ndarray:
    m1 = cv2.inRange(hsv, np.array(RED_HSV_LOW1,  dtype=np.uint8),
                          np.array(RED_HSV_HIGH1, dtype=np.uint8))
    m2 = cv2.inRange(hsv, np.array(RED_HSV_LOW2,  dtype=np.uint8),
                          np.array(RED_HSV_HIGH2, dtype=np.uint8))
    return cv2.bitwise_or(m1, m2)


def _green_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, np.array(GREEN_HSV_LOW,  dtype=np.uint8),
                            np.array(GREEN_HSV_HIGH, dtype=np.uint8))


def _white_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, np.array(WHITE_HSV_LOW,  dtype=np.uint8),
                            np.array(WHITE_HSV_HIGH, dtype=np.uint8))


def _orange_mask(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, np.array(ORANGE_HSV_LOW,  dtype=np.uint8),
                            np.array(ORANGE_HSV_HIGH, dtype=np.uint8))


def _parking_mask(hsv: np.ndarray) -> np.ndarray:
    p1 = cv2.inRange(hsv, np.array(PARKING_HSV_LOW1, dtype=np.uint8),
                          np.array(PARKING_HSV_HIGH1, dtype=np.uint8))
    p2 = cv2.inRange(hsv, np.array(PARKING_HSV_LOW2, dtype=np.uint8),
                          np.array(PARKING_HSV_HIGH2, dtype=np.uint8))
    return cv2.bitwise_or(p1, p2)


def _largest_circular_blob(mask: np.ndarray, min_area: float,
                            circ_min: float = 0.55) -> float:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        if _circularity(c) >= circ_min:
            best = max(best, area)
    return best


def _largest_blob_area(mask: np.ndarray, min_area: float) -> float:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = 0.0
    for c in cnts:
        a = cv2.contourArea(c)
        if a >= min_area:
            best = max(best, a)
    return best


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class EventDetector:
    """Detects track events from a BGR camera frame.

    Call ``detect(frame)`` every loop iteration.  Returns a dict:
        {
            'traffic_light':  'red' | 'green' | None,
            'crosswalk':      bool,
            'hemzemin':       bool,
            'speed_bump':     bool,
            'orange_car':     bool,
            'dead_end':       bool,
            'parking_zone':   bool,
        }
    """

    def __init__(self):
        self._db: dict[str, int] = {
            'red':          0,
            'green':        0,
            'crosswalk':    0,
            'hemzemin':     0,
            'speed_bump':   0,
            'orange_car':   0,
            'dead_end':     0,
            'parking_zone': 0,
        }
        self._light: str | None = None
        self._k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> dict:
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

        # ---- Signal ROI (upper) ----------------------------------------
        sig_hsv = hsv[SIGNAL_ROI_TOP:SIGNAL_ROI_BOTTOM, :]
        red_m   = cv2.morphologyEx(_red_mask(sig_hsv),   cv2.MORPH_OPEN, self._k5)
        green_m = cv2.morphologyEx(_green_mask(sig_hsv), cv2.MORPH_OPEN, self._k5)
        raw_red   = _largest_circular_blob(red_m,   SIGNAL_MIN_AREA) > 0
        raw_green = _largest_circular_blob(green_m, SIGNAL_MIN_AREA) > 0

        # ---- Road ROI (lower) — stripes --------------------------------
        road_hsv       = hsv[ROAD_ROI_TOP:ROAD_ROI_BOTTOM, :]
        raw_crosswalk  = self._detect_stripe_pattern(road_hsv)
        raw_hemzemin   = self._detect_hemzemin(frame[ROAD_ROI_TOP:ROAD_ROI_BOTTOM, :])
        raw_speed_bump = self._detect_speed_bump(frame[ROAD_ROI_TOP:ROAD_ROI_BOTTOM, :])

        # ---- Orange obstacle car ---------------------------------------
        orange_m = cv2.morphologyEx(_orange_mask(road_hsv), cv2.MORPH_OPEN, self._k5)
        raw_orange_car = _largest_blob_area(orange_m, ORANGE_MIN_AREA) > 0

        # ---- Dead-end center ROI ----------------------------------------
        raw_dead_end = self._detect_dead_end(hsv)

        # ---- Parking zone (kırmızı park alanı) --------------------------
        park_m = cv2.morphologyEx(
            _parking_mask(hsv[PARKING_ROI_TOP:, :]), cv2.MORPH_OPEN, self._k5
        )
        raw_parking_zone = _largest_blob_area(park_m, PARKING_TRIGGER_AREA) > 0

        # ---- Debounce --------------------------------------------------
        confirmed_red          = self._debounce('red',          raw_red)
        confirmed_green        = self._debounce('green',        raw_green)
        confirmed_crosswalk    = self._debounce('crosswalk',    raw_crosswalk)
        confirmed_hemzemin     = self._debounce('hemzemin',     raw_hemzemin)
        confirmed_bump         = self._debounce('speed_bump',   raw_speed_bump)
        confirmed_orange       = self._debounce('orange_car',   raw_orange_car)
        confirmed_dead_end     = self._debounce('dead_end',     raw_dead_end)
        confirmed_parking_zone = self._debounce('parking_zone', raw_parking_zone)

        if confirmed_red:
            self._light = 'red'
        elif confirmed_green:
            self._light = 'green'

        return {
            'traffic_light': self._light,
            'crosswalk':     confirmed_crosswalk,
            'hemzemin':      confirmed_hemzemin,
            'speed_bump':    confirmed_bump,
            'orange_car':    confirmed_orange,
            'dead_end':      confirmed_dead_end,
            'parking_zone':  confirmed_parking_zone,
        }

    # ------------------------------------------------------------------
    def _debounce(self, key: str, raw: bool) -> bool:
        if raw:
            self._db[key] = min(self._db[key] + 1, EVENT_DEBOUNCE_FRAMES + 1)
        else:
            self._db[key] = 0
        return self._db[key] >= EVENT_DEBOUNCE_FRAMES

    # ------------------------------------------------------------------
    @staticmethod
    def _detect_stripe_pattern(road_hsv: np.ndarray) -> bool:
        """Detect ≥N white horizontal bands (crosswalk or railroad crossing)."""
        white     = _white_mask(road_hsv)
        roi_h     = white.shape[0]
        stripe_h  = max(1, roi_h // 12)
        threshold = WIDTH * stripe_h * 0.20

        white_bands = 0
        for i in range(0, roi_h - stripe_h, stripe_h):
            if white[i:i + stripe_h, :].sum() / 255 > threshold:
                white_bands += 1
        return white_bands >= CROSSWALK_MIN_STRIPES

    # ------------------------------------------------------------------
    @staticmethod
    def _detect_speed_bump(road_rgb: np.ndarray) -> bool:
        gray  = cv2.cvtColor(road_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        return int((edges.sum(axis=1) / 255 > WIDTH * 0.55).sum()) >= 2

    # ------------------------------------------------------------------
    @staticmethod
    def _detect_hemzemin(road_rgb: np.ndarray) -> bool:
        """Detect X-pattern diagonal white stripes (hemzemin geçit).

        An X-pattern has lines in BOTH the  \\  and  /  directions.
        We require at least HEMZEMIN_DIAG_MIN_LINES in each direction.
        """
        gray  = cv2.cvtColor(road_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                                threshold=30, minLineLength=40, maxLineGap=15)
        if lines is None:
            return False

        pos_diag = 0  # \ direction  (dx and dy same sign)
        neg_diag = 0  # / direction  (dx and dy opposite sign)
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx, dy = x2 - x1, y2 - y1
            if dx == 0:
                continue
            angle = np.degrees(np.arctan2(abs(dy), abs(dx)))
            if 25 <= angle <= 65:        # diagonal, not near-horizontal or near-vertical
                if dx * dy > 0:
                    pos_diag += 1        # \ slope
                else:
                    neg_diag += 1        # / slope

        return pos_diag >= HEMZEMIN_DIAG_MIN_LINES and neg_diag >= HEMZEMIN_DIAG_MIN_LINES

    # ------------------------------------------------------------------
    def _detect_dead_end(self, full_hsv: np.ndarray) -> bool:
        """Two-method dead-end detector.

        Method 1 — blocking object: large non-road blob in center road ROI.
        Method 2 — lane termination: white pixels vanish on both sides in
                   the forward-looking zone while still present near the car.
        Either method firing is sufficient.
        """
        # --- Method 1: blocking object in center ROI ---------------------
        roi = full_hsv[DEAD_END_ROI_TOP:DEAD_END_ROI_BOTTOM,
                       DEAD_END_ROI_LEFT:DEAD_END_ROI_RIGHT]
        not_black = cv2.inRange(roi,
                                np.array((0,   0,  50), dtype=np.uint8),
                                np.array((180, 255, 255), dtype=np.uint8))
        not_white = cv2.bitwise_not(_white_mask(roi))
        obstacle  = cv2.morphologyEx(
            cv2.bitwise_and(not_black, not_white), cv2.MORPH_OPEN, self._k5
        )
        if _largest_blob_area(obstacle, DEAD_END_MIN_AREA) > 0:
            return True

        # --- Method 2: lane lines absent ahead but present near car ------
        # Forward zone = between signal ROI and road ROI
        fwd_white  = _white_mask(full_hsv[SIGNAL_ROI_BOTTOM:ROAD_ROI_TOP, :])
        left_white  = int(fwd_white[:, :WIDTH // 2].sum() / 255)
        right_white = int(fwd_white[:, WIDTH // 2:].sum() / 255)
        lane_absent_ahead = (left_white  < DEAD_END_FWD_WHITE_MAX and
                             right_white < DEAD_END_FWD_WHITE_MAX)

        near_white = int(_white_mask(
            full_hsv[ROAD_ROI_TOP:ROAD_ROI_BOTTOM, :]
        ).sum() / 255)
        on_road_now = near_white > DEAD_END_NEAR_WHITE_MIN

        return lane_absent_ahead and on_road_now

    # ------------------------------------------------------------------
    def debug_frame(self, frame: np.ndarray, events: dict) -> np.ndarray:
        vis = frame.copy()
        cv2.rectangle(vis, (0, SIGNAL_ROI_TOP), (WIDTH - 1, SIGNAL_ROI_BOTTOM),
                      (0, 200, 200), 1)
        cv2.rectangle(vis, (0, ROAD_ROI_TOP), (WIDTH - 1, ROAD_ROI_BOTTOM),
                      (200, 200, 0), 1)
        cv2.rectangle(vis,
                      (DEAD_END_ROI_LEFT, DEAD_END_ROI_TOP),
                      (DEAD_END_ROI_RIGHT, DEAD_END_ROI_BOTTOM),
                      (255, 0, 255), 1)

        light = events['traffic_light']
        light_col = (255, 0, 0) if light == 'red' else \
                    (0, 255, 0) if light == 'green' else (180, 180, 180)
        cv2.putText(vis, f"LIGHT:{light or '--'}", (WIDTH - 160, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, light_col, 2)

        y = 50
        for key, label, color in [
            ('crosswalk',  'CROSSWALK',  (255, 200,   0)),
            ('hemzemin',   'HEMZEMIN',   (  0, 180, 255)),
            ('speed_bump', 'SPEED BUMP', (255, 165,   0)),
            ('orange_car',   'ORANGE CAR',   (255, 120,   0)),
            ('dead_end',     'DEAD END',     (255,  50,   0)),
            ('parking_zone', 'PARKING ZONE', (255,   0, 200)),
        ]:
            if events.get(key):
                cv2.putText(vis, label, (WIDTH - 200, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y += 26
        return vis
