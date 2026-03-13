# =============================================================================
# lane.py  —  Two-lane white-line detector with bird's-eye perspective warp
# =============================================================================
import cv2
import numpy as np

from config import (
    WIDTH, HEIGHT, ROI_TOP_RATIO, PERSP_SRC,
    MIN_LANE_SIGNAL, ASSUMED_LANE_WIDTH,
    WHITE_HSV_LOW, WHITE_HSV_HIGH, LANE_MEMORY_FRAMES,
    LANE_SEARCH_WINDOW,
)


class LaneDetector:
    """Detects the left and right white lane lines in a bird's-eye view and
    returns the lateral error from the midpoint between them.

    error > 0  →  lane centre is left of frame centre  →  car must steer left
    error < 0  →  lane centre is right of frame centre →  car must steer right
    """

    def __init__(self):
        # Bird's-eye output size
        self.bird_w = WIDTH
        self.bird_h = int(HEIGHT * (1.0 - ROI_TOP_RATIO))   # lower portion only
        self.mid    = self.bird_w // 2

        # Source quad uses FULL-FRAME coordinates
        src = np.float32(PERSP_SRC)

        # Destination: flat rectangle filling the bird's-eye canvas
        dst = np.float32([
            [0,            0],
            [self.bird_w,  0],
            [0,            self.bird_h],
            [self.bird_w,  self.bird_h],
        ])

        self.M    = cv2.getPerspectiveTransform(src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, src)

        # Per-lane position memory: (last_col, frames_since_seen)
        self._left_mem:  tuple[int, int] | None = None
        self._right_mem: tuple[int, int] | None = None

    # ------------------------------------------------------------------
    def process(self, frame: np.ndarray) -> tuple:
        """Process one RGB frame.

        Returns
        -------
        error : int | None
        debug : np.ndarray  — annotated bird's-eye image (RGB)
        """
        # 1. Bird's-eye warp on the FULL frame -----------------------
        bird = cv2.warpPerspective(frame, self.M, (self.bird_w, self.bird_h))

        # 2. White pixel mask (HSV-based) ----------------------------
        hsv   = cv2.cvtColor(bird, cv2.COLOR_RGB2HSV)
        mask  = cv2.inRange(hsv,
                            np.array(WHITE_HSV_LOW,  dtype=np.uint8),
                            np.array(WHITE_HSV_HIGH, dtype=np.uint8))

        # 3x3 kernel preserves thin tape lines (5x5 erodes them)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 3. Smooth + column histogram --------------------------------
        histogram = np.sum(mask, axis=0).astype(np.float32)
        # Gaussian smoothing bridges small tape gaps and kills isolated noise
        histogram = cv2.GaussianBlur(histogram.reshape(1, -1), (1, 31), 0).flatten()

        # 4. Peak finding with optional search window -----------------
        left_peak,  left_seen  = self._find_peak(
            histogram, 0, self.mid,
            self._left_mem[0]  if self._left_mem  else None,
        )
        right_peak, right_seen = self._find_peak(
            histogram, self.mid, self.bird_w,
            self._right_mem[0] if self._right_mem else None,
        )

        # --- Lane memory: trust last known position for N frames ----
        left_valid, right_valid = left_seen, right_seen

        if left_seen:
            self._left_mem = (left_peak, 0)
        elif self._left_mem is not None:
            col, age = self._left_mem
            if age < LANE_MEMORY_FRAMES:
                left_peak  = col
                left_valid = True
                self._left_mem = (col, age + 1)
            else:
                self._left_mem = None

        if right_seen:
            self._right_mem = (right_peak, 0)
        elif self._right_mem is not None:
            col, age = self._right_mem
            if age < LANE_MEMORY_FRAMES:
                right_peak  = col
                right_valid = True
                self._right_mem = (col, age + 1)
            else:
                self._right_mem = None

        # 5. Lane midpoint -------------------------------------------
        if left_valid and right_valid:
            lane_center = (left_peak + right_peak) // 2
        elif left_valid:
            lane_center = left_peak + ASSUMED_LANE_WIDTH // 2
        elif right_valid:
            lane_center = right_peak - ASSUMED_LANE_WIDTH // 2
        else:
            return None, self._blank_debug(bird, mask)

        lane_center = int(np.clip(lane_center, 0, self.bird_w - 1))
        error = self.mid - lane_center

        # 6. Debug overlay -------------------------------------------
        debug = cv2.addWeighted(bird, 0.6,
                                cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB), 0.4, 0)
        if left_valid:
            cv2.line(debug, (left_peak,  0), (left_peak,  self.bird_h), (0, 220, 0),  2)
        if right_valid:
            cv2.line(debug, (right_peak, 0), (right_peak, self.bird_h), (0, 220, 0),  2)
        cv2.line(debug, (lane_center, 0), (lane_center, self.bird_h), (255, 60,  0),  2)
        cv2.line(debug, (self.mid,    0), (self.mid,    self.bird_h), (  0, 80, 255),  1)
        cv2.putText(
            debug, f"err:{error:+d}px", (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 0), 2,
        )
        label = "L+R" if (left_valid and right_valid) else ("L only" if left_valid else "R only")
        cv2.putText(
            debug, label, (8, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 200, 200), 1,
        )

        return error, debug

    # ------------------------------------------------------------------
    def _find_peak(self, histogram: np.ndarray,
                   lo: int, hi: int,
                   last_known: int | None) -> tuple[int, bool]:
        """Find the weighted-centroid peak of *histogram* between [lo, hi).

        If *last_known* is set, restrict search to a window around it for
        stability.  Returns (peak_col, is_valid).
        """
        if last_known is not None:
            # Narrow search window around last known position
            w_lo = max(lo, last_known - LANE_SEARCH_WINDOW)
            w_hi = min(hi, last_known + LANE_SEARCH_WINDOW)
        else:
            w_lo, w_hi = lo, hi

        region = histogram[w_lo:w_hi]
        total  = float(region.sum())

        if total < MIN_LANE_SIGNAL:
            # Try full half before giving up (tape may have shifted a lot)
            region = histogram[lo:hi]
            total  = float(region.sum())
            if total < MIN_LANE_SIGNAL:
                return (last_known if last_known is not None else (lo + hi) // 2), False
            centroid = int(np.average(np.arange(lo, hi), weights=region))
        else:
            cols     = np.arange(w_lo, w_hi)
            centroid = int(np.average(cols, weights=region))

        return int(np.clip(centroid, lo, hi - 1)), True

    # ------------------------------------------------------------------
    def _blank_debug(self, bird: np.ndarray, mask: np.ndarray) -> np.ndarray:
        debug = cv2.addWeighted(bird, 0.6,
                                cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB), 0.4, 0)
        cv2.putText(
            debug, "NO LANE", (self.bird_w // 2 - 60, self.bird_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2,
        )
        return debug
