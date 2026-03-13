# =============================================================================
# logger.py  —  Real-time error logger with CSV export and stability report
# =============================================================================
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from config import LOG_DURATION_SEC, LOG_FILE


class ErrorLogger:
    """Logs lateral pixel errors during a run and produces a stability report.

    Usage
    -----
    logger = ErrorLogger()
    while running:
        logger.update(error)   # pass None for lost-lane frames
    logger.finish()            # force export even before duration expires
    """

    def __init__(
        self,
        duration_sec: float = LOG_DURATION_SEC,
        export_file: str = LOG_FILE,
    ):
        self.duration    = duration_sec
        self.export_file = Path(export_file)
        self.start_time  = time.time()
        self.finished    = False

        self._errors:     list[float] = []
        self._timestamps: list[float] = []
        self._lost:       int         = 0   # frames where error was None

    # ------------------------------------------------------------------
    def update(self, error) -> None:
        """Record one frame's error value.  Pass None for lost-lane frames."""
        if self.finished:
            return

        now = time.time()
        if error is None:
            self._lost += 1
            error = 0.0          # record as zero for statistics

        self._errors.append(float(error))
        self._timestamps.append(now - self.start_time)

        if now - self.start_time >= self.duration:
            self.finish()

    # ------------------------------------------------------------------
    def finish(self) -> None:
        """Finalise logging, print the report, and export to CSV."""
        if self.finished:
            return
        self.finished = True
        self._report()
        self._export_csv()

    # ------------------------------------------------------------------
    def _report(self) -> None:
        if not self._errors:
            print("[Logger] No data collected.")
            return

        arr         = np.array(self._errors)
        total       = len(arr)
        mean        = np.mean(arr)
        std         = np.std(arr)
        max_abs     = np.max(np.abs(arr))
        lost_pct    = 100.0 * self._lost / total if total else 0.0
        run_secs    = self._timestamps[-1] if self._timestamps else 0
        fps_avg     = total / run_secs if run_secs > 0 else 0

        print()
        print("======================================")
        print("        LANE-FOLLOW STABILITY REPORT ")
        print("======================================")
        print(f"  Date/time  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Duration   : {run_secs:.1f} s")
        print(f"  Frames     : {total}  ({fps_avg:.1f} fps avg)")
        print(f"  Lost-lane  : {self._lost} frames  ({lost_pct:.1f} %)")
        print(f"  Mean error : {mean:+.2f} px  (bias)")
        print(f"  Std dev    : {std:.2f} px")
        print(f"  Max |error|: {max_abs:.2f} px")
        print(f"  CSV saved  : {self.export_file}")
        print("======================================")
        print()

    # ------------------------------------------------------------------
    def _export_csv(self) -> None:
        with open(self.export_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "time_s", "error_px"])
            for i, (t, e) in enumerate(zip(self._timestamps, self._errors)):
                writer.writerow([i, f"{t:.4f}", f"{e:.1f}"])
