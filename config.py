# =============================================================================
# config.py  —  Single source of truth for all tuneable parameters
# =============================================================================

# --- Camera resolution ---------------------------------------------------
WIDTH  = 640
HEIGHT = 480

# --- Perspective / ROI ---------------------------------------------------
# Fraction of the frame height to keep (counted from the bottom).
# 0.55 means the top 45 % (sky/background) is discarded AFTER warping.
ROI_TOP_RATIO = 0.55

# Perspective-warp source quad — FULL-FRAME pixel coordinates.
# Order: top-left, top-right, bottom-left, bottom-right
# These define the trapezoidal road region the camera sees.
# Run calibrate.py to adjust these to your exact camera angle.
PERSP_SRC = [
    [160, 300],   # top-left
    [480, 300],   # top-right
    [0,   480],   # bottom-left
    [640, 480],   # bottom-right
]

# --- Lane detection ------------------------------------------------------
# Minimum column-histogram sum to accept a lane peak as valid.
MIN_LANE_SIGNAL = 200
# Assumed lane width in pixels when only one lane is visible
ASSUMED_LANE_WIDTH = 300

# HSV range for white lane detection.
WHITE_HSV_LOW  = (0,   0,  140)   # hue, sat, val  lower bound
WHITE_HSV_HIGH = (180, 80, 255)   # hue, sat, val  upper bound

# Frames a lane peak is trusted after it drops below MIN_LANE_SIGNAL
LANE_MEMORY_FRAMES = 25

# When a lane was recently seen, only search within this many pixels of
# the last known position (avoids latching onto the wrong line)
LANE_SEARCH_WINDOW = 120

# --- PD controller -------------------------------------------------------
KP        = 0.35   # proportional gain
KD        = 0.08   # derivative gain

# --- Motor speeds (0-100 %) ----------------------------------------------
BASE_SPEED = 55    # cruise speed when error = 0
MIN_SPEED  = 20    # floor so the car never stalls mid-curve
MAX_SPEED  = 80    # ceiling to avoid wheel slip
# Speed is reduced by  K_SPEED * |error|  pixels of deviation
K_SPEED    = 0.30

# Motor trim — compensates for mechanical imbalance between the two sides.
# Each value is a multiplier applied to that side's speed before sending to
# the H-bridge.  Default 1.0 = no correction.
#
#   Car drifts RIGHT on a straight  →  lower RIGHT_TRIM (e.g. 0.95)
#   Car drifts LEFT  on a straight  →  lower LEFT_TRIM  (e.g. 0.95)
LEFT_TRIM  = 1.0
RIGHT_TRIM = 1.0

# --- GPIO pins (BCM numbering) -------------------------------------------
RIGHT_IN1    = 17
RIGHT_IN2    = 27
LEFT_IN1     = 22
LEFT_IN2     = 23
LEFT_PWM_PIN  = 12
RIGHT_PWM_PIN = 13

# GPIO pin for the physical start button (BCM numbering).
# Press = start driving  (earns +50 bonus pts in competition)
START_BUTTON_PIN = 16

# --- Logger --------------------------------------------------------------
LOG_DURATION_SEC = 120
LOG_FILE         = "error_log.csv"

# --- Event detection -----------------------------------------------------
# ROI for traffic light / stop sign (upper part of the frame)
SIGNAL_ROI_TOP    = 0        # y start (pixels)
SIGNAL_ROI_BOTTOM = 200      # y end   (pixels)

# HSV: RED  (hue wraps, so two ranges are combined)
RED_HSV_LOW1  = (0,   120, 80)
RED_HSV_HIGH1 = (10,  255, 255)
RED_HSV_LOW2  = (160, 120, 80)
RED_HSV_HIGH2 = (180, 255, 255)

# HSV: GREEN
GREEN_HSV_LOW  = (40,  80, 60)
GREEN_HSV_HIGH = (90, 255, 255)

# Minimum contour area (px²) to accept a coloured blob as a real signal
SIGNAL_MIN_AREA  = 300   # traffic light blob

# How many distinct white horizontal strips = a crosswalk
CROSSWALK_MIN_STRIPES = 2

# Minimum detected lines in EACH diagonal direction (\  and  /) to confirm
# a railroad crossing X-pattern  (hemzemin geçit)
HEMZEMIN_DIAG_MIN_LINES = 2

# ROI for crosswalk / speed bump (lower part of the frame, near the car)
ROAD_ROI_TOP    = 300   # y start
ROAD_ROI_BOTTOM = 480   # y end

# State machine timing
CROSSWALK_WAIT_SEC   = 5.0   # pause at crosswalk (yaya geçidi) — rule: ≥5 s
HEMZEMIN_WAIT_SEC    = 5.0   # pause at railroad crossing — rule: ≥5 s
SPEED_BUMP_SLOW_SEC  = 1.5   # duration of speed reduction over bump
SPEED_BUMP_SPEED     = 25    # % speed while crossing bump
# Debounce: event must be seen this many consecutive frames before acting
EVENT_DEBOUNCE_FRAMES = 6

# --- Orange obstacle car  (turuncu araç, 20×30×25 cm) ----------------------
# HSV range to detect the orange car in the road ROI
ORANGE_HSV_LOW  = (5,  140, 80)
ORANGE_HSV_HIGH = (25, 255, 255)
ORANGE_MIN_AREA = 1500   # px² minimum blob size to trigger

# --- Dead-end detection  (çıkmaz yol) -------------------------------------
# Method 1 — blocking object: large non-road colored blob in center road ROI
DEAD_END_MIN_AREA   = 2000   # px² of any strongly-colored obstacle in center
# Center road ROI for dead-end object detection
DEAD_END_ROI_LEFT   = 200    # x start (leaving margins outside)
DEAD_END_ROI_RIGHT  = 440    # x end
DEAD_END_ROI_TOP    = 200    # y start
DEAD_END_ROI_BOTTOM = 320    # y end

# Method 2 — lane termination: white pixels vanish on BOTH sides in the
# forward-looking zone (y: SIGNAL_ROI_BOTTOM → ROAD_ROI_TOP, full width).
# Triggers only when the near zone still has white (we are on a road).
DEAD_END_FWD_WHITE_MAX  = 500    # max white px per left/right half → "lane absent ahead"
DEAD_END_NEAR_WHITE_MIN = 2000   # min white px in near (ROAD_ROI) zone → "on road now"

# --- Overtaking  (sollama) ------------------------------------------------
OVERTAKING_STEER_BIAS = 60   # px of deliberate error to steer left for lane change
OVERTAKING_CROSS_SEC  = 1.2  # seconds to hold the steer bias (cross over)
OVERTAKING_PASS_SEC   = 2.5  # seconds to drive past the obstacle (in left lane)
OVERTAKING_RETURN_SEC = 1.2  # seconds to steer right back to original lane
OVERTAKING_SPEED      = 40   # % speed during overtaking manoeuvre

# --- Parking  (park etme) -------------------------------------------------
# Target is ALWAYS the red slot (confirmed in official rules PDF)
PARKING_HSV_LOW1  = (0,   120, 80)
PARKING_HSV_HIGH1 = (10,  255, 255)
PARKING_HSV_LOW2  = (160, 120, 80)
PARKING_HSV_HIGH2 = (180, 255, 255)
PARKING_MIN_AREA  = 3000   # px² — minimum red blob area while steering inside slot
PARKING_TRIGGER_AREA = 6000  # px² — larger threshold to auto-enter PARKING state
PARKING_ROI_TOP   = 240    # y: look in lower half of frame for parking slots
PARKING_SPEED     = 30     # % speed while parking
PARKING_CENTER_TOL = 40    # px from frame center — "good enough" to stop
