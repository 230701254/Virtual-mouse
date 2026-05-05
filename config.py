# ============================================================
#  config.py  —  Virtual Mouse  (v2 — improved)
# ============================================================

# ── Camera ──────────────────────────────────────────────────
CAMERA_INDEX        = 0
FRAME_WIDTH         = 640
FRAME_HEIGHT        = 480
TARGET_FPS          = 60

# ── Active Control Region ───────────────────────────────────
# Margin (px) trimmed from each edge of the frame to create the
# active control zone.  Smaller = larger zone (easier to reach
# screen edges).  20–30 px leaves almost the full frame usable.
FRAME_REDUCTION     = 80          # increased for higher sensitivity

# ── Smoothing ───────────────────────────────────────────────
# Primary EMA factor  (0 < α ≤ 1)
#   Lower → smoother but more lag.  0.25 is a good balance.
SMOOTHING_ALPHA     = 0.15

# Moving-average window for pre-smoothing (kills high-freq jitter)
MOVING_AVG_BUFFER   = 10

# ── Gesture Thresholds ──────────────────────────────────────
# All distances are in NORMALISED units (0–1 range, relative to
# hand size) so they scale automatically with distance-to-camera.

# LEFT CLICK  — index + middle tips pinch together
LEFT_CLICK_DIST     = 0.055       # normalised distance

# RIGHT CLICK — index + thumb tips pinch together
RIGHT_CLICK_DIST    = 0.060

# DOUBLE CLICK — same pinch as left-click, held for N frames
DOUBLE_CLICK_FRAMES = 20          # hold frames before double-click fires

# SCROLL — two-finger raise + vertical wrist movement
SCROLL_SENSITIVITY  = 800         # pixels of wrist-delta per scroll line
SCROLL_DEADZONE     = 0.008       # normalised dead-zone (ignore micro-movements)

# ── Debounce / Cooldown ─────────────────────────────────────
GESTURE_DEBOUNCE_FRAMES = 4       # frames a gesture must persist to fire
CLICK_COOLDOWN_FRAMES   = 22      # frames between clicks of the same type

# ── MediaPipe ───────────────────────────────────────────────
MP_MAX_HANDS            = 1
MP_DETECTION_CONFIDENCE = 0.70
MP_TRACKING_CONFIDENCE  = 0.60

# ── UI ──────────────────────────────────────────────────────
SHOW_LANDMARKS      = True
SHOW_CONTROL_BOX    = True
SHOW_FPS            = True
SHOW_GESTURE_LABEL  = True
SHOW_GESTURE_GUIDE  = True        # show gesture cheat-sheet panel

# BGR colour palette
COLOR_BOX           = ( 50, 220, 120)  # control zone border
COLOR_LANDMARK_DOT  = (255, 130,  50)  # landmark dots
COLOR_LANDMARK_LINE = (120,  65,  25)  # skeleton lines
COLOR_GESTURE       = (  0, 255, 230)  # gesture label
COLOR_FPS           = (130, 255,  80)  # FPS text
COLOR_CURSOR_RING   = (  0, 255, 180)  # index-tip ring
COLOR_CLICK_FLASH   = (  0, 200, 255)  # flash on click
COLOR_GUIDE_BG      = ( 18,  18,  25)  # guide panel background

# ── Keys ────────────────────────────────────────────────────
TOGGLE_KEY  = ord('p')   # pause / resume
QUIT_KEY    = 27         # ESC