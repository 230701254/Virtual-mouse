# ============================================================
#  main.py  —  Virtual Mouse  v2  (improved gestures + UX)
# ============================================================
"""
Run:   python main.py
Keys:  P = pause/resume   ESC = quit

GESTURE REFERENCE
─────────────────────────────────────────────────────────────
  ☝  Index finger only          →  MOVE cursor
  ✌  Index+Middle pinch         →  LEFT CLICK  (tips close)
  🤏  Thumb+Index pinch          →  RIGHT CLICK (tips close)
  ✌  Index+Middle up (spread)   →  SCROLL  (move hand up/down)
  ✌  Index+Middle pinch HOLD    →  DOUBLE CLICK (hold ~0.7s)
  ✊  Fist / palm                →  IDLE  (cursor freezes)
─────────────────────────────────────────────────────────────
"""

import time, sys
import cv2
import numpy as np

_T0 = time.perf_counter()   # monotonic reference for MediaPipe timestamps

import config
from hand_tracker     import (HandTracker,
                               IDX_TIP, MID_TIP, THUMB_TIP,
                               IDX_PIP, MID_PIP, WRIST)
from mouse_controller import MouseController

# ── Gesture labels ───────────────────────────────────────────
G_IDLE    = "IDLE"
G_MOVE    = "MOVE"
G_LCLICK  = "LEFT CLICK"
G_RCLICK  = "RIGHT CLICK"
G_DCLICK  = "DOUBLE CLICK"
G_SCROLL  = "SCROLL"
G_PAUSED  = "PAUSED"


# ============================================================
class GestureDebouncer:
    """Requires a gesture to persist N frames before it's confirmed."""
    def __init__(self, n: int = config.GESTURE_DEBOUNCE_FRAMES):
        self._n, self._cur, self._cnt = n, None, 0

    def update(self, g: str) -> str | None:
        if g == self._cur:
            self._cnt += 1
        else:
            self._cur, self._cnt = g, 1
        return self._cur if self._cnt >= self._n else None

    def reset(self):
        self._cur, self._cnt = None, 0


# ============================================================
class FPSCounter:
    def __init__(self, window=24):
        self._t = []
        self._w = window

    def tick(self) -> float:
        now = time.perf_counter()
        self._t.append(now)
        if len(self._t) > self._w:
            self._t.pop(0)
        if len(self._t) < 2:
            return 0.0
        span = self._t[-1] - self._t[0]
        return (len(self._t) - 1) / span if span > 0 else 0.0


# ============================================================
def classify_gesture(fingers, lms, tracker) -> str:
    """
    Robust gesture classifier using NORMALISED distances.

    Priority order:
      1. Pinch (index+middle tips) → LEFT CLICK / DOUBLE CLICK
      2. Pinch (thumb+index tips)  → RIGHT CLICK
      3. Two fingers spread up     → SCROLL
      4. Index only up             → MOVE
      5. Everything else           → IDLE
    """
    thumb, idx, mid, rng, pnk = fingers

    # Normalised pinch distances (scale-invariant!)
    lc_dist = tracker.norm_distance(lms, IDX_TIP, MID_TIP)
    rc_dist = tracker.norm_distance(lms, THUMB_TIP, IDX_TIP)

    # ── Left / Double click ──────────────────────────────────
    # Both index+middle must be raised AND tips close
    if idx and mid and lc_dist < config.LEFT_CLICK_DIST:
        return G_LCLICK

    # ── Right click ──────────────────────────────────────────
    # Thumb+index pinch, middle must be DOWN to avoid conflict
    if idx and thumb and not mid and rc_dist < config.RIGHT_CLICK_DIST:
        return G_RCLICK

    # ── Scroll ───────────────────────────────────────────────
    # Index + middle both UP and spread apart (not pinching),
    # ring + pinky must be down
    if idx and mid and not rng and not pnk:
        if lc_dist >= config.LEFT_CLICK_DIST:  # spread = not clicking
            return G_SCROLL

    # ── Move ─────────────────────────────────────────────────
    # Only index up; middle, ring, pinky all down
    if idx and not mid and not rng and not pnk:
        # Freeze cursor if thumb is moving in for a right click
        if rc_dist > config.RIGHT_CLICK_DIST * 1.5:
            return G_MOVE

    return G_IDLE


# ============================================================
# HUD drawing helpers
# ============================================================

# Gesture → (display text, BGR colour)
_GESTURE_STYLE = {
    G_IDLE:   (G_IDLE,         (120, 120, 120)),
    G_MOVE:   (G_MOVE,         (  0, 230, 100)),
    G_LCLICK: ("LEFT CLICK",   ( 40, 220, 255)),
    G_RCLICK: ("RIGHT CLICK",  (255, 160,  40)),
    G_DCLICK: ("DOUBLE CLICK", ( 40, 100, 255)),
    G_SCROLL: ("SCROLL",       (200, 100, 255)),
    G_PAUSED: ("PAUSED",       ( 80,  80, 220)),
}

# Gesture guide (shown in right panel)
_GUIDE_LINES = [
    ("GESTURES", None),
    ("", None),
    ("☝  Index only",   (  0, 230, 100)),
    ("   → MOVE",       (160, 160, 160)),
    ("", None),
    ("✌  Idx+Mid pinch",(  40, 220, 255)),
    ("   → LEFT CLICK", (160, 160, 160)),
    ("", None),
    ("🤏  Thumb+Idx",    (255, 160,  40)),
    ("   → RIGHT CLICK",(160, 160, 160)),
    ("", None),
    ("✌  2 fingers up", (200, 100, 255)),
    ("   → SCROLL",     (160, 160, 160)),
    ("", None),
    ("[P]  Pause",       (180, 180,  80)),
    ("[ESC] Quit",       (180, 180,  80)),
]

def _alpha_rect(frame, x1, y1, x2, y2, color, alpha=0.55):
    """Draw a semi-transparent filled rectangle."""
    sub  = frame[y1:y2, x1:x2]
    rect = np.full_like(sub, color)
    cv2.addWeighted(rect, alpha, sub, 1 - alpha, 0, sub)
    frame[y1:y2, x1:x2] = sub


def draw_hud(
    frame, gesture_label, fps, tracking_active,
    cursor_px, cursor_py, click_flash, lm_click_midpoint
):
    h, w = frame.shape[:2]
    r    = config.FRAME_REDUCTION

    # ── Active zone box ──────────────────────────────────────
    if config.SHOW_CONTROL_BOX:
        # Outer glow effect (draw slightly larger rect first)
        cv2.rectangle(frame, (r-3, r-3), (w-r+3, h-r+3),
                      tuple(c//3 for c in config.COLOR_BOX), 1)
        cv2.rectangle(frame, (r, r), (w-r, h-r),
                      config.COLOR_BOX, 2)

    # ── Cursor ring on index fingertip ───────────────────────
    if cursor_px is not None and tracking_active:
        ring_color = config.COLOR_CLICK_FLASH if click_flash else config.COLOR_CURSOR_RING
        ring_r     = 14 if click_flash else 10
        cv2.circle(frame, (cursor_px, cursor_py), ring_r, ring_color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cursor_px, cursor_py), 3,      ring_color, cv2.FILLED)
        # Click midpoint indicator
        if click_flash and lm_click_midpoint:
            mx, my = lm_click_midpoint
            cv2.line(frame, (cursor_px, cursor_py), (mx, my),
                     config.COLOR_CLICK_FLASH, 1, cv2.LINE_AA)
            cv2.circle(frame, (mx, my), 6, config.COLOR_CLICK_FLASH, cv2.FILLED)

    # ── Gesture badge (bottom-left) ──────────────────────────
    if config.SHOW_GESTURE_LABEL:
        label = gesture_label if tracking_active else G_PAUSED
        text, color = _GESTURE_STYLE.get(label, (label, (200,200,200)))
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2
        (tw, th), _ = cv2.getTextSize(f"  {text}  ", font, scale, thick)
        bx1, by2 = r, h - r
        bx2, by1 = bx1 + tw + 16, by2 - th - 16
        # Flash border on click
        if click_flash:
            cv2.rectangle(frame, (bx1-3, by1-3), (bx2+3, by2+3),
                          config.COLOR_CLICK_FLASH, 3)
        _alpha_rect(frame, bx1, by1, bx2, by2, (10,10,10), alpha=0.70)
        cv2.putText(frame, f"  {text}  ", (bx1+4, by2-8),
                    font, scale, color, thick, cv2.LINE_AA)

    # ── FPS (top-right) ──────────────────────────────────────
    if config.SHOW_FPS:
        ft = f"FPS {fps:.0f}"
        cv2.putText(frame, ft, (w-90, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    config.COLOR_FPS, 2, cv2.LINE_AA)

    # ── Gesture guide panel (right side) ────────────────────
    if config.SHOW_GESTURE_GUIDE:
        pw  = 165   # panel width
        px1 = w - pw - 4
        px2 = w - 4
        py1 = r + 36
        line_h = 20
        py2 = py1 + len(_GUIDE_LINES) * line_h + 12
        _alpha_rect(frame, px1, py1, px2, min(py2, h-r), (10,10,10), alpha=0.65)
        cv2.rectangle(frame, (px1, py1), (px2, min(py2, h-r)),
                      (60, 60, 60), 1)
        for i, (txt, col) in enumerate(_GUIDE_LINES):
            if not txt:
                continue
            cy = py1 + 14 + i * line_h
            if cy > h - r - 6:
                break
            is_header = (txt == "GESTURES")
            c  = col if col else (200, 200, 200)
            sc = 0.52 if not is_header else 0.56
            th = 2 if is_header else 1
            cv2.putText(frame, txt, (px1 + 6, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, sc, c, th, cv2.LINE_AA)

    # ── Key hint (top-left) ──────────────────────────────────
    cv2.putText(frame, "[P] Pause  [ESC] Quit", (r + 4, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140,140,140), 1, cv2.LINE_AA)

    return frame


# ============================================================
def main():
    # ── Camera ───────────────────────────────────────────────
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam. Check CAMERA_INDEX in config.py")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          config.TARGET_FPS)

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera {fw}×{fh}  |  P=pause  ESC=quit")

    # ── Modules ──────────────────────────────────────────────
    tracker    = HandTracker()
    controller = MouseController(fw, fh)
    debouncer  = GestureDebouncer()
    fps_ctr    = FPSCounter()

    # ── State ────────────────────────────────────────────────
    tracking_active   = True
    current_gesture   = G_IDLE

    # Double-click tracking: count frames while left-click pinch held
    lclick_hold_frames = 0
    double_click_fired = False

    # Scroll state
    was_scrolling = False

    # Visual feedback
    click_flash_frames    = 0    # frames remaining for click flash
    lm_click_mid          = None # pixel midpoint of pinching fingers

    # ── Loop ─────────────────────────────────────────────────
    while True:
        ok, raw = cap.read()
        if not ok:
            continue

        raw = cv2.flip(raw, 1)   # mirror — feels natural
        fps = fps_ctr.tick()
        ts  = int((time.perf_counter() - _T0) * 1000)

        frame, lms = tracker.process(raw, ts)

        cursor_px = cursor_py = None
        current_gesture = G_IDLE
        click_flash = click_flash_frames > 0
        if click_flash_frames > 0:
            click_flash_frames -= 1

        controller.tick()   # decrement cooldowns

        if lms and tracking_active:
            fingers    = tracker.fingers_up(lms)
            raw_g      = classify_gesture(fingers, lms, tracker)
            stable_g   = debouncer.update(raw_g)
            current_gesture = stable_g or raw_g

            # Cursor tip = index fingertip pixel
            cursor_px = lms[IDX_TIP]["px"]
            cursor_py = lms[IDX_TIP]["py"]

            # ── Dispatch gestures ────────────────────────────
            if stable_g == G_MOVE:
                controller.move(lms[IDX_TIP]["x"], lms[IDX_TIP]["y"])
                lclick_hold_frames = 0
                double_click_fired = False
                was_scrolling      = False
                controller.reset_scroll_ref()

            elif stable_g == G_LCLICK:
                # Move to midpoint of pinching fingers for accuracy
                mx = (lms[IDX_TIP]["x"] + lms[MID_TIP]["x"]) / 2
                my = (lms[IDX_TIP]["y"] + lms[MID_TIP]["y"]) / 2
                controller.move(mx, my)
                lm_click_mid = (lms[MID_TIP]["px"], lms[MID_TIP]["py"])

                lclick_hold_frames += 1
                was_scrolling = False

                if not double_click_fired:
                    if lclick_hold_frames >= config.DOUBLE_CLICK_FRAMES:
                        # Held long enough → double click
                        if controller.double_click():
                            current_gesture    = G_DCLICK
                            double_click_fired = True
                            click_flash_frames = 8
                            print("[GESTURE] Double Click")
                    elif lclick_hold_frames == 1:
                        # First frame of pinch → single click
                        if controller.left_click():
                            click_flash_frames = 6
                            print("[GESTURE] Left Click")

            elif stable_g == G_RCLICK:
                was_scrolling      = False
                lclick_hold_frames = 0
                double_click_fired = False
                if controller.right_click():
                    click_flash_frames = 6
                    print("[GESTURE] Right Click")

            elif stable_g == G_SCROLL:
                lclick_hold_frames = 0
                double_click_fired = False
                if not was_scrolling:
                    controller.reset_scroll_ref()
                    was_scrolling = True
                # Use wrist y for scroll (stable reference point)
                controller.scroll(lms[WRIST]["y"])

            else:   # IDLE
                lclick_hold_frames = 0
                double_click_fired = False
                was_scrolling      = False

        elif not tracking_active:
            current_gesture    = G_PAUSED
            lclick_hold_frames = 0
            debouncer.reset()

        # ── HUD ──────────────────────────────────────────────
        frame = draw_hud(
            frame,
            gesture_label      = current_gesture,
            fps                = fps,
            tracking_active    = tracking_active,
            cursor_px          = cursor_px,
            cursor_py          = cursor_py,
            click_flash        = click_flash,
            lm_click_midpoint  = lm_click_mid,
        )

        cv2.imshow("Virtual Mouse  |  P=Pause  ESC=Quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == config.QUIT_KEY:
            break
        elif key == config.TOGGLE_KEY:
            tracking_active = not tracking_active
            print(f"[INFO] Tracking {'RESUMED' if tracking_active else 'PAUSED'}")

    tracker.release()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Exited cleanly.")


if __name__ == "__main__":
    main()