# ============================================================
#  mouse_controller.py  —  Smoothed mouse controller (v2)
# ============================================================
"""
Improvements over v1
---------------------
* Adaptive smoothing: more smoothing when hand moves slowly,
  less when it moves fast (feels both stable AND responsive).
* Dead-zone: tiny hand trembles don't move the cursor at all.
* Velocity-clamping: prevents cursor teleporting on lost frames.
* Scroll uses normalised wrist-Y delta (no fixed pixel values).
* All cooldowns driven by a single tick() call per frame.
"""

from collections import deque
import math
import pyautogui
import numpy as np
import config

pyautogui.PAUSE    = 0
pyautogui.FAILSAFE = False  # disabled — corner-safe clamp below replaces this

# Dead-zone: ignore hand movements smaller than this (normalised units)
_DEADZONE = 0.004

# Keep cursor this many pixels away from every screen edge.
# Prevents PyAutoGUI FailSafe and Windows taskbar mis-clicks.
_EDGE_MARGIN = 20


class MouseController:
    """Maps hand coordinates to smooth OS cursor events."""

    def __init__(self, frame_w: int, frame_h: int,
                 reduction: int = config.FRAME_REDUCTION) -> None:
        self.fw  = frame_w
        self.fh  = frame_h
        self.red = reduction
        self.sw, self.sh = pyautogui.size()

        # Usable frame region
        self._ux = frame_w - 2 * reduction
        self._uy = frame_h - 2 * reduction

        # Smoothing buffers
        self._buf_x: deque[float] = deque(maxlen=config.MOVING_AVG_BUFFER)
        self._buf_y: deque[float] = deque(maxlen=config.MOVING_AVG_BUFFER)
        self._sx = float(self.sw / 2)   # smoothed screen x
        self._sy = float(self.sh / 2)   # smoothed screen y
        self._prev_nx: float | None = None   # previous normalised x
        self._prev_ny: float | None = None

        # Pre-fill smoothing buffer with screen-centre so the first
        # moveTo does not jump from (0,0) to wherever the hand is.
        cx, cy = float(self.sw / 2), float(self.sh / 2)
        for _ in range(config.MOVING_AVG_BUFFER):
            self._buf_x.append(cx)
            self._buf_y.append(cy)

        # Scroll
        self._scroll_ref_y: float | None = None

        # Cooldown counters (decremented each tick)
        self._cd_left   = 0
        self._cd_right  = 0
        self._cd_scroll = 0

    # ── Cursor movement ──────────────────────────────────────
    def move(self, norm_x: float, norm_y: float) -> tuple[float, float]:
        """
        Move cursor to position (norm_x, norm_y) in [0,1] normalised
        frame space, mapping through the active control region.
        Returns final smoothed (screen_x, screen_y).
        """
        # 1. Dead-zone — ignore micro-trembles
        if self._prev_nx is not None:
            dx = norm_x - self._prev_nx
            dy = norm_y - self._prev_ny
            if math.hypot(dx, dy) < _DEADZONE:
                # Still move to maintain smooth drift suppression
                norm_x = self._prev_nx
                norm_y = self._prev_ny

        self._prev_nx = norm_x
        self._prev_ny = norm_y

        # 2. Map normalised [0,1] → screen coords via control region
        # Clamp first so hand touching the edges maps to screen edges
        r       = self.red
        px      = norm_x * self.fw
        py      = norm_y * self.fh
        px      = max(r, min(px, self.fw - r))
        py      = max(r, min(py, self.fh - r))
        scr_x   = (px - r) / (self.fw - 2 * r) * self.sw
        scr_y   = (py - r) / (self.fh - 2 * r) * self.sh

        # 3. Moving-average pre-filter
        self._buf_x.append(scr_x)
        self._buf_y.append(scr_y)
        avg_x = float(np.mean(self._buf_x))
        avg_y = float(np.mean(self._buf_y))

        # 4. Adaptive EMA: move faster when hand moves fast
        vel = math.hypot(avg_x - self._sx, avg_y - self._sy)
        # α rises from base to 0.55 as velocity increases (pixels/frame)
        alpha = min(0.55, config.SMOOTHING_ALPHA + vel * 0.0012)
        self._sx = alpha * avg_x + (1 - alpha) * self._sx
        self._sy = alpha * avg_y + (1 - alpha) * self._sy

        # 5. Velocity clamp (prevent cursor teleport on tracking hiccup)
        MAX_JUMP = 180   # pixels per frame
        dx_final = self._sx - pyautogui.position()[0]
        dy_final = self._sy - pyautogui.position()[1]
        dist = math.hypot(dx_final, dy_final)
        if dist > MAX_JUMP:
            scale    = MAX_JUMP / dist
            self._sx = pyautogui.position()[0] + dx_final * scale
            self._sy = pyautogui.position()[1] + dy_final * scale

        # Clamp away from screen edges (avoids FailSafe corners
        # and Windows taskbar mis-clicks)
        safe_x = max(_EDGE_MARGIN, min(int(self._sx), self.sw - _EDGE_MARGIN))
        safe_y = max(_EDGE_MARGIN, min(int(self._sy), self.sh - _EDGE_MARGIN))
        pyautogui.moveTo(safe_x, safe_y)
        return self._sx, self._sy

    # ── Clicks ───────────────────────────────────────────────
    def left_click(self) -> bool:
        if self._cd_left > 0:
            return False
        pyautogui.click()
        self._cd_left = config.CLICK_COOLDOWN_FRAMES
        return True

    def right_click(self) -> bool:
        if self._cd_right > 0:
            return False
        pyautogui.rightClick()
        self._cd_right = config.CLICK_COOLDOWN_FRAMES
        return True

    def double_click(self) -> bool:
        if self._cd_left > 0:
            return False
        pyautogui.doubleClick()
        self._cd_left = config.CLICK_COOLDOWN_FRAMES * 2
        return True

    # ── Scroll ───────────────────────────────────────────────
    def scroll(self, norm_y: float) -> int:
        """Scroll based on normalised vertical wrist movement."""
        if self._scroll_ref_y is None:
            self._scroll_ref_y = norm_y
            return 0

        delta = self._scroll_ref_y - norm_y   # up = positive
        # Update reference with a slow follow so extended scrolling works
        self._scroll_ref_y = self._scroll_ref_y * 0.92 + norm_y * 0.08

        if abs(delta) < config.SCROLL_DEADZONE:
            return 0

        # Convert normalised delta → scroll clicks
        clicks = int(delta * config.SCROLL_SENSITIVITY)
        if clicks != 0 and self._cd_scroll == 0:
            pyautogui.scroll(clicks)
            self._cd_scroll = 2
        return clicks

    def reset_scroll_ref(self):
        self._scroll_ref_y = None

    # ── Per-frame tick ───────────────────────────────────────
    def tick(self):
        """Call once per frame to decrement all cooldowns."""
        if self._cd_left   > 0: self._cd_left   -= 1
        if self._cd_right  > 0: self._cd_right  -= 1
        if self._cd_scroll > 0: self._cd_scroll -= 1

    @property
    def smooth_pos(self):
        return self._sx, self._sy