# ============================================================
#  hand_tracker.py  —  MediaPipe 0.10+ Tasks API wrapper (v2)
# ============================================================
"""
Improvements over v1
---------------------
* Normalised landmark distances → scale-invariant thresholds
  (gestures work the same whether hand is close or far from camera)
* z-depth (landmark.z) exposed for future use
* Cleaner finger-up logic using PIP joints (more robust)
* Wrist-position exposed for scroll anchor
* Coloured skeleton: each finger group a different hue
"""

import math
import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp

import config
from mediapipe.tasks.python.core.base_options      import BaseOptions
from mediapipe.tasks.python.vision                 import (
    HandLandmarker, HandLandmarkerOptions, RunningMode,
)
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections
from mediapipe.tasks.python.vision.drawing_utils   import DrawingSpec

# ── Model download ───────────────────────────────────────────
_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

def _ensure_model() -> str:
    if os.path.exists(_MODEL_PATH) and os.path.getsize(_MODEL_PATH) > 100_000:
        return _MODEL_PATH
    print("[INFO] Downloading hand_landmarker.task (~6 MB) — first run only…")
    try:
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print(f"[INFO] Model saved → {_MODEL_PATH}")
    except Exception as exc:
        if os.path.exists(_MODEL_PATH):
            os.remove(_MODEL_PATH)
        raise RuntimeError(
            f"\n[ERROR] Model download failed.\n  URL: {_MODEL_URL}\n  {exc}\n"
            "  Download manually and place as 'hand_landmarker.task' next to main.py."
        ) from exc
    return _MODEL_PATH


# ── Landmark index constants ─────────────────────────────────
#  MediaPipe 21-point hand topology
WRIST     = 0
THUMB_CMC = 1;  THUMB_MCP = 2;  THUMB_IP = 3;   THUMB_TIP = 4
IDX_MCP   = 5;  IDX_PIP   = 6;  IDX_DIP  = 7;   IDX_TIP   = 8
MID_MCP   = 9;  MID_PIP   =10;  MID_DIP  =11;   MID_TIP   =12
RNG_MCP   =13;  RNG_PIP   =14;  RNG_DIP  =15;   RNG_TIP   =16
PNK_MCP   =17;  PNK_PIP   =18;  PNK_DIP  =19;   PNK_TIP   =20

# Convenience dicts (kept for compatibility with main.py)
TIP = {"thumb": THUMB_TIP, "index": IDX_TIP,
       "middle": MID_TIP,  "ring": RNG_TIP, "pinky": PNK_TIP}
PIP = {"index": IDX_PIP, "middle": MID_PIP,
       "ring":  RNG_PIP, "pinky":  PNK_PIP}
MCP = {"index": IDX_MCP, "middle": MID_MCP,
       "ring":  RNG_MCP, "pinky":  PNK_MCP}

# ── Finger-group connection colours (BGR) ────────────────────
_FINGER_COLORS = {
    "thumb":  (180,  80, 255),
    "index":  ( 80, 200, 255),
    "middle": ( 80, 255, 150),
    "ring":   (255, 180,  80),
    "pinky":  (255,  80, 150),
    "palm":   (160, 160, 160),
}
_CONN_COLOR_MAP: dict[tuple[int,int], tuple[int,int,int]] = {}
def _build_color_map():
    groups = {
        "thumb":  [(0,1),(1,2),(2,3),(3,4)],
        "index":  [(5,6),(6,7),(7,8)],
        "middle": [(9,10),(10,11),(11,12)],
        "ring":   [(13,14),(14,15),(15,16)],
        "pinky":  [(17,18),(18,19),(19,20)],
        "palm":   [(0,5),(5,9),(9,13),(13,17),(0,17)],
    }
    for name, pairs in groups.items():
        for a, b in pairs:
            _CONN_COLOR_MAP[(a,b)] = _FINGER_COLORS[name]
            _CONN_COLOR_MAP[(b,a)] = _FINGER_COLORS[name]
_build_color_map()


class HandTracker:
    """Wraps MediaPipe Tasks HandLandmarker for frame-by-frame detection."""

    def __init__(self) -> None:
        model = _ensure_model()
        opts  = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model),
            running_mode=RunningMode.VIDEO,
            num_hands=config.MP_MAX_HANDS,
            min_hand_detection_confidence=config.MP_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MP_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MP_TRACKING_CONFIDENCE,
        )
        self._det  = HandLandmarker.create_from_options(opts)
        self._conn = HandLandmarksConnections.HAND_CONNECTIONS

    # ── Main processing call ─────────────────────────────────
    def process(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: int,
    ) -> tuple[np.ndarray, list | None]:
        """
        Returns (annotated_bgr, norm_landmarks | None).

        norm_landmarks : list of 21 dicts with keys
            x, y   — normalised [0,1] coords
            px, py — pixel coords (int)
            z      — relative depth (smaller = closer to camera)
        """
        h, w  = bgr_frame.shape[:2]
        rgb   = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mpi   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res   = self._det.detect_for_video(mpi, timestamp_ms)

        out   = bgr_frame.copy()
        lms   = None

        if res.hand_landmarks:
            raw = res.hand_landmarks[0]
            lms = [
                {"x": lm.x, "y": lm.y, "z": lm.z or 0.0,
                 "px": int(lm.x * w), "py": int(lm.y * h)}
                for lm in raw
            ]
            if config.SHOW_LANDMARKS:
                self._draw(out, lms)
        return out, lms

    # ── Drawing ──────────────────────────────────────────────
    def _draw(self, frame, lms):
        # Coloured per-finger connections
        for conn in self._conn:
            a, b   = conn.start, conn.end
            color  = _CONN_COLOR_MAP.get((a, b), (160, 160, 160))
            pa     = (lms[a]["px"], lms[a]["py"])
            pb     = (lms[b]["px"], lms[b]["py"])
            cv2.line(frame, pa, pb, color, 2, cv2.LINE_AA)
        # Landmark dots
        for lm in lms:
            cv2.circle(frame, (lm["px"], lm["py"]), 4,
                       config.COLOR_LANDMARK_DOT, cv2.FILLED)
            cv2.circle(frame, (lm["px"], lm["py"]), 4,
                       (255, 255, 255), 1)

    # ── Finger state ─────────────────────────────────────────
    @staticmethod
    def fingers_up(lms: list) -> list[bool]:
        """
        [thumb, index, middle, ring, pinky] — True = extended.
        Uses PIP joint comparison for fingers (more robust than MCP).
        Thumb uses horizontal comparison vs its MCP.
        """
        if not lms or len(lms) < 21:
            return [False] * 5
        # Thumb: tip.x < mcp.x (mirrored/selfie view)
        thumb = lms[THUMB_TIP]["x"] < lms[THUMB_MCP]["x"]
        # Fingers: tip.y < pip.y  (y increases downward)
        idx   = lms[IDX_TIP]["y"]  < lms[IDX_PIP]["y"]
        mid   = lms[MID_TIP]["y"]  < lms[MID_PIP]["y"]
        rng   = lms[RNG_TIP]["y"]  < lms[RNG_PIP]["y"]
        pnk   = lms[PNK_TIP]["y"]  < lms[PNK_PIP]["y"]
        return [thumb, idx, mid, rng, pnk]

    # ── Distances (normalised) ───────────────────────────────
    @staticmethod
    def norm_distance(lms: list, id_a: int, id_b: int) -> float:
        """
        Euclidean distance in NORMALISED [0,1] space.
        Scale-invariant: same threshold works at any hand distance.
        """
        dx = lms[id_a]["x"] - lms[id_b]["x"]
        dy = lms[id_a]["y"] - lms[id_b]["y"]
        return math.hypot(dx, dy)

    @staticmethod
    def pixel_distance(lms: list, id_a: int, id_b: int) -> float:
        """Pixel-space distance (kept for legacy callers)."""
        dx = lms[id_a]["px"] - lms[id_b]["px"]
        dy = lms[id_a]["py"] - lms[id_b]["py"]
        return math.hypot(dx, dy)

    # ── Hand size (normalised palm diagonal) ─────────────────
    @staticmethod
    def hand_size(lms: list) -> float:
        """Wrist-to-middle-MCP distance — used to normalise thresholds."""
        dx = lms[WRIST]["x"] - lms[MID_MCP]["x"]
        dy = lms[WRIST]["y"] - lms[MID_MCP]["y"]
        return math.hypot(dx, dy) or 0.001

    def release(self):
        self._det.close()