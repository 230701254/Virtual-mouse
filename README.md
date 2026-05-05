# 🖱️ Virtual Mouse — Hand Gesture Control

Control your computer mouse entirely through hand gestures captured by
a standard webcam.  No hardware required beyond your camera.

Built with **MediaPipe Hands**, **OpenCV**, and **PyAutoGUI**.

---

 |

---

## 📁 Project Structure
## ✨ Features

| Feature | Details |
|---|---|
| Real-time hand tracking | MediaPipe 21-landmark model @ 30 FPS |
| Cursor movement | Index finger steering with dual-stage smoothing |
| Left click | Pinch index + middle finger tips together |
| Right click | Pinch thumb + index finger tips together |
| Scroll | Two fingers (index + middle) raised — move hand vertically |
| Pause / Resume | Press **P** at any time |
| FPS counter | Live display in top-right corner |
| Visual HUD | Landmarks, gesture label, active-zone rectangle
```
virtual_mouse/
├── main.py              # Entry point — capture loop, gesture dispatch, HUD
├── hand_tracker.py      # MediaPipe wrapper — landmarks + finger detection
├── mouse_controller.py  # Smoothed cursor movement + click / scroll actions
├── config.py            # All tunable parameters in one place
├── requirements.txt     # Python dependencies
└── README.md
```

---

## 🚀 Installation

### 1. Clone / download the project

```bash
git clone <repo-url>
cd virtual_mouse
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **macOS users** — PyAutoGUI requires screen recording permission.
> Go to **System Settings → Privacy & Security → Screen Recording** and
> add your terminal application.
>
> **Linux users** — install `python3-xlib` if cursor movement fails:
> ```bash
> sudo apt install python3-xlib
> ```

---

## ▶️ Running

```bash
python main.py
```

A window labelled **"Virtual Mouse"** will open showing the webcam feed
with the HUD overlay.  Move your right hand in front of the camera to
start controlling the cursor.

---

## 🤌 Gesture Reference

| Gesture | How to perform | Action |
|---|---|---|
| **MOVE** | Raise only your **index finger** | Cursor follows fingertip |
| **LEFT CLICK** | Raise **index + middle**, bring tips close | Single left-click |
| **RIGHT CLICK** | Pinch **thumb + index** (middle down) | Single right-click |
| **SCROLL** | Raise **index + middle** spread apart, move hand up/down | Scroll page |
| **IDLE** | Fist or unrecognised pose | No action (cursor stays) |

> **Tip:** The green rectangle on screen marks the active control zone.
> Keep your hand inside this zone for best accuracy.

---

## ⚙️ Configuration (`config.py`)

| Parameter | Default | Effect |
|---|---|---|
| `CAMERA_INDEX` | `0` | Webcam to use (try `1` for external camera) |
| `FRAME_REDUCTION` | `80` | Border margin of active zone (px) |
| `SMOOTHING_ALPHA` | `0.18` | EMA factor — lower = smoother but laggier |
| `MOVING_AVG_BUFFER` | `5` | Moving-average window size |
| `LEFT_CLICK_THRESHOLD` | `38` | Max pixel distance for left-click pinch |
| `RIGHT_CLICK_THRESHOLD` | `38` | Max pixel distance for right-click pinch |
| `GESTURE_DEBOUNCE_FRAMES` | `3` | Frames before a gesture is confirmed |
| `CLICK_COOLDOWN_FRAMES` | `18` | Frames between consecutive clicks |

---

## 🔑 Keyboard Shortcuts

| Key | Action |
|---|---|
| **P** | Toggle gesture tracking on / off |
| **ESC** | Quit the application |

---

## 🛠️ Troubleshooting

**Camera not found**
→ Change `CAMERA_INDEX` in `config.py` to `1` or `2`.

**Cursor is shaky**
→ Lower `SMOOTHING_ALPHA` (e.g. `0.10`) and increase `MOVING_AVG_BUFFER` (e.g. `8`).

**Click fires too easily / not at all**
→ Adjust `LEFT_CLICK_THRESHOLD` / `RIGHT_CLICK_THRESHOLD`.

**Low FPS**
→ Reduce `FRAME_WIDTH` / `FRAME_HEIGHT` in `config.py` (e.g. 480 × 360).

---

## 📐 Architecture Overview

```
Webcam frame
    │
    ▼
HandTracker.process()
    ├─ MediaPipe Hands → 21 landmarks (pixel coords)
    └─ fingers_up()   → [thumb, index, middle, ring, pinky]

    │ landmarks + fingers
    ▼
classify_gesture()           ← GestureDebouncer (N-frame stability)
    │ stable gesture name
    ▼
MouseController
    ├─ move()     → moving-avg → EMA → pyautogui.moveTo()
    ├─ left_click()  → pyautogui.click()
    ├─ right_click() → pyautogui.rightClick()
    └─ scroll()      → pyautogui.scroll()

    │
    ▼
draw_overlay() → cv2.imshow()
```

---

## 📄 License

MIT — free to use, modify, and distribute.