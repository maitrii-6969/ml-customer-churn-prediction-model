# 🚗 Real-Time Lane Detection System
> Computer Vision pipeline using OpenCV & Hough Transforms | Python

---

## 📌 Overview
A real-time lane detection system built from scratch using classical computer vision techniques. The pipeline processes live webcam feed or video files to detect, average, and overlay lane boundaries with a live HUD — including FPS counter and lane-departure warnings.

This project bridges **Mechatronics** and **ML/CV**, mimicking the sensor FOV filtering and control logic used in autonomous driving systems.

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| OpenCV (`cv2`) | Image processing & Hough Transform |
| NumPy | Array operations & polyfit |
| argparse | CLI input handling |

---

## ⚙️ Pipeline Architecture

```
Frame → Grayscale → Gaussian Blur → Canny Edge Detection
      → Trapezoidal ROI Mask → Probabilistic Hough Transform
      → Lane Averaging & Extrapolation → Overlay + HUD
```

### Stage-by-Stage Breakdown
| Stage | Technique | Why |
|-------|-----------|-----|
| Preprocessing | Grayscale + Gaussian Blur | Suppress noise before edge detection |
| Edge Detection | Canny (low=50, high=150) | Detect strong gradient changes |
| ROI Masking | Trapezoidal polygon mask | Filter out irrelevant regions |
| Line Detection | `cv2.HoughLinesP` | Find line segments from edge points |
| Lane Averaging | `np.polyfit` (degree 1) | Collapse fragmented segments into 2 clean lanes |
| Overlay | `cv2.addWeighted` | Blend lane overlay with original frame |

---

## 🚀 How to Run

### Install dependencies
```bash
pip install opencv-python numpy
```

### Run on video file
```bash
python lane_detection.py --input road_video.mp4
```

### Run on webcam
```bash
python lane_detection.py --input 0
```

### Keyboard Controls
| Key | Action |
|-----|--------|
| `q` | Quit |
| `d` | Toggle debug view (edges side-by-side) |

---

## 📊 Results & Features
- ✅ Real-time lane detection at stable FPS
- ✅ Green filled polygon between detected lanes
- ✅ Lane-departure warning: `⚠ DRIFTING LEFT / RIGHT`
- ✅ Debug mode: side-by-side original + edge view
- ✅ Handles curved roads via slope-based left/right classification

---

## 🔧 Tunable Parameters
```python
CANNY_LOW      = 50      # Lower edge threshold
CANNY_HIGH     = 150     # Upper edge threshold
BLUR_KERNEL    = 5       # Gaussian blur kernel size
THRESHOLD      = 50      # Minimum Hough votes
MIN_LINE_LEN   = 40      # Minimum line segment length
MAX_LINE_GAP   = 150     # Max gap to join segments
ROI_HEIGHT     = 0.60    # ROI trapezoid height fraction
```

---

## 🔗 Mechatronics Connection
The ROI masking is analogous to **sensor field-of-view (FOV) filtering** in robotics — processing only data relevant to the task. The lane-departure logic mirrors real **ADAS (Advanced Driver Assistance Systems)** control signals.

---

## 👤 Author
**Maitreya Rajesh Tarmale**  
B.Tech Mechatronics & Automation, MIT Manipal  
tarmalemaitreya@gmail.com
