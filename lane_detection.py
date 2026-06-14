"""
Lane Detection using OpenCV & Hough Transforms
================================================
Mechatronics + ML Project — Starter Code

Pipeline:
  Frame → Grayscale → Blur → Canny edges → ROI mask
  → Hough lines → Average/extrapolate → Overlay

Usage:
  python lane_detection.py --input road_video.mp4
  python lane_detection.py --input 0          (webcam)

Dependencies:
  pip install opencv-python numpy
"""

import cv2
import numpy as np
import argparse
import time


# ─────────────────────────────────────────────
# TUNABLE PARAMETERS  (tweak these first!)
# ─────────────────────────────────────────────
CANNY_LOW      = 50      # lower hysteresis threshold for edge detection
CANNY_HIGH     = 150     # upper hysteresis threshold
BLUR_KERNEL    = 5       # Gaussian blur kernel size (must be odd)
RHO            = 1       # Hough: distance resolution in pixels
THETA          = np.pi / 180  # Hough: angle resolution (1 degree)
THRESHOLD      = 50      # Hough: minimum votes to count as a line
MIN_LINE_LEN   = 40      # minimum pixel length of a line segment
MAX_LINE_GAP   = 150     # max gap (px) allowed between segments to join them
ROI_TOP_WIDTH  = 0.08    # fraction of frame width for top of ROI trapezoid
ROI_HEIGHT     = 0.60    # fraction of frame height where ROI starts (from top)


# ─────────────────────────────────────────────
# STEP 1: PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(frame):
    """
    Convert frame to grayscale, apply Gaussian blur, then Canny edge detection.

    Why blur first? Canny is sensitive to noise. Blurring suppresses small
    high-frequency variations (texture, compression artifacts) so only
    strong gradient changes (actual edges) survive.
    """
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    edges   = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    return edges


# ─────────────────────────────────────────────
# STEP 2: REGION OF INTEREST MASK
# ─────────────────────────────────────────────

def region_of_interest(edges, frame_shape):
    """
    Apply a trapezoidal mask to keep only the road area.

    The trapezoid is defined by 4 vertices:
      bottom-left → bottom-right → top-right → top-left
    Adjust ROI_TOP_WIDTH and ROI_HEIGHT to fit your footage.

    Mechatronics link: this is analogous to sensor field-of-view (FOV)
    filtering — you only process data relevant to the task.
    """
    h, w = frame_shape[:2]

    # Trapezoid vertices (in pixel coordinates)
    bottom_left  = (int(w * 0.10), h)
    bottom_right = (int(w * 0.90), h)
    top_left     = (int(w * (0.5 - ROI_TOP_WIDTH)), int(h * ROI_HEIGHT))
    top_right    = (int(w * (0.5 + ROI_TOP_WIDTH)), int(h * ROI_HEIGHT))

    vertices = np.array([[bottom_left, bottom_right, top_right, top_left]])

    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, vertices, 255)
    masked = cv2.bitwise_and(edges, mask)
    return masked, vertices


# ─────────────────────────────────────────────
# STEP 3: HOUGH LINE DETECTION
# ─────────────────────────────────────────────

def detect_lines(masked_edges):
    """
    Run Probabilistic Hough Transform to find line segments.

    How Hough works:
      Each edge point votes in a parameter space (rho, theta).
      Points that share a common line accumulate votes.
      Peaks in vote space = detected lines.

    HoughLinesP returns endpoints (x1,y1,x2,y2) — more efficient
    than standard HoughLines which returns (rho, theta).
    """
    lines = cv2.HoughLinesP(
        masked_edges,
        rho=RHO,
        theta=THETA,
        threshold=THRESHOLD,
        minLineLength=MIN_LINE_LEN,
        maxLineGap=MAX_LINE_GAP
    )
    return lines  # shape: (N, 1, 4) or None if no lines found


# ─────────────────────────────────────────────
# STEP 4: AVERAGE & EXTRAPOLATE LANE LINES
# ─────────────────────────────────────────────

def make_lane_line(frame, line_params, y_start, y_end):
    """
    Given (slope, intercept) average, compute (x1,y1,x2,y2) endpoints.
    y = mx + b  →  x = (y - b) / m
    """
    slope, intercept = line_params
    if abs(slope) < 1e-5:
        return None  # near-horizontal line — ignore
    x1 = int((y_start - intercept) / slope)
    x2 = int((y_end   - intercept) / slope)
    return (x1, y_start, x2, y_end)


def average_lane_lines(frame, lines):
    """
    Separate detected segments into left/right lanes by slope sign:
      Negative slope → left lane  (y decreases as x increases in image coords)
      Positive slope → right lane

    Then fit a single averaged line per side using np.polyfit (degree 1).

    This is the most important function — raw Hough gives many fragmented
    segments; this collapses them into two clean lane lines.
    """
    h = frame.shape[0]
    y_start = h                       # bottom of frame
    y_end   = int(h * ROI_HEIGHT)     # top of ROI

    left_points  = []  # (x, y) pairs for left lane
    right_points = []  # (x, y) pairs for right lane

    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue  # vertical line — undefined slope, skip

        slope     = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1

        # Filter out near-horizontal noise (|slope| too small)
        if abs(slope) < 0.4:
            continue

        if slope < 0:
            left_points.extend([(x1, y1), (x2, y2)])
        else:
            right_points.extend([(x1, y1), (x2, y2)])

    left_lane  = None
    right_lane = None

    if len(left_points) >= 2:
        xs, ys = zip(*left_points)
        params = np.polyfit(xs, ys, deg=1)   # returns [slope, intercept]
        left_lane = make_lane_line(frame, params, y_start, y_end)

    if len(right_points) >= 2:
        xs, ys = zip(*right_points)
        params = np.polyfit(xs, ys, deg=1)
        right_lane = make_lane_line(frame, params, y_start, y_end)

    return left_lane, right_lane


# ─────────────────────────────────────────────
# STEP 5: DRAW OVERLAY
# ─────────────────────────────────────────────

def draw_lanes(frame, left_lane, right_lane, roi_vertices=None):
    """
    Draw the two lane lines on a transparent overlay, then blend
    with the original frame. Also fills the lane area with a
    semi-transparent green polygon.
    """
    overlay = np.zeros_like(frame)

    # Draw filled lane area if both lines detected
    if left_lane and right_lane:
        lx1, ly1, lx2, ly2 = left_lane
        rx1, ry1, rx2, ry2 = right_lane
        lane_poly = np.array([[lx1, ly1], [lx2, ly2],
                               [rx2, ry2], [rx1, ry1]])
        cv2.fillPoly(overlay, [lane_poly], (0, 200, 0))   # green fill

    # Draw lane lines
    for lane, color in [(left_lane, (0, 255, 255)), (right_lane, (0, 255, 255))]:
        if lane:
            x1, y1, x2, y2 = lane
            cv2.line(overlay, (x1, y1), (x2, y2), color, thickness=8)

    # Optional: draw ROI boundary (useful for debugging)
    if roi_vertices is not None:
        cv2.polylines(overlay, roi_vertices, isClosed=True,
                      color=(255, 100, 0), thickness=1)

    # Blend overlay with original frame
    result = cv2.addWeighted(frame, 1.0, overlay, 0.4, 0)
    return result


# ─────────────────────────────────────────────
# STEP 6: HUD — on-screen info
# ─────────────────────────────────────────────

def draw_hud(frame, fps, left_detected, right_detected):
    h, w = frame.shape[:2]

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Lane status
    left_color  = (0, 255, 100) if left_detected  else (0, 80, 255)
    right_color = (0, 255, 100) if right_detected else (0, 80, 255)
    cv2.putText(frame, f"Left:  {'OK' if left_detected  else 'LOST'}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, left_color, 2)
    cv2.putText(frame, f"Right: {'OK' if right_detected else 'LOST'}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, right_color, 2)

    # Simple departure warning
    if left_detected and not right_detected:
        cv2.putText(frame, "⚠ DRIFTING RIGHT", (w // 2 - 140, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 60, 255), 3)
    elif right_detected and not left_detected:
        cv2.putText(frame, "⚠ DRIFTING LEFT", (w // 2 - 130, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 60, 255), 3)

    return frame


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def process_video(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    print("[INFO] Press 'q' to quit | 'd' to toggle debug view")
    debug_mode = False
    prev_time  = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video.")
            break

        # ── Core pipeline ──────────────────────────────
        edges              = preprocess(frame)
        masked, roi_verts  = region_of_interest(edges, frame.shape)
        lines              = detect_lines(masked)
        left, right        = average_lane_lines(frame, lines)
        output             = draw_lanes(frame, left, right,
                                        roi_verts if debug_mode else None)

        # ── FPS calculation ────────────────────────────
        curr_time = time.time()
        fps       = 1.0 / (curr_time - prev_time + 1e-9)
        prev_time = curr_time

        output = draw_hud(output, fps, left is not None, right is not None)

        # ── Debug view (press 'd') ─────────────────────
        if debug_mode:
            edges_bgr = cv2.cvtColor(masked, cv2.COLOR_GRAY2BGR)
            # Stack original + edge side by side
            debug_frame = np.hstack([
                cv2.resize(output,     (640, 360)),
                cv2.resize(edges_bgr,  (640, 360))
            ])
            cv2.imshow("Lane Detection | left: output  right: edges", debug_frame)
        else:
            cv2.imshow("Lane Detection", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            debug_mode = not debug_mode
            print(f"[INFO] Debug mode: {'ON' if debug_mode else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lane Detection — OpenCV & Hough")
    parser.add_argument("--input", default="0",
                        help="Video file path, or '0' for webcam (default: 0)")
    args = parser.parse_args()

    # Convert '0' string to integer for webcam
    source = int(args.input) if args.input.isdigit() else args.input
    process_video(source)
