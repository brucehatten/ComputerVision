import cv2
import numpy as np


def orange_ratio(frame_bgr, cx, cy, bw, bh):
    h, w = frame_bgr.shape[:2]
    x0 = max(0, int(round(cx - bw / 2.0)))
    x1 = min(w, int(round(cx + bw / 2.0)))
    y0 = max(0, int(round(cy - bh / 2.0)))
    y1 = min(h, int(round(cy + bh / 2.0)))
    if x1 <= x0 or y1 <= y0:
        return 0.0

    # Focus on the torso region so ice and skates don't dilute the ratio
    box_h = y1 - y0
    box_w = x1 - x0
    ty0 = y0 + int(0.25 * box_h)
    ty1 = max(ty0 + 1, y0 + int(0.65 * box_h))
    tx0 = x0 + int(0.20 * box_w)
    tx1 = max(tx0 + 1, x1 - int(0.20 * box_w))

    torso_hsv = cv2.cvtColor(frame_bgr[ty0:ty1, tx0:tx1], cv2.COLOR_BGR2HSV)
    lower_orange = np.array([8, 90, 80], dtype=np.uint8)
    upper_orange = np.array([22, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(torso_hsv, lower_orange, upper_orange)

    total = torso_hsv.shape[0] * torso_hsv.shape[1]
    return float(np.count_nonzero(mask)) / float(max(1, total))

PANELS = [
    ("P1", 0.0, 0.0, 0.5, 0.5),   # Top-left wide rink
    ("P2", 0.5, 0.0, 1.0, 0.5),   # Top-right view
    ("P3", 0.0, 0.5, 0.5, 1.0),   # Bottom-left view
]


def get_panel_and_zone(cx, cy, frame_w, frame_h):
    for name, rx0, ry0, rx1, ry1 in PANELS:
        x0 = rx0 * frame_w
        y0 = ry0 * frame_h
        x1 = rx1 * frame_w
        y1 = ry1 * frame_h
        if x0 <= cx < x1 and y0 <= cy < y1:
            u = (cx - x0) / max(1.0, x1 - x0)
            v = (cy - y0) / max(1.0, y1 - y0)

            if u < 0.33:
                horiz = "Left"
            elif u <= 0.67:
                horiz = "Mid"
            else:
                horiz = "Right"

            return name, f"{name}-{horiz}", u, v

    return "Other", "Other", 0.0, 0.0