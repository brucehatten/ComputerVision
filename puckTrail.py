import math
import cv2
import numpy as np


class OpticalFlowTrail:
    def __init__(
        self,
        max_len=12,
        max_flow_step=14.0,
        max_anchor_jump=25.0,
        max_spread_from_tip=35.0,
        color=(0, 255, 255),
        thickness=2,
    ):
        self.max_len = max_len
        self.max_flow_step = max_flow_step
        self.max_anchor_jump = max_anchor_jump
        self.max_spread_from_tip = max_spread_from_tip
        self.color = color
        self.thickness = thickness
        self._points = []  # list of (float_x, float_y)
        self._prev_gray = None

    def reset(self):
        self._points.clear()
        self._prev_gray = None

    def clear_points(self):
        self._points.clear()

    def _prune_far_points(self, ref_pt):
        if ref_pt is None or not self._points:
            return
        rx, ry = ref_pt
        self._points = [
            (px, py)
            for (px, py) in self._points
            if math.hypot(px - rx, py - ry) <= self.max_spread_from_tip
        ]

    def step(self, gray, anchor=None, ref_pt=None, reset_flow=False):
        if reset_flow:
            self.reset()
            self._prev_gray = gray.copy() if gray is not None else None
            if anchor is not None:
                self._points = [(float(anchor[0]), float(anchor[1]))]
            return

        if gray is None:
            return

        if self._prev_gray is not None and self._prev_gray.shape == gray.shape and self._points:
            pts_prev = np.array(self._points, dtype=np.float32).reshape(-1, 1, 2)
            pts_next, status, err = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                gray,
                pts_prev,
                None,
                winSize=(11, 11),
                maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
            )

            moved = []
            if pts_next is not None and status is not None:
                h, w = gray.shape[:2]
                for i, ((ox, oy), (nx, ny), ok) in enumerate(
                    zip(pts_prev.reshape(-1, 2), pts_next.reshape(-1, 2), status.reshape(-1))
                ):
                    if not ok:
                        continue
                    if not (0.0 <= nx < w and 0.0 <= ny < h):
                        continue
                    if math.hypot(nx - ox, ny - oy) > self.max_flow_step:
                        continue
                    if err is not None and float(err[i][0]) > 25.0:
                        continue
                    moved.append((float(nx), float(ny)))

            self._points = moved[-self.max_len :]

        if anchor is not None:
            ax, ay = float(anchor[0]), float(anchor[1])
            if self._points and math.hypot(ax - self._points[-1][0], ay - self._points[-1][1]) > self.max_anchor_jump:
                self._points.clear()
            self._points.append((ax, ay))
            self._points = self._points[-self.max_len :]

        effective_ref = anchor if anchor is not None else ref_pt
        self._prune_far_points(effective_ref)
        self._prev_gray = gray.copy()

    def draw(self, frame):
        if len(self._points) < 2:
            return
        for i in range(1, len(self._points)):
            p1 = (int(round(self._points[i - 1][0])), int(round(self._points[i - 1][1])))
            p2 = (int(round(self._points[i][0])), int(round(self._points[i][1])))
            cv2.line(frame, p1, p2, self.color, self.thickness)