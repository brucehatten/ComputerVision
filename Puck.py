import cv2
import numpy as np


class PuckDetector:
    def __init__(
        self,
        dark_thresh=160,
        motion_thresh=8,
        min_area=2.0,
        max_area=200.0,
        max_aspect_ratio=4.5,
        min_ice=0.25,
        top_ignore_ratio=0.20,
        bottom_ignore_ratio=0.12,
    ):
        self.dark_thresh = dark_thresh
        self.motion_thresh = motion_thresh
        self.min_area = min_area
        self.max_area = max_area
        self.max_aspect_ratio = max_aspect_ratio
        self.min_ice = min_ice
        self.top_ignore_ratio = top_ignore_ratio
        self.bottom_ignore_ratio = bottom_ignore_ratio
        self._prev_gray = None
        self._roi_mask = None
        self._roi_shape = None

    def reset(self):
        self._prev_gray = None

    def _get_roi_mask(self, shape):
        h, w = shape[:2]
        if self._roi_mask is None or self._roi_shape != (h, w):
            mask = np.full((h, w), 255, dtype=np.uint8)
            top_cut = int(h * self.top_ignore_ratio)
            bot_cut = int(h * (1.0 - self.bottom_ignore_ratio))
            mask[:top_cut, :] = 0
            mask[bot_cut:, :] = 0
            self._roi_mask = mask
            self._roi_shape = (h, w)
        return self._roi_mask

    @staticmethod
    def is_scene_cut(prev_gray, gray, diff_thresh=35.0):
        if prev_gray is None or gray is None:
            return False
        a = cv2.resize(prev_gray, (64, 36)).astype(np.int16)
        b = cv2.resize(gray, (64, 36)).astype(np.int16)
        return float(np.abs(a - b).mean()) > diff_thresh

    def detect_candidates(self, frame):
        h, w = frame.shape[:2]
        roi = self._get_roi_mask(frame.shape)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        dark = ((blurred < self.dark_thresh).astype(np.uint8) * 255)
        dark = cv2.bitwise_and(dark, roi)

        ice = (((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 150)).astype(np.uint8) * 255)
        ice = cv2.bitwise_and(ice, roi)

        if self._prev_gray is None or self._prev_gray.shape != blurred.shape:
            self._prev_gray = blurred
            return [], gray, dark

        if self.is_scene_cut(self._prev_gray, blurred):
            self._prev_gray = blurred
            return [], gray, dark

        diff = cv2.absdiff(blurred, self._prev_gray)
        moving = ((diff > self.motion_thresh).astype(np.uint8) * 255)
        moving_dilated = cv2.dilate(moving, np.ones((3, 3), np.uint8), iterations=1)
        active = cv2.bitwise_and(dark, moving_dilated)

        scale = (w / 1280.0) ** 2
        min_box_area = self.min_area * scale
        max_box_area = self.max_area * scale

        contours, _ = cv2.findContours(active, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in contours:
            cnt_area = cv2.contourArea(cnt)
            if not (min_box_area <= cnt_area <= max_box_area):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            box_area = max(1, bw * bh)

            aspect = max(bw, bh) / max(1, min(bw, bh))
            if aspect > self.max_aspect_ratio:
                continue

            pad = max(bw, bh) + 4
            y0, y1 = max(0, y - pad), min(h, y + bh + pad)
            x0, x1 = max(0, x - pad), min(w, x + bw + pad)
            ring = ice[y0:y1, x0:x1]
            if ring.size == 0:
                continue

            surround_ice = float(np.count_nonzero(ring)) / float(ring.size)
            if surround_ice < self.min_ice:
                continue

            fill = float(cv2.countNonZero(dark[y:y + bh, x:x + bw])) / float(box_area)
            motion_patch = diff[y:y + bh, x:x + bw]
            motion_score = float(motion_patch.mean()) / 255.0 if motion_patch.size else 0.0

            score = surround_ice + fill + (0.5 * motion_score)
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            candidates.append((cx, cy, score, motion_score, bw, bh))

        self._prev_gray = blurred
        return candidates, gray, active