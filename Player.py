import math
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

from MachineLearning.PlayerClassifier import PlayerClassifier


def _default_orange_ratio(frame_bgr, cx, cy, bw, bh):
    h, w = frame_bgr.shape[:2]
    x0 = max(0, int(round(cx - bw / 2.0)))
    x1 = min(w, int(round(cx + bw / 2.0)))
    y0 = max(0, int(round(cy - bh / 2.0)))
    y1 = min(h, int(round(cy + bh / 2.0)))
    if x1 <= x0 or y1 <= y0:
        return 0.0

    box_h = y1 - y0
    box_w = x1 - x0
    ty0 = y0 + int(0.25 * box_h)
    ty1 = max(ty0 + 1, y0 + int(0.65 * box_h))
    tx0 = x0 + int(0.20 * box_w)
    tx1 = max(tx0 + 1, x1 - int(0.20 * box_w))

    torso_hsv = cv2.cvtColor(frame_bgr[ty0:ty1, tx0:tx1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        torso_hsv,
        np.array([8, 90, 80], dtype=np.uint8),
        np.array([22, 255, 255], dtype=np.uint8),
    )
    return float(np.count_nonzero(mask)) / float(max(1, torso_hsv.shape[0] * torso_hsv.shape[1]))


def _default_zone(cx, cy, frame_w, frame_h):
    panels = [
        ("P1", 0.0, 0.0, 0.5, 0.5),
        ("P2", 0.5, 0.0, 1.0, 0.5),
        ("P3", 0.0, 0.5, 0.5, 1.0),
    ]
    for name, rx0, ry0, rx1, ry1 in panels:
        x0, y0 = rx0 * frame_w, ry0 * frame_h
        x1, y1 = rx1 * frame_w, ry1 * frame_h
        if x0 <= cx < x1 and y0 <= cy < y1:
            u = (cx - x0) / max(1.0, x1 - x0)
            v = (cy - y0) / max(1.0, y1 - y0)
            horiz = "Left" if u < 0.33 else ("Mid" if u <= 0.67 else "Right")
            return name, f"{name}-{horiz}", u, v
    return "Other", "Other", 0.0, 0.0


class PlayerTrack:
    def __init__(self, track_id, x, y, w, h, frame=None, orange_fn=None, zone_fn=None):
        self.track_id = track_id
        self.x = float(x)
        self.y = float(y)
        self.w = float(w)
        self.h = float(h)
        self.vx = 0.0
        self.vy = 0.0
        self.missed = 0
        self.hits = 1
        self.history = [(int(round(x)), int(round(y)))]
        self.team_votes = []
        self.team = "Other"
        self.panel = "Other"
        self.zone = "Other"

        if frame is not None:
            self._update_team_and_zone(
                frame,
                self.x,
                self.y,
                self.w,
                self.h,
                orange_fn or _default_orange_ratio,
                zone_fn or _default_zone,
            )

    def predict(self, decay=0.5, max_step=12.0):
        step_x = max(-max_step, min(max_step, self.vx))
        step_y = max(-max_step, min(max_step, self.vy))
        self.x += step_x
        self.y += step_y
        self.vx *= decay
        self.vy *= decay
        self.missed += 1

    def _update_team_and_zone(self, frame, cx, cy, bw, bh, orange_fn, zone_fn):
        h, w = frame.shape[:2]
        ratio = orange_fn(frame, cx, cy, bw, bh)
        frame_team = "Orange" if ratio >= 0.15 else "Other"
        self.team_votes.append(frame_team)
        if len(self.team_votes) > 8:
            self.team_votes = self.team_votes[-8:]
        self.team = Counter(self.team_votes).most_common(1)[0][0]
        self.panel, self.zone, _, _ = zone_fn(self.x, self.y, w, h)

    def update(self, cx, cy, bw, bh, frame=None, orange_fn=None, zone_fn=None):
        self.vx = cx - self.x
        self.vy = cy - self.y
        self.x = float(cx)
        self.y = float(cy)
        self.w = float(bw)
        self.h = float(bh)
        self.hits += 1
        self.missed = 0
        self.history.append((int(round(self.x)), int(round(self.y))))

        if frame is not None:
            self._update_team_and_zone(
                frame,
                cx,
                cy,
                bw,
                bh,
                orange_fn or _default_orange_ratio,
                zone_fn or _default_zone,
            )


class PlayerTracker:
    def __init__(
        self,
        min_area=600.0,
        max_area=16000.0,
        min_aspect=0.25,
        max_aspect=1.4,
        match_dist=35.0,
        max_missed=5,
        min_hits=4,
        max_fg_ratio=0.4,
        var_threshold=45.0,
        history=180,
        roi_box=(0.0, 0.0, 1, 1),
        top_ignore_ratio=0.05,
        bottom_ignore_ratio=0.05,
        classifier=None,
        orange_fn=None,
        zone_fn=None,
    ):
        self.min_area = min_area
        self.max_area = max_area
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self.match_dist = match_dist
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.max_fg_ratio = max_fg_ratio
        self.var_threshold = var_threshold
        self.history = history
        self.roi_box = roi_box
        self.top_ignore_ratio = top_ignore_ratio
        self.bottom_ignore_ratio = bottom_ignore_ratio
        self.classifier = classifier
        self.orange_fn = orange_fn or _default_orange_ratio
        self.zone_fn = zone_fn or _default_zone

        self.bg = self._make_bg()
        self.tracks = []
        self.next_id = 1
        self._roi_mask = None
        self._roi_shape = None

    def _make_bg(self):
        return cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=False,
        )

    def reset(self):
        self.tracks = []
        self.bg = self._make_bg()

    def _get_roi_mask(self, shape):
        h, w = shape[:2]
        if self._roi_mask is None or self._roi_shape != (h, w):
            mask = np.zeros((h, w), dtype=np.uint8)
            x0_r, y0_r, x1_r, y1_r = self.roi_box
            x0 = max(0, min(w, int(round(w * x0_r))))
            x1 = max(0, min(w, int(round(w * x1_r))))
            y0 = max(0, min(h, int(round(h * y0_r))))
            y1 = max(0, min(h, int(round(h * y1_r))))

            top_pad = int((y1 - y0) * self.top_ignore_ratio)
            bot_pad = int((y1 - y0) * self.bottom_ignore_ratio)
            y0 = min(y1, y0 + top_pad)
            y1 = max(y0, y1 - bot_pad)

            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 255

            self._roi_mask = mask
            self._roi_shape = (h, w)
        return self._roi_mask

    def detect(self, frame):
        h, w = frame.shape[:2]
        roi = self._get_roi_mask(frame.shape)

        fg = self.bg.apply(frame)
        fg = cv2.bitwise_and(fg, roi)
        fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
        fg = cv2.dilate(fg, kernel, iterations=1)

        roi_pixels = float(np.count_nonzero(roi))
        fg_ratio = float(np.count_nonzero(fg)) / roi_pixels if roi_pixels > 0 else 1.0
        if fg_ratio > self.max_fg_ratio:
            return [], fg

        scale = (w / 1280.0) ** 2
        min_a = self.min_area * scale
        max_a = self.max_area * scale

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_a <= area <= max_a):
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh <= 0 or bw <= 0:
                continue
            aspect = bw / float(bh)
            if not (self.min_aspect <= aspect <= self.max_aspect):
                continue
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            if self.classifier is not None:
                prob = self.classifier.predict_prob(frame, fg, cx, cy, bw, bh)
                if prob < self.classifier.prob_thresh:
                    continue
            detections.append((cx, cy, bw, bh))

        return detections, fg

    def update(self, frame):
        detections, fg = self.detect(frame)

        for tr in self.tracks:
            tr.predict()

        matched_tracks = set()
        matched_dets = set()

        pairs = []
        for t_idx, tr in enumerate(self.tracks):
            for d_idx, (cx, cy, bw, bh) in enumerate(detections):
                dist = math.hypot(tr.x - cx, tr.y - cy)
                if dist <= self.match_dist:
                    pairs.append((dist, t_idx, d_idx))
        pairs.sort(key=lambda item: item[0])

        for _, t_idx, d_idx in pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            cx, cy, bw, bh = detections[d_idx]
            self.tracks[t_idx].update(
                cx,
                cy,
                bw,
                bh,
                frame=frame,
                orange_fn=self.orange_fn,
                zone_fn=self.zone_fn,
            )
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

        for d_idx, (cx, cy, bw, bh) in enumerate(detections):
            if d_idx not in matched_dets:
                self.tracks.append(
                    PlayerTrack(
                        self.next_id,
                        cx,
                        cy,
                        bw,
                        bh,
                        frame=frame,
                        orange_fn=self.orange_fn,
                        zone_fn=self.zone_fn,
                    )
                )
                self.next_id += 1

        self.tracks = [tr for tr in self.tracks if tr.missed <= self.max_missed]

        active_tracks = [tr for tr in self.tracks if tr.hits >= self.min_hits]
        return active_tracks, fg

    def draw(self, frame, active_tracks):
        zone_counts = Counter()

        for tr in active_tracks:
            x0 = int(round(tr.x - tr.w / 2.0))
            y0 = int(round(tr.y - tr.h / 2.0))
            x1 = int(round(tr.x + tr.w / 2.0))
            y1 = int(round(tr.y + tr.h / 2.0))
            color = (0, 140, 255) if tr.team == "Orange" else (255, 180, 0)
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
            cv2.putText(
                frame,
                f"P{tr.track_id} [{tr.team}]",
                (x0, max(15, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
            if tr.zone and tr.zone != "Other":
                zone_counts[tr.zone] += 1

        maj_text = "Majority Zone: None"
        if zone_counts:
            z, cnt = zone_counts.most_common(1)[0]
            maj_text = f"Majority Zone: {z} ({cnt}/{sum(zone_counts.values())})"

        cv2.putText(
            frame,
            maj_text,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
        )


BASE_DIR = Path(__file__).resolve().parent
clf = PlayerClassifier.load(BASE_DIR / "player_clf.pkl")  # returns None if not trained yet
players = PlayerTracker(classifier=clf)