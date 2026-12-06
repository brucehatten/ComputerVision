import math
import cv2
import numpy as np


class PuckTracker:
    def __init__(
        self,
        gate=35.0,
        max_jump=10.0,
        max_missed=20,
        lock_frames=3,
        min_step=3.0,
        speed_weight=0.25,
        vel_decay=0.85,
    ):
        self.gate = gate
        self.max_jump = max_jump
        self.max_missed = max_missed
        self.lock_frames = lock_frames
        self.min_step = min_step
        self.speed_weight = speed_weight
        self.vel_decay = vel_decay
        self.kf = None
        self.pending = []
        self.missed = 0
        self.last_confirmed = None

    def reset(self):
        self.kf = None
        self.pending = []
        self.missed = 0
        self.last_confirmed = None

    def _start_kf(self, pt, vel):
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]],
            dtype=np.float32,
        )
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.processNoiseCov = np.diag([1.0, 1.0, 4.0, 4.0]).astype(np.float32)
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 5.0
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 20.0
        kf.statePost = np.array([[pt[0]], [pt[1]], [vel[0]], [vel[1]]], dtype=np.float32)
        self.kf = kf
        self.missed = 0
        self.last_confirmed = (float(pt[0]), float(pt[1]))

    def seed(self, pt, vel=(0.0, 0.0)):
        self.pending = []
        self._start_kf((float(pt[0]), float(pt[1])), (float(vel[0]), float(vel[1])))
        return (float(pt[0]), float(pt[1]), "detected")

    def _chain_score(self, chain):
        if len(chain) < 2:
            return 0.0
        speeds = [math.dist(chain[i - 1], chain[i]) for i in range(1, len(chain))]
        return sum(speeds) / len(speeds)

    def update(self, candidates):
        """candidates: iterable of (cx, cy, score, ...). Returns (x, y, status) or None."""
        pts = [(float(c[0]), float(c[1]), float(c[2])) for c in candidates]

        if self.kf is None:
            chains = []
            for x, y, _ in pts:
                best = [(x, y)]
                for ch in self.pending:
                    dist = math.dist(ch[-1], (x, y))
                    if self.min_step <= dist <= self.gate:
                        if len(ch) + 1 > len(best):
                            best = ch + [(x, y)]
                chains.append(best)

            self.pending = chains
            locked = [ch for ch in chains if len(ch) >= self.lock_frames]
            if not locked:
                return None

            ch = max(locked, key=self._chain_score)
            vx = ch[-1][0] - ch[-2][0]
            vy = ch[-1][1] - ch[-2][1]
            self._start_kf(ch[-1], (vx, vy))
            self.pending = []
            return (ch[-1][0], ch[-1][1], "detected")
        
        pred = self.kf.predict()
        px, py = float(pred[0, 0]), float(pred[1, 0])
        vx_pred, vy_pred = float(pred[2, 0]), float(pred[3, 0])
        dynamic_gate = self.gate * (1.0 + 0.25 * self.missed)
        max_allowed_jump = self.max_jump * (1.0 + 0.25 * self.missed)

        nearby = []
        for c in pts:
            cx, cy, _ = c
            if math.dist((px, py), (cx, cy)) > dynamic_gate:
                continue
            if self.last_confirmed is not None and math.dist(self.last_confirmed, (cx, cy)) > max_allowed_jump:
                continue
            nearby.append(c)

        if nearby:
            def cost(c):
                cx, cy, c_score = c
                dist_to_pred = math.dist((px, py), (cx, cy)) / max(1.0, dynamic_gate)
                step_from_confirmed = (
                    math.dist(self.last_confirmed, (cx, cy))
                    if self.last_confirmed is not None
                    else math.hypot(cx - px, cy - py)
                )
                norm_speed = min(1.0, step_from_confirmed / max(1.0, max_allowed_jump))
                vel_match = math.hypot((cx - px) - vx_pred, (cy - py) - vy_pred) / max(1.0, dynamic_gate)
                return dist_to_pred + 0.40 * vel_match - (self.speed_weight * norm_speed) - (0.15 * c_score)

            best = min(nearby, key=cost)
            corrected = self.kf.correct(np.array([[best[0]], [best[1]]], dtype=np.float32))
            cx_corr, cy_corr = float(corrected[0, 0]), float(corrected[1, 0])
            self.last_confirmed = (cx_corr, cy_corr)
            self.missed = 0
            return (cx_corr, cy_corr, "detected")

        # Dampen velocity slightly when coasting so predictions don't fly off across the ice
        self.kf.statePost[2, 0] = vx_pred * self.vel_decay
        self.kf.statePost[3, 0] = vy_pred * self.vel_decay
        self.missed += 1
        if self.missed > self.max_missed:
            self.reset()
            return None
        return (px, py, "predicted")