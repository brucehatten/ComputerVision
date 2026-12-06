import os
import pickle
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def extract_player_features(frame, fg_mask, cx, cy, bw, bh, patch_size=(20, 20)):
    h, w = frame.shape[:2]
    x0 = max(0, int(round(cx - bw / 2.0)))
    x1 = min(w, int(round(cx + bw / 2.0)))
    y0 = max(0, int(round(cy - bh / 2.0)))
    y1 = min(h, int(round(cy + bh / 2.0)))

    if x1 <= x0 or y1 <= y0:
        return None

    crop_bgr = frame[y0:y1, x0:x1]
    crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

    patch = cv2.resize(crop_gray, patch_size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # Colour saturation & value stats help separate colorful jerseys from white/grey ice and boards
    sat_mean = float(crop_hsv[:, :, 1].mean()) / 255.0
    val_mean = float(crop_hsv[:, :, 2].mean()) / 255.0
    fg_fill = (
        float(np.count_nonzero(fg_mask[y0:y1, x0:x1])) / float((x1 - x0) * (y1 - y0))
        if fg_mask is not None
        else 0.0
    )
    aspect = float(bw) / max(1.0, float(bh))
    rel_area = float(bw * bh) / float(max(1, w * h))

    # Normalized y-position in frame (skaters vs upper/lower rink boundaries)
    y_norm = float(cy) / float(max(1, h))

    meta = np.array([sat_mean, val_mean, fg_fill, aspect, rel_area, y_norm], dtype=np.float32)
    return np.concatenate([patch.ravel(), meta])


class PlayerClassifier:
    def __init__(self, model_type="rf", prob_thresh=0.60, patch_size=(20, 20)):
        self.model_type = model_type
        self.prob_thresh = prob_thresh
        self.patch_size = patch_size
        self.model = None

    def _build_model(self):
        if self.model_type == "mlp":
            return make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, random_state=42),
            )
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        )

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        self.model = self._build_model()
        self.model.fit(X, y)
        return self

    def predict_prob(self, frame, fg_mask, cx, cy, bw, bh):
        if self.model is None:
            return 1.0
        feat = extract_player_features(frame, fg_mask, cx, cy, bw, bh, self.patch_size)
        if feat is None:
            return 0.0
        probs = self.model.predict_proba(feat.reshape(1, -1))[0]
        return float(probs[1])

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "model_type": self.model_type,
                    "prob_thresh": self.prob_thresh,
                    "patch_size": self.patch_size,
                    "model": self.model,
                },
                f,
            )

    @classmethod
    def load(cls, path):
        if not path or not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(
            model_type=data.get("model_type", "rf"),
            prob_thresh=data.get("prob_thresh", 0.60),
            patch_size=data.get("patch_size", (20, 20)),
        )
        obj.model = data.get("model")
        return obj