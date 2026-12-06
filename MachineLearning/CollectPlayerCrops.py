import sys
from pathlib import Path
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from MachineLearning.PlayerClassifier import extract_player_features
from Player import PlayerTracker


def _box_for_click(mx, my, dets, frame_w):
    # Reuse a nearby detector box if the click lands near one; otherwise use a default skater size
    for cx, cy, bw, bh in dets:
        if abs(mx - cx) <= max(20.0, bw * 0.6) and abs(my - cy) <= max(25.0, bh * 0.6):
            return float(cx), float(cy), float(bw), float(bh)

    scale = frame_w / 1280.0
    bw = max(14.0, 28.0 * scale)
    bh = max(24.0, 56.0 * scale)
    return float(mx), float(my), bw, bh


def collect_from_video(
    video_path=None,
    out_npz=None,
    step=15,
    auto_negatives=True,
):
    root = Path(__file__).resolve().parent.parent
    if video_path is None:
        video_path = root / "StationaryVideo.mp4"
    if out_npz is None:
        out_npz = root / "player_dataset.npz"

    video_path = Path(video_path)
    out_npz = Path(out_npz)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    tracker = PlayerTracker(
        min_area=250.0,
        max_area=25000.0,
        min_aspect=0.20,
        max_aspect=2.2,
        max_fg_ratio=0.50,
        var_threshold=40.0,
        roi_box=(0.0, 0.0, 1.0, 1.0),
    )

    X, y = [], []
    frame_idx = 0
    win_name = "Click Players (Space/n=Next, c=Clear, q=Save & Quit)"
    
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    clicks = []
    current_dets = []
    current_frame = None
    current_fg = None

    def on_mouse(event, x, y_px, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and current_frame is not None:
            clicks.append((x, y_px))
            redraw()

    def redraw():
        if current_frame is None:
            return
        vis = current_frame.copy()
        h, w = vis.shape[:2]

        # Draw raw candidate boxes faintly in yellow
        for cx, cy, bw, bh in current_dets:
            x0 = int(round(cx - bw / 2.0))
            y0 = int(round(cy - bh / 2.0))
            x1 = int(round(cx + bw / 2.0))
            y1 = int(round(cy + bh / 2.0))
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 255), 1)

        # Draw clicked player targets in green
        for idx, (mx, my) in enumerate(clicks, start=1):
            cx, cy, bw, bh = _box_for_click(mx, my, current_dets, w)
            x0 = max(0, int(round(cx - bw / 2.0)))
            y0 = max(0, int(round(cy - bh / 2.0)))
            x1 = min(w, int(round(cx + bw / 2.0)))
            y1 = min(h, int(round(cy + bh / 2.0)))
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.circle(vis, (mx, my), 4, (0, 255, 0), -1)
            cv2.putText(
                vis,
                f"+{idx}",
                (x0, max(15, y0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        cv2.putText(
            vis,
            f"Frame {frame_idx} | Clicks: {len(clicks)} | Total samples: {len(y)} | Space/n: Next | c: Clear | q: Quit",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.resizeWindow(win_name, 1440, 1080)
        cv2.imshow(win_name, vis)

    cv2.setMouseCallback(win_name, on_mouse)

    def commit_frame():
        if current_frame is None or current_fg is None:
            return
        h, w = current_frame.shape[:2]
        pos_boxes = []

        for mx, my in clicks:
            cx, cy, bw, bh = _box_for_click(mx, my, current_dets, w)
            feat = extract_player_features(current_frame, current_fg, cx, cy, bw, bh)
            if feat is not None:
                X.append(feat)
                y.append(1)
                pos_boxes.append((cx, cy, bw, bh))

        if auto_negatives:
            for cx, cy, bw, bh in current_dets:
                overlaps_pos = any(
                    abs(cx - px) < max(bw, pbw) * 0.6 and abs(cy - py) < max(bh, pbh) * 0.6
                    for px, py, pbw, pbh in pos_boxes
                )
                if overlaps_pos:
                    continue
                feat = extract_player_features(current_frame, current_fg, cx, cy, bw, bh)
                if feat is not None:
                    X.append(feat)
                    y.append(0)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        dets, fg = tracker.detect(frame)
        if frame_idx % step != 0:
            continue

        current_frame = frame
        current_fg = fg
        current_dets = dets
        clicks = []
        redraw()

        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (ord(" "), ord("n")):
                commit_frame()
                break
            elif key == ord("c"):
                clicks = []
                redraw()
            elif key == ord("q"):
                commit_frame()
                cap.release()
                cv2.destroyAllWindows()
                _save_dataset(out_npz, X, y)
                return

    cap.release()
    cv2.destroyAllWindows()
    _save_dataset(out_npz, X, y)


def _save_dataset(out_npz, X, y):
    if len(y) > 0:
        np.savez(out_npz, X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int32))
        pos_count = int(np.sum(np.asarray(y) == 1))
        neg_count = int(np.sum(np.asarray(y) == 0))
        print(f"Saved {len(y)} samples ({pos_count} players, {neg_count} non-players) to {out_npz}")
    else:
        print("0 samples collected; skipped saving dataset.")


if __name__ == "__main__":
    collect_from_video()