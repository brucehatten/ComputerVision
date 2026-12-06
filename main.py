from pathlib import Path
import time
import cv2

from localVideo import LocalVideoReader
from Puck import PuckDetector
from Tracker import PuckTracker
from puckTrail import OpticalFlowTrail
from Player import PlayerTracker
from MachineLearning.PlayerClassifier import PlayerClassifier
from Player import PlayerTracker

clf = PlayerClassifier.load("player_clf.pkl")
players = PlayerTracker(classifier=clf)


def main():
    base_dir = Path(__file__).resolve().parent
    video_path = base_dir / "StationaryVideo.mp4"

    reader = LocalVideoReader(str(video_path)).open()
    detector = PuckDetector(
        dark_thresh=125,
        motion_thresh=12,
        min_area=3.0,
        max_area=180.0,
        max_aspect_ratio=4.5,
        min_ice=0.30,
        top_ignore_ratio=0.20,
        bottom_ignore_ratio=0.12,
    )
    players = PlayerTracker()
    tracker = PuckTracker(gate=35.0, max_missed=8, lock_frames=3)
    trail = OpticalFlowTrail(max_len=20, max_flow_step=25.0, max_anchor_jump=30.0)
    prev_gray = None

    target_ms = reader.get_frame_delay_ms()

    cv2.namedWindow("Puck Tracker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Puck Tracker", 1080, 720)
    cv2.namedWindow("Active Mask", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Active Mask", 1080, 720)

    paused = False
    pending_click = None
    last_frame = None
    last_candidates = []
    last_mask = None

    def on_mouse(event, x, y, flags, param):
        nonlocal pending_click
        if event == cv2.EVENT_LBUTTONDOWN:
            pending_click = (x, y)

    cv2.setMouseCallback("Puck Tracker", on_mouse)

    try:
        while True:
            loop_start = time.perf_counter()

            if not paused:
                ret, frame = reader.read_frame()
                if not ret:
                    break

                candidates, gray, mask = detector.detect_candidates(frame)
                scene_cut = prev_gray is not None and detector.is_scene_cut(prev_gray, gray)

                if scene_cut:
                    tracker.reset()
                    trail.reset()
                prev_gray = gray

                player_tracks, player_fg = players.update(frame)
                track_result = tracker.update(candidates)
                anchor = None
                if track_result is not None and track_result[2] == "detected":
                    anchor = (track_result[0], track_result[1])
                elif track_result is None:
                    trail.clear_points()

                trail.step(gray, anchor=anchor, reset_flow=scene_cut)

                last_frame = frame
                last_candidates = candidates
                last_mask = mask
            else:
                track_result = None

            if pending_click is not None and last_frame is not None:
                cx, cy = pending_click
                pending_click = None
                seeded = tracker.seed((cx, cy))
                paused = False

                ret, frame = reader.read_frame()
                if not ret:
                    break
                candidates, gray, mask = detector.detect_candidates(frame)
                scene_cut = prev_gray is not None and detector.is_scene_cut(prev_gray, gray)
                if scene_cut:
                    tracker.reset()
                    trail.reset()
                    players.reset()
                    track_result = None
                else:
                    prev_gray = gray
                    track_result = tracker.update(candidates) or seeded

                anchor = (track_result[0], track_result[1]) if track_result is not None else (cx, cy)
                trail.step(gray, anchor=anchor, reset_flow=scene_cut)

                last_frame = frame
                last_candidates = candidates
                last_mask = mask

            if last_frame is not None:
                debug_frame = last_frame.copy()

                for cand_x, cand_y, *_ in last_candidates:
                    cv2.circle(
                        debug_frame,
                        (int(round(cand_x)), int(round(cand_y))),
                        3,
                        (255, 255, 0),
                        1,
                    )

                trail.draw(debug_frame)
                players.draw(debug_frame, player_tracks)

                if track_result is not None:
                    tx, ty, status = track_result
                    pt = (int(round(tx)), int(round(ty)))
                    ring_color = (0, 255, 0) if status == "detected" else (0, 165, 255)
                    cv2.circle(debug_frame, pt, 12, ring_color, 2)

                cv2.imshow("Puck Tracker", debug_frame)
                if last_mask is not None:
                    cv2.imshow("Active Mask", last_mask)

            elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
            wait_ms = 0 if paused else max(1, int(round(target_ms - elapsed_ms)))
            key = cv2.waitKey(wait_ms) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
    finally:
        reader.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()