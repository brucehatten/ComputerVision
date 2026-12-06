import time
import cv2


class LocalVideoReader:
    def __init__(self, video_path, default_fps=30.0):
        self.video_path = video_path
        self.default_fps = default_fps
        self.cap = None


    def open(self):
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video file: {self.video_path}")
        return self

    def get_frame_delay_ms(self):
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap is not None else 0.0
        if not fps or fps <= 1.0 or fps > 240.0:
            fps = self.default_fps
        return 1000.0 / fps

    def read_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return False, None
        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


if __name__ == "__main__":
    VIDEO_PATH = "SampleVideo.mp4"
    reader = LocalVideoReader(VIDEO_PATH).open()
    target_ms = reader.get_frame_delay_ms()

    try:
        while True:
            loop_start = time.perf_counter()

            ret, frame = reader.read_frame()
            if not ret:
                break
            cv2.imshow("Test Clip", frame)

            elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
            wait_ms = max(1, int(round(target_ms - elapsed_ms)))

            if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                break
    finally:
        reader.release()
        cv2.destroyAllWindows()