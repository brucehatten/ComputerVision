import time
import cv2
import yt_dlp


class YouTubeStreamReader:
    def __init__(self, youtube_url, fmt="best[ext=mp4]/bestvideo/best", js_runtime=None, default_fps=30.0):
        self.youtube_url = youtube_url
        self.fmt = fmt
        self.js_runtime = js_runtime
        self.default_fps = default_fps
        self.cap = None
        self.stream_url = None

    def _resolve_stream_url(self):
        ydl_opts = {
            "format": self.fmt,
            "quiet": True,
        }
        if self.js_runtime:
            ydl_opts["js_runtimes"] = {self.js_runtime: {}}

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(self.youtube_url, download=False)
            if "url" in info:
                return info["url"]

            requested_formats = info.get("requested_formats") or []
            for item in requested_formats:
                if item.get("url"):
                    return item["url"]

            raise RuntimeError("Could not resolve a direct video stream URL.")

    def open(self):
        self.stream_url = self._resolve_stream_url()
        self.cap = cv2.VideoCapture(self.stream_url, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open stream with OpenCV.")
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

    def reopen(self):
        self.release()
        return self.open()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


if __name__ == "__main__":
    YOUTUBE_URL = "https://www.youtube.com/watch?v=aAvYYNliddM"
    reader = YouTubeStreamReader(YOUTUBE_URL).open()
    target_ms = reader.get_frame_delay_ms()

    frame_count = 0
    try:
        while True:
            loop_start = time.perf_counter()

            ret, frame = reader.read_frame()
            if not ret:
                print("Frame read failed or stream ended.")
                break

            frame_count += 1
            if frame_count % 60 == 0:
                print(f"Frames read: {frame_count}")

            cv2.imshow("YouTube Stream", frame)

            elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
            wait_ms = max(1, int(round(target_ms - elapsed_ms)))

            if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                break
    finally:
        reader.release()
        cv2.destroyAllWindows()