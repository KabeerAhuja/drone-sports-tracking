"""
drone_feed.py
Low-latency live video from a DJI Mini 3 Pro (via the RC Pro controller) into Python/OpenCV.

Data path:
    Drone  --O3 radio-->  RC Pro (DJI app showing video on screen)
    RC Pro --USB cable-->  Mac (this script)

The scrcpy *server* runs on the controller, H.264-encodes what's on its screen, and streams
it over the USB cable via adb. py-scrcpy-client decodes it here into BGR numpy frames -- the
exact format OpenCV / your homography code expects.

Requirements (run once):
    pip install scrcpy-client opencv-python numpy
    # scrcpy-client also pulls in `av` (ffmpeg) and `adbutils`.

Before running:
    - Controller plugged into the Mac (USB-2 cable/ferrite to avoid drone-video interference).
    - `adb devices` lists the controller.
    - The DJI app is open on the controller and showing the live video.

Run the preview:
    python drone_feed.py
Press 'q' in the video window to quit.
"""

import time
import argparse

import cv2
import adbutils
# scrcpy-client 0.4.1 imports a private name `_AdbStreamConnection` that newer
# adbutils renamed/removed. It's only used as a type annotation (never called),
# so alias it before importing scrcpy so the import succeeds on current adbutils.
if not hasattr(adbutils, "_AdbStreamConnection"):
    adbutils._AdbStreamConnection = getattr(adbutils, "AdbConnection", object)
import scrcpy


class DroneFeed:
    """Wraps py-scrcpy-client and always keeps the newest frame in `self.latest`.

    Two ways to consume frames:
      1. Poll `feed.latest` from your own loop (recommended for a slower vision
         pipeline -- you always get the freshest frame, stale ones are dropped).
      2. Override `process_frame(frame)` -- called on every decoded frame, but it
         runs on the scrcpy decode thread, so keep it fast (no GUI, no blocking).
    """

    def __init__(self, serial=None, max_width=1280, bitrate=8_000_000, max_fps=30):
        if serial is None:
            devices = adbutils.adb.device_list()
            if not devices:
                raise RuntimeError(
                    "No device found. Plug in the controller and confirm `adb devices` lists it."
                )
            serial = devices[0].serial
            print(f"[drone_feed] Using device: {serial}")

        self.serial = serial
        self.latest = None          # most recent BGR numpy frame (H, W, 3)
        self.total_frames = 0
        self._count = 0
        self._last_t = time.time()
        self.fps = 0.0

        self.client = scrcpy.Client(
            device=serial,
            max_width=max_width,    # scale down = lower latency + less CPU
            bitrate=bitrate,
            max_fps=max_fps,
            block_frame=True,       # only fire the callback on real frames
            stay_awake=True,        # keep the controller screen on
        )
        self.client.add_listener(scrcpy.EVENT_FRAME, self._on_frame)

    def _on_frame(self, frame):
        if frame is None:
            return
        self.latest = frame
        self.total_frames += 1

        # rolling FPS (updated once per second)
        self._count += 1
        now = time.time()
        dt = now - self._last_t
        if dt >= 1.0:
            self.fps = self._count / dt
            self._count = 0
            self._last_t = now

        self.process_frame(frame)

    def process_frame(self, frame):
        """Override this to run work on every frame (decode-thread; keep it fast)."""
        pass

    def start(self, threaded=True):
        self.client.start(threaded=threaded)

    def stop(self):
        try:
            self.client.stop()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Preview the DJI drone feed on the Mac.")
    parser.add_argument("--serial", default=None, help="adb device serial (default: auto-detect)")
    parser.add_argument("--width", type=int, default=1280, help="max frame width (px)")
    parser.add_argument("--fps", type=int, default=30, help="max frames per second")
    parser.add_argument("--bitrate", type=int, default=8_000_000, help="stream bitrate (bits/s)")
    args = parser.parse_args()

    feed = DroneFeed(serial=args.serial, max_width=args.width,
                     bitrate=args.bitrate, max_fps=args.fps)
    feed.start(threaded=True)
    print("[drone_feed] Streaming. Press 'q' in the video window to quit.")

    try:
        while True:
            frame = feed.latest
            if frame is not None:
                disp = frame.copy()
                cv2.putText(
                    disp,
                    f"{feed.fps:4.1f} fps   {disp.shape[1]}x{disp.shape[0]}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                )
                cv2.imshow("DJI drone feed (press q to quit)", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        feed.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
