"""
example_pipeline.py
The recommended pattern for feeding the live drone video into your (slower) vision pipeline.

We do NOT process every decoded frame. DroneFeed keeps only the newest frame in `feed.latest`;
our loop grabs that newest frame at whatever rate we can sustain (~10 fps for homography).
This automatically skips stale frames, so you always process the freshest image and latency
stays low even if your processing is slower than the 30 fps video.

Run:
    python example_pipeline.py
"""

import time
import cv2

from drone_feed import DroneFeed


def run_homography(frame):
    """<<< YOUR baseball-field homography goes here. >>>

    Input:  `frame` -- a BGR numpy image (H, W, 3), identical to cv2.imread() output.
    Do:     detect field features -> mound-conic homography -> field/world coordinates
            -> (later) compute control setpoints for the drone.
    Return: whatever you want to display/use (here we just return the frame unchanged).
    """
    # placeholder -- drop your existing pipeline in here
    return frame


def main():
    feed = DroneFeed(max_width=1280, max_fps=30)
    feed.start(threaded=True)

    print("Waiting for the first frame...")
    while feed.latest is None:
        time.sleep(0.05)
    print("Video is live. Running the pipeline at ~10 fps. Press 'q' to quit.")

    target_hz = 10.0
    period = 1.0 / target_hz
    try:
        while True:
            t0 = time.time()

            frame = feed.latest            # newest frame; older ones are naturally skipped
            result = run_homography(frame)

            cv2.imshow("pipeline", result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # pace the loop to ~target_hz
            elapsed = time.time() - t0
            if elapsed < period:
                time.sleep(period - elapsed)
    finally:
        feed.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
