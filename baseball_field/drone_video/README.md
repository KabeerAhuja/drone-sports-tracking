# Drone video → Mac (Python/OpenCV)

Live low-latency video from the **DJI Mini 3 Pro** (through the **RC Pro** controller) into
Python, as OpenCV-ready numpy frames. No Kotlin, no app changes — it reuses the same scrcpy
pipe over USB that you already saw working.

## How the video gets here

```
Drone  --O3 radio-->  RC Pro (DJI app, video on screen)  --USB cable-->  Mac
                                     |                                     |
                    scrcpy server encodes screen to H.264      py-scrcpy-client decodes
                    and streams it over adb (USB)              -> BGR numpy frame -> OpenCV
```

Because it mirrors the controller **screen**, frames include the DJI app's HUD overlays.
That's fine for building the pipeline; a clean overlay-free feed is the later upgrade
(custom `ICameraStreamManager` socket bridge on the controller).

## One-time setup

```bash
pip install scrcpy-client opencv-python numpy
```

## Before every run

1. Controller plugged into the Mac. Use a **USB-2 cable / hub (+ ferrite)** so the tether
   doesn't jam the drone's 2.4 GHz video link. Keep the controller's **WiFi off**.
2. `adb devices` lists the controller (e.g. `4QQZMAE0050K91  device`).
3. The **DJI app is open on the controller and showing live video**.

## Run

Just see the feed on your Mac:
```bash
python drone_feed.py
```
Press **q** in the window to quit. The green text shows live FPS and resolution.

Run the pipeline template (~10 fps, where your homography plugs in):
```bash
python example_pipeline.py
```

## Files

- `drone_feed.py` — `DroneFeed` class (keeps the newest frame in `feed.latest`) + a preview app.
- `example_pipeline.py` — the recommended "poll newest frame at your own rate" integration;
  put your homography inside `run_homography(frame)`.

## Plugging in your homography

```python
from drone_feed import DroneFeed
feed = DroneFeed(); feed.start()
while feed.latest is None:  # wait for first frame
    pass
frame = feed.latest         # BGR numpy image -> your existing pipeline
```

## Knobs (latency vs quality)

`DroneFeed(max_width=1280, max_fps=30, bitrate=8_000_000)`
- Lower `max_width` (e.g. 960) → less CPU + lower latency.
- `max_fps` caps frame rate; your pipeline can still run slower and just skip frames.

## Troubleshooting

- **`No device found`** → controller not plugged in / not authorized. Run `adb devices`.
- **Black or frozen frame** → the DJI app isn't in the foreground showing video. Open it.
- **Install trouble with `scrcpy-client`** → make sure you're on the same Python that has
  `av` installed (`python -c "import av, scrcpy, adbutils"` should print nothing / no error).
- **Choppy feed** → the USB tether interference issue; use a USB-2 cable + ferrite, add
  cable length/distance, keep controller WiFi off.
