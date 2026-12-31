# ballfollow

Track a soccer ball from a DJI Mini 3 and work out what velocity commands the
drone should be given. Everything here runs **offline on your Mac against a
recorded video**. No drone, no phone, no Android app, no flying.

That is deliberate. Phases 1-3 of the build plan answer the only question that
matters — *can SAM 2 hold a 28-pixel ball while your legs keep crossing in front
of it* — and they cost you an afternoon and no risk.

---

## 0. Install

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1     # SAM 2 crashes on Apple Silicon without this
python3 -m venv ~/ballfollow-venv
source ~/ballfollow-venv/bin/activate
pip install torch torchvision opencv-python numpy
```

Then SAM 2 itself:

```bash
git clone https://github.com/facebookresearch/sam2 && cd sam2
pip install -e .
cd checkpoints && ./download_ckpts.sh && cd ../..
```

Check it:

```bash
python setup_check.py
```

Put `export PYTORCH_ENABLE_MPS_FALLBACK=1` in your `~/.zshrc` so you stop
forgetting it.

---

## 1. Prove the pipeline works, before you own any footage

```bash
python make_synthetic.py            # fake clip: white ball, green grass, occlusions
python track.py clips/synthetic.mp4 --method color
python control.py clips/synthetic_tracks.csv --shot side
python replay.py clips/synthetic.mp4
open clips/synthetic_overlay.mp4
```

You should see the ball ringed in blue, a line to frame centre, and green
arrows for the commanded forward speed and yaw rate. The arrows go amber when
the player walks in front of the ball and the tracker coasts.

`--method color` is a plain HSV threshold. It needs no SAM 2 and it is a
genuinely useful baseline — if SAM 2 can't beat it on your real footage, that
tells you something.

---

## 2. Your own footage

Fly manually, camera pitched down and **locked**, record at **1080p not 4K**
(the live downlink is 1080p regardless of what the SD card gets, and your
intrinsics have to match what you'll actually process).

- **Side shot:** ~8 m to your side, 6 m up, camera 37° down
- **Front shot:** ~8 m ahead, 4 m up, camera 27° down

Include the ugly cases on purpose: ball behind you, ball at the frame edge, you
standing over it, a sharp turn.

```bash
python track.py clips/side_01.mp4 --method sam2 --limit 900
```

It extracts frames, opens a window, you click the ball once, and it propagates.
`--limit 900` does the first 30 seconds — start there, it is much faster to
iterate on. `--point 940,600` skips the click if the window misbehaves.

Then:

```bash
python control.py clips/side_01_tracks.csv --shot side
python replay.py clips/side_01.mp4
```

---

## 3. Tune by watching, not by flying

Everything you'd want to change lives in **`config.py`**. Edit, re-run
`control.py` and `replay.py`, watch the video again. Thirty seconds a loop.

- Arrows twitchy → lower `k_yaw` / `k_forward`, or raise `DEADBAND`
- Arrows lag behind the ball → raise `T_DEAD_S` toward what you measure later
- Forward velocity pinned at the limit → lower `k_forward` (the script warns you)
- Drone would swing past centre and come back → lower `k_yaw`

Start sluggish. On a rail, sluggish is safe and legible. The failure you are
avoiding is a drone hunting back and forth while you're standing next to it.

---

## Files

| file | what it does |
|---|---|
| `config.py` | **every number.** Camera, shots, gains, limits. Edit this one. |
| `setup_check.py` | tells you what's installed and what isn't |
| `make_synthetic.py` | fake clip so you can test without footage |
| `track.py` | video → `_tracks.csv` (SAM 2, or a colour baseline) |
| `control.py` | tracks → `_commands.csv` (the control law) |
| `replay.py` | → `_overlay.mp4`, your debugging tool |
| `rail.py` | rail geometry for Phase 4. Unused offline, here so it's a drop-in. |

## What this deliberately does not do

No Kalman filter (add one only if the replay visibly oscillates). No 30 Hz
tracker (10 Hz is plenty against a half-second airframe). No gimbal control. No
bridge to the aircraft — that is Phase 4, and it's a separate project you start
only once the overlay looks right.

## Safety, for when you do fly

Your Mini 3 has **downward vision only** — no forward obstacle sensing at all.
It will not stop for you. That matters most in the front shot, where the drone
is ahead of you and you're running toward it. `LIMITS["min_range_m"]` in
`config.py` is the floor, `control.py` enforces it, and you should watch it work
from the side several times before you stand in front of it.

Someone else holds the controller. Every flight. You're the subject, so you
can't also be the safety pilot.
