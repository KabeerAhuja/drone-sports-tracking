# Drone sports tracking

**A consumer drone that films a game by itself, using only its camera.** A laptop watches the live video from a DJI Mini 3, works out where the action is, and steers the drone to keep it in frame.

I'm Kabeer Ahuja, an FAA-certified drone pilot and private pilot. Filming a match from the air normally takes a pilot who does nothing else. I built this to see how much of that job software could do, then tested it outdoors and fixed what broke.

| Soccer: follows the ball | Baseball: understands the field |
|---|---|
| ![Drone following a soccer ball in flight](media/soccer-follow.gif) | ![Baseball field mapped in drone video](media/baseball-field-mapping.gif) |
| A real flight, seen from the drone. The software is flying: it moved about 28 m along the sideline in 13 seconds to stay with the ball. | Live drone video. The software finds the foul lines and mound, then places the player on a map in feet. |

## Results

- **Flew it for real.** Soccer following was flown outdoors in September 2026, with a safety pilot able to take over at any time.
- **Three times faster to settle on the ball:** 14.6 s down to 4.7 s with no overshoot, by changing one thing per flight.
- **Ball found in 97% of frames** in a separate two-minute test recording (3,367 of 3,462).
- **Field mapping at about 10 frames a second** on live video, with 2 to 4.5 feet of error at the field markers in the frames I checked.

| Project | What it does | Status |
|---|---|---|
| [`soccer_follow/`](soccer_follow) | Finds a soccer ball and flies the drone along a sideline "rail" to keep it in frame | Flown outdoors |
| [`baseball_field/`](baseball_field) | Maps a baseball field in feet and tracks where players are on it | Runs on live and recorded video. It does not control the drone |

## Try it without a drone

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy opencv-python pytest
python -m pytest
```

The tests fly a simulated soccer mission, track a synthetic ball through occlusions, and check the baseball field geometry and player tracker.

To watch the simulated mission:

```bash
cd soccer_follow
python sim_mission.py --verbose
```

## How the soccer system works

```
DJI Mini 3 -> controller -> Android phone (WildBridge) -> laptop
                                                          |  detect the ball
                                                          |  estimate bearing and range
                                                          |  predict ahead for delay
DJI Mini 3 <- controller <- Android phone (WildBridge) <- velocity commands
```

The mission climbs to a set height, searches for the ball, then locks onto a straight rail and moves along it with the ball.

### What flight testing changed

- **Stick calibration.** The first guess at how far a stick input moves the drone was wrong by about 2x on every axis measured. In-flight calibration replaced it.
- **Follow gain.** One change per flight cut the time to settle on the ball from 14.6 s to 4.7 s with no overshoot.
- **Video stalls.** The link stalled about 21 times a minute. Commands now fade out as a frame ages instead of cutting off, and reach zero after 0.8 s.
- **False confidence.** An early detector reported 100% tracking while following a patch of sunlit grass. Brightness, contrast and jump checks fixed it. The honest figure on that clip was 92%.

More detail is in [`soccer_follow/docs/ANALYSIS.md`](soccer_follow/docs/ANALYSIS.md) and the comments in `config.py`.

### Known limits

- Detection depends on light, ball and grass colour. Later flights had long stretches without a confident detection.
- Wi-Fi dropouts interrupted some sessions.
- The Mini 3 has no forward or side obstacle sensing.

## How the baseball system works

1. Fine-tuned models find the foul lines, the pitcher's rubber and the infield edge.
2. A solver combines those points, lines and the infield circle into a camera-to-field mapping in feet.
3. People are detected, projected to field coordinates, and tracked with a filter that rejects physically impossible speeds.

The trained weights are not included, so the live baseball scripts need your own models. The geometry and tracking modules run without them.

One useful negative result: jersey numbers were unreadable from 31 m up. See [`docs/jersey-number-findings.md`](baseball_field/docs/jersey-number-findings.md).

## Safety

`soccer_follow/live.py --live` moves a real aircraft. Bench test with the propellers off, keep a pilot on the controller for every flight, and follow local rules. In the US that includes FAA requirements. Read [`FIELD_TEST.md`](soccer_follow/docs/FIELD_TEST.md) first.

## About this release

This is a cleaned-up release of private work from 2026, so the commit history starts here. Flight logs, raw video and trained weights are left out.

## Credits

- [WildBridge](https://github.com/WildDrone/WildBridge) (MIT, now [Lyrebird](https://github.com/SDU-UAS-Center/lyrebird)) connects to the DJI controller. It is installed separately and not copied here.
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and [SAM 2](https://github.com/facebookresearch/sam2) are optional dependencies.
