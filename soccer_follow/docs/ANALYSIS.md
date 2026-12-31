# What your two clips say about this system

Both clips: 1280x720, 30 fps, hand-flown from the side, sunlit dry grass.
Everything below was produced by `analyze_clip.py`, which runs the real
detector and the real `controller.py` — the same two files that fly the
drone. Nothing here is a simulation of the control law; it *is* the control
law, fed your footage.

Watch: `clips/clipA_tracked.mp4`, `clips/clipB_tracked.mp4`.

## Numbers

|                          | clip A (115 s) | clip B (203 s) |
|--------------------------|---------------|---------------|
| ball detected            | **92.2 %**    | 72.7 %        |
| longest dropout          | 1.6 s         | 23.8 s\*      |
| range estimate, median   | 8.5 m         | 8.6 m         |
| bearing error, median    | 7.5°          | 27.5°         |
| bearing error, p90       | 18.1°         | 51.6°         |
| yaw command saturated    | 5.1 % frames  | 36.1 % frames |

\* the 23.8 s "dropout" in clip B is the drone pointed at empty grass — the
ball is genuinely not in frame. The detector correctly reported *lost*
rather than inventing a target, which is the behaviour that matters.
Excluding that stretch, clip B detects ~82 %.

## What the footage changed in the code

**1. The ball is not white and it is not the colour I assumed.**
Measured on your frames: ball hue ~30, saturation ~58, value ~250. Dry grass:
hue ~26, saturation ~68, value ~143. Hue and saturation *overlap almost
exactly* — the ball is no more yellow and slightly less saturated than the
grass around it. The only channel that separates them is brightness. The old
`ColorTracker` looked for a low-saturation bright blob, i.e. a white ball; on
this field it would have chased the concrete curb and your shoes.

**2. A tracker that can't admit it's lost is worse than one that fails.**
The first version I ran on your clip reported a **100 % detection rate** and
was tracking a sunlit patch of dry grass about 50 px from the ball. The
brightness floor was low enough to admit grass, and the local search window
then re-found that same patch every frame, so the miss counter never fired.
It looked perfect in the summary and was completely wrong in the montage.
Fixed three ways, all in `detector.py`: an absolute floor set above the
grass's 95th percentile (V=225), a *relative* contrast test inside the search
window (the ball must out-shine its own neighbourhood by 45), and a
jump/size sanity check that forces a full re-scan the moment the lock stops
making sense. Detection dropped to 92 % and became real.

**3. Range was 24 % long.** In direct sun the bottom of the ball sits in its
own shadow and never crosses the threshold, so the measured blob is smaller
than the ball. Half-max profile over 83 frames: true diameter is 1.24x the
thresholded blob. That's `config.D_SCALE`. With it, median range comes out
8.5 m — which matches how you were actually flying. **Still calibrate it
once for real**: ball on the ground at a tape-measured 10 m, hover, read
`range_m` off the HUD, adjust until it reads 10.

**4. The controller had a divergence bug your footage found.**
During clip B's 24 s blackout the coasting term integrated unchecked and the
bearing estimate reached **250°**. Commands were faded to zero so nothing
would have moved — but the instant the ball reappeared, the filter blended
the new measurement into that garbage state, which is a violent lurch on
re-acquisition. Now: coasting stops at `LOSS_HOLD_S`, bearings clamp at
`MAX_BEARING_RAD`, and re-acquiring after a real loss snaps to a fresh lock
instead of blending. Same footage now peaks at 51.6°.

**5. Frame size is part of the control law.** `Controller` took its focal
length from `config.PROC_W` (1920) while your link delivers 1280. Every
bearing would have been computed 1.5x too small and every gain would have
felt sluggish for reasons no amount of gain tuning would fix. `Controller`
now takes `width`/`height`, and `live.py` reads them off the first real
frame.

## What this does not tell you

Both clips were hand-flown, so the yaw saturation (36 % of clip B) is the
controller reacting to *your* flying, not evidence about closed-loop
behaviour. Nothing here validates the loop — only the perception feeding it
and the arithmetic downstream. The two numbers still unmeasured are the ones
that decide whether the first flight works: `STICK_MS_PER_UNIT` (currently a
guess) and the true end-to-end latency `T_DEAD_S`.

## Open

- Calibrate `D_SCALE` against a tape measure.
- Calibrate `STICK_MS_PER_UNIT` — props off, then a low hover.
- The detector is tuned for *this* ball on *this* dry field. A white ball, a
  green field, or overcast light all move the thresholds. `config.BALL_HSV`
  is where they live.
