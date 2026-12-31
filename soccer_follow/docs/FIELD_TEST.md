# Field test brief

Watch first, on the laptop, before you drive anywhere:

    clips/clipA_HUD.mp4     115 s, 92% tracked  <- the good run
    clips/clipB_HUD.mp4     203 s, includes a 24 s loss and the recovery

Regenerate either at any time:

    python3 hud.py clips/<clip>.MP4 --shot side
    python3 hud.py clips/<clip>.MP4 --start 40 --seconds 30    # one segment

## Reading the HUD

**Top banner** — state, shot geometry, range, bearing error, clock.
State colours: green TRACKING, amber COASTING, red HOLD, grey NO_LOCK.

**Centre of frame** — crosshair is where the ball is being steered to. The
small box around it is the deadband: inside it the controller commands
nothing. The thick arrow is *intent* — where the aircraft is being told to
go, horizontal = yaw, vertical = forward/back.

**COMMANDS (right)** — the four channels in real units, with each channel's
limit as full-scale, and a 10 s rolling trace of yaw and forward.

**WHAT GOES TO THE AIRCRAFT (bottom left)** — the two RC gimbals as the
aircraft would see them, and underneath, the literal string that would be
sent as `POST /send/stick`. The dotted ring is `STICK_SCALE`. If a dot is
pinned to that ring, the controller wants more authority than config allows.

## The one check that matters before arming

**Sign.** Ball left of centre must produce an arrow pointing left and a
negative `lx`. Ball below centre must produce forward. Confirm both in the
HUD, then confirm them again on the bench with props off. A sign error here
does not degrade gracefully — the drone runs away from the ball at whatever
authority you have given it.

In `clipA_HUD.mp4` the signs are correct: ball left, arrow left, `lx`
negative.

## What the current config can actually command

|          | max command | stick | |
|----------|------------|-------|---|
| yaw      | 0.35 rad/s | 0.233 | |
| forward  | 4.0 m/s    | 0.400 | clamped to 0.30 |
| lateral  | 2.5 m/s    | 0.250 | |
| vertical | 1.5 m/s    | 0.500 | clamped to 0.30 |

Nothing pinned the ring across either clip (0.0% of frames), so on this
footage the system is asking for gentle inputs. That is the right place to
start — but remember `STICK_MS_PER_UNIT` is still a **guess**, so "0.233 of
a stick" currently means an unknown number of m/s.

## Getting video to the laptop

This is the part that is not obvious, and it is worth reading once rather
than discovering at the field.

**The phone does not serve video. It publishes it — to your laptop.**

    phone (WildBridge) --WHIP/WebRTC--> MediaMTX on the MAC --RTSP--> live.py

And it only starts publishing when something connects to its **telemetry**
port. WildBridge's `onFirstClientConnected` takes the connecting client's IP,
builds `http://<that-ip>:8889/<drone_name>/whip`, and starts the stream. So
the order is fixed:

1. `brew install mediamtx` (once)
2. `./start_video.sh` — leave it running
3. `python3 live.py ...` — it connects telemetry first, *then* opens RTSP

`live.py` does step 3 in the right order on its own. If you ever open the
RTSP URL first, you will wait forever for a stream nobody asked for.

One gotcha: WildBridge starts WHIP on the **first** telemetry client. If
something else already connected (an earlier run, the video dashboard),
restart the app before you try again.

## Networking: three arrangements, pick by where you are

The bridge speaks HTTP, TCP and UDP, and the video is WebRTC. All of it needs
an IP network between the Mac and the phone. **Bluetooth cannot carry it** --
see the note at the end of this section.

**At the desk (use this one).** Put the A16 on your home Wi-Fi, same network
as the Mac. No hotspot at all. The Mac keeps its internet, nothing
disconnects, and `check_link.py --discover` finds the phone by UDP broadcast
exactly the same way. This is the right arrangement for every bench test.

    A16 -> home Wi-Fi        Mac -> home Wi-Fi (unchanged)

If discovery comes up empty on a home network, the router is probably
isolating clients from each other. Read the phone's IP off the WildBridge
screen and pass `--host <ip>` instead; that is a direct connection and
doesn't need broadcast.

**At the field, simple.** Phone hotspot, Mac joins it. If the A16 has a data
plan you still have internet -- the hotspot routes you through its mobile
data, it does not cut you off. If the A16 has no SIM the hotspot is
LAN-only: everything in this guide still works, you just can't reach
anything online while you're on it.

**At the field, with internet.** Two interfaces at once. Wi-Fi joins the A16's
hotspot for the drone; a second phone (your iPhone) tethered over **USB**
carries the internet. macOS routes them separately without complaint. Note
the A16's own USB-C port is taken by the RC cable, so USB-tethering *that*
phone is not an option.

> **Why not Bluetooth.** Bluetooth PAN tops out around 1-2 Mbit/s in
> practice with latency in the tens of milliseconds and heavy jitter. The
> 720p WebRTC stream alone runs several Mbit/s, and it is feeding a 20 Hz
> control loop where jitter turns straight into overshoot. Commands and
> telemetry are only a few kB/s and would fit fine -- the video is what makes
> it impossible, and video is the whole point. There is also no supported
> WildBridge transport for it: the app serves HTTP on 8080 and TCP on 8081
> and publishes WHIP over IP.

> **Keep the hotspot away from the controller.** OcuSync uses 2.4 and 5.8
> GHz. A hotspot radiating inches from the RC can cost you drone downlink
> range. If the video from the aircraft degrades when the hotspot comes up,
> that is the cause.

## Before you leave the house

    ./start_video.sh                  # terminal 1, leave running
    python3 check_link.py --discover  # terminal 2

`check_link.py` walks the whole chain — MediaMTX, discovery, HTTP, telemetry,
whether the phone started publishing, whether frames actually decode — and
tells you which link is broken instead of leaving you to guess. Ten seconds,
and it is the difference between a session and an afternoon.

## Order of operations at the field

You do not need to take the props off. Virtual stick does nothing meaningful
on the ground anyway -- the useful tests all happen in the air.

**The abort is the RC, and it lives in the aircraft.** WildBridge latches
manual override the moment a stick passes its deadzone: it disables virtual
stick and rejects every autonomous command after that. It does not depend on
this laptop, the wifi, or any of my code. Hands on the controller, always.

**0. Bench, before you drive.** `./start_video.sh`, then
`python3 check_link.py --discover`. Ten seconds, tells you which link is
broken before you are standing in a field.

**1. Take off with the RC as normal.** Climb to 12-15 m, open space, hover.

**2. Calibrate the sticks.** `python3 calibrate.py --host <ip> --live`
About 90 seconds. It pulses one axis at a time, positive then an equal
negative so net drift is near zero, and reads the achieved rate out of
telemetry. Paste the `STICK_MS_PER_UNIT = ...` line it prints into config.py.
Until this is done, every gain in the file is scaled by an unknown factor.

**3. Dry run, ball on the ground.** `python3 live.py --discover` with **no**
`--live`. Nothing is sent. Watch the HUD: does the marker stay on the ball,
and does the intent arrow point *toward* it? That is the sign check.

**4. First armed test: stationary ball, you standing well clear.**
`python3 live.py --discover --live`, SPACE to arm. It should centre the ball
and stop. If it hunts, halve `k_yaw` before touching anything else.

**5. Walk with the ball. Then jog. Then dribble.**

## The gimbal

WildBridge exposes four endpoints — `/send/gimbal/{pitch,rel_pitch,yaw,rel_yaw}`,
each taking `roll,pitch,yaw` in degrees. Verified against the app source, not
guessed.

**On the Mini 3 only pitch does anything.** The gimbal is two-axis (pitch,
plus roll for stabilisation); there is no commandable pan. The yaw endpoints
will be accepted and move nothing. Horizontal centring therefore has to come
from yawing the whole aircraft — which is what the system already does, and
why the gimbal changes less than you would expect.

Vertical centring is the part the gimbal can take over, and only one of the
two loops may own it:

| | `--vertical forward` (default) | `--vertical gimbal` |
|---|---|---|
| centres vertically by | flying forward/back | pitching the camera |
| forward/back driven by | vertical image error | **range** error |
| range is | a readout | **a control input** |
| bad `D_SCALE` costs | nothing | a wrong stand-off distance |
| validated on your footage | yes | no |

They cannot both chase the vertical error. The gimbal would null it within a
few frames, the aircraft would see zero error, and it would sit at whatever
distance it happened to be at. So enabling the gimbal moves forward/back onto
range — **calibrate `D_SCALE` first.**

Mock testing found the sharp edge of that: one bad frame reported the ball at
22 m instead of 10, and the range loop commanded 4 m/s straight at the
subject. The filtered range is now rate-limited to `MAX_RANGE_RATE_MS`
(8 m/s, the fastest the geometry can actually change) and the range loop is
capped at `V_FWD_GIMBAL` (2 m/s). The same spike now produces 1.3 m/s.

### Constant depression angle (`--vertical angle`)

The drone already knows two things well: how high it is, and where the camera
is pointed. With where the ball sits in the frame, that closes a triangle:

    theta = gimbal_pitch - vertical_bearing_of_ball
    R     = alt / sin(theta)          slant range
    g     = alt / tan(theta)          ground distance

`--vertical angle` holds `theta` constant: the gimbal centres the ball
(fast inner loop) and forward/back moves the aircraft until the angle the
gimbal settles at is the angle you asked for (slow outer loop, `k_angle`
deliberately small so the two do not fight).

Why this is better than holding a range:

* altitude and gimbal pitch are smooth telemetry. Ball diameter is a ~17 px
  blob that jitters several pixels a frame. **Range never enters the loop**,
  so the bad-diameter spike that commanded 4 m/s cannot happen at all.
* it needs **no `D_SCALE`**. Nothing to calibrate with a tape measure.
* subtracting the ball's vertical bearing from the gimbal angle makes the
  measurement valid *while the gimbal is still slewing*, so the outer loop
  never waits on the inner one.

Set the angle in `config.HOLD_ANGLE_DEG` (side 38, front 30). At 6 m up:

| theta | slant | ground |
|-------|-------|--------|
| 30 deg | 12.0 m | 10.4 m |
| 38 deg |  9.7 m |  7.7 m |
| 45 deg |  8.5 m |  6.0 m |
| 60 deg |  6.9 m |  3.5 m |

45 deg puts the drone as far away as it is high. That is steeper than it
sounds: it flattens the player and takes the speed out of the shot. 30-40 is
the range that keeps the run legible. Your existing side shot (6 m alt,
8 m lateral, 37 deg) already sits on this curve, which is a good sign.

The geometry also runs in the default `forward` mode, where the gimbal pitch
is simply the constant you set. It costs nothing and gives you a second,
independent range for free.

### Calibrating D_SCALE without a tape measure

The two ranges -- one from the triangle, one from the ball's diameter -- are
independent, so their ratio *is* `D_SCALE`. `live.py` prints it at exit and
`hud.py --alt <metres>` prints it for a recorded clip. Neither ever writes it:
a system that silently retunes the thing measuring it is one you can no longer
explain.

    python3 hud.py clips/<clip>.MP4 --alt 6.0

There is also a stuck-gimbal check: if the pitch command sits at a mechanical
limit while the ball is still badly off-centre, the loop is open — command
rejected, camera obstructed, or the sign inverted — and `live.py` prints a
warning and tells you to disarm. Fly `forward` mode first regardless; it is
the one the footage validated.

## Known limits of what has been tested

- The detector is tuned for **this** ball on **this** dry field in **sun**.
  White ball, green grass, or overcast all move the thresholds
  (`config.BALL_HSV`).
- Both clips were hand-flown, so nothing here validates closed-loop
  behaviour — only perception and the arithmetic downstream of it.
- Longest real dropout with the ball actually in frame was 1.6 s, which
  exceeds `LOSS_HOLD_S` (1.5 s). Expect an occasional hard HOLD.
