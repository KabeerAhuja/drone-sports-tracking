"""All the numbers in one place. Edit this, not the other files."""

# ---------------------------------------------------------------- camera
# DJI Mini 3: 1/1.3" sensor, 24 mm equivalent, 82.1 deg DIAGONAL field of view.
# On a 16:9 frame that is 74.4 deg horizontally.  f_px = (W/2) / tan(HFOV/2)
# These are good enough to start. Calibrate properly later if you care.
HFOV_DEG = 74.4

# Record and process at 1080p. The live downlink is 1080p regardless of what
# the aircraft writes to its SD card, so matching it now saves you a surprise.
PROC_W, PROC_H = 1920, 1080

BALL_DIAMETER_M = 0.22          # size 5 football

# The detector measures the BRIGHT part of the ball, not the ball. In direct
# sun the lower third sits in its own shadow and never crosses the threshold,
# so the measured blob is smaller than the ball and the range comes out long.
# Measured over 83 frames of 2026-09-05 footage: true (half-max) diameter is
# 1.24x the thresholded blob. CALIBRATE THIS ONCE: put the ball on the ground
# at a tape-measured 10 m, hover, read range_m off the HUD, and scale until it
# reads 10. Everything downstream of range depends on this one number.
#
# It belongs to the DETECTOR, not to the ball: a thresholded blob needs the
# correction, a YOLO box already covers the whole ball and needs none. Each
# detector carries its own d_scale and the controller uses that one.
D_SCALE = 1.24

# Ball appearance, measured from the 2026-09-05 clips rather than guessed.
# The surprise: the ball's HUE (~30) and its SATURATION (~58) are both inside
# the dry-grass distribution (H ~26, S ~68). Only VALUE separates them --
# ball ~250, grass ~143, grass p95 ~187. So brightness is the key and hue only
# rejects grey (concrete, white shoes, field lines).
BALL_HSV = dict(
    h_lo=15, h_hi=45,
    s_min=25,
    v_min=225,          # global scan: the OUTDOOR floor, above dry-grass p95.
                        # Used as a ceiling on the adaptive value below.
    v_margin_global=80, # what actually decides it: the ball must be this much
                        # brighter than the frame's median. Outdoors the median
                        # is ~143, so this lands on 223 -- the number measured
                        # from the footage falls straight out. Indoors, where
                        # the median might be 90, it follows the light down
                        # instead of demanding sunlight that is not there.
    v_min_floor=115,    # ...but never go below this; under it everything is
                        # noise and the detector will lock onto a lampshade
    v_min_local=175,    # inside a confirmed window only
    v_margin_local=45,  # ...and must out-shine the local median by this much
    min_area=60, max_area=6000,
    min_fill=0.35, min_circ=0.30,
    window_scale=5.0, max_miss=20,
)

# ---------------------------------------------------------------- shots
# ground_dist = altitude / tan(camera_pitch).  With a FIXED camera, the pitch
# angle you set on the ground is what chooses your following distance.
SHOTS = {
    "side": dict(
        # 5.0, not 6.0. Flight 162808 held 6.0 m cleanly but it framed higher
        # than wanted. With the camera parked at 30 deg the stand-off follows
        # altitude directly -- ground = 1.73 x altitude -- so this is 8.7 m
        # back instead of 10.4. Override per flight with --altitude.
        altitude_m      = 5.0,
        lateral_m       = 8.0,     # rail this far to the side of your run
        along_offset_m  = 0.0,     # abreast of the ball
        camera_pitch_deg= 37.0,
    ),
    "front": dict(
        altitude_m      = 4.0,
        lateral_m       = 0.0,     # rail lies on your run line
        along_offset_m  = 8.0,     # drone leads the ball by this much
        camera_pitch_deg= 27.0,
    ),
}

# ---------------------------------------------------------------- control
# Start sluggish. On a rail, sluggish is safe and legible; the failure you are
# avoiding is a drone hunting back and forth while you are next to it.
GAINS = dict(
    k_yaw     = 0.9,      # rad/s per rad of bearing error
    # MEASURED 2026-09-06, flight 133543. In "forward" mode this gain is the
    # ONLY vertical authority there is: the camera does not move, so the only
    # way to raise the ball in frame is to fly further away. The ball sat
    # 62 px = 3.7 deg = 0.065 rad low for the whole armed period, and with the
    # old numbers that commanded (0.065 - 0.035) * 3.0 = 0.09 m/s. Closing the
    # 1.5 m that error represents would have taken 17 s of UNBROKEN authority;
    # the detector only had a lock 54% of the time. It never stood a chance.
    # 6.0 with the tighter vertical deadband below makes the same error
    # command 0.30 m/s, which closes it in about 5 s.
    k_forward = 6.0,      # m/s per rad of vertical pixel error
    k_lateral = 0.0,      # leave at 0 until yaw alone behaves
    k_along   = 0.8,      # rail mode: m/s per m of along-track error
    k_cross   = 0.7,      # rail mode: m/s per m off the line
    # MEASURED 2026-09-07, flight 105446: altitude limit-cycled 3.1 <-> 6.6 m
    # with the command saturating both ways. k_alt = 0.6 was set when the
    # vertical stick gain was a guess 3x too high and the rate was capped at
    # 0.35 -- so the loop had about a seventh of the authority it has now.
    # Same gain, seven times the muscle, and it hunts. This is the gain for
    # the authority it ACTUALLY has.
    k_alt     = 0.25,     # m/s per m of altitude error
)

LIMITS = dict(
    # RAISED for chasing a kicked ball. Both of these were the binding
    # constraint on flight 162610: the ball peaked at 10.3 m/s and swept
    # bearing far faster than 20 deg/s, while the aircraft was pinned.
    #
    # Yaw especially. On the rail the aircraft's yaw IS the pan axis, and
    # 20 deg/s cannot hold a ball crossing at 3 m/s from 7 m out (that
    # needs ~25 deg/s). 0.60 rad/s is 34 deg/s. Watch for the inner loop's
    # overshoot coming back: k_yaw 0.9 was benched with the old 0.35 cap
    # in place, which was quietly limiting every large step.
    yaw_rate   = 0.60,    # rad/s  (~34 deg/s)
    v_forward  = 4.0,     # m/s    (Mini 3 tops out at 16; stay well under)
    # On the rail the heading is perpendicular, so along-rail motion comes
    # out of the LATERAL axis -- 2.5 was the along-rail speed ceiling, and
    # the ball routinely beat it. 4.0 matches the forward axis.
    v_lateral  = 4.0,
    v_vertical = 1.5,
    min_range_m = 5.0,    # FRONT SHOT: never command closer than this
)

# A bearing bigger than this is not a ball, it is a runaway estimate. The
# widest the Mini 3 can see is ~37 deg off-axis, so anything past ~50 deg
# means the coast has diverged; clamp rather than let it integrate.
MAX_BEARING_RAD = 0.9

DEADBAND = 0.035          # rad. Inside this, command nothing.

# The vertical axis gets its own, tighter one. The horizontal deadband exists
# to stop the aircraft yawing back and forth next to you, and 2 deg of yaw
# slop is invisible. Vertically the same 2 deg is not slop -- it is a standing
# 0.5 m error in stand-off distance that nothing ever corrects, because the
# deadband is subtracted from the command. 0.015 rad is 0.86 deg, about 0.25 m
# of stand-off at a 9 m ground distance.
DEADBAND_VERT = 0.015     # rad

# Cap on the forward/back axis in "forward" vertical mode. LIMITS["v_forward"]
# is 4.0 m/s, which is a fine ceiling for a rail move and far too much for a
# vertical-centring correction happening a few metres from a person.
V_FWD_FORWARD_MAX = 1.0   # m/s
# MEASURED, 2026-09-05, with latency_probe.py --auto: 500 ms and 505 ms on
# two independent runs through the ffmpeg reader. (The OpenCV reader measured
# 2055 ms and 2025 ms on the same setup -- it was costing 1.5 s all by
# itself.) This is the number the forward prediction extrapolates over, so it
# has to be the real one, not a hopeful one.
T_DEAD_S    = 0.50

# Half a second is a long way to extrapolate. The prediction is bearing +
# rate*T_DEAD_S, and at T=0.50 a noisy rate estimate can fling that estimate
# somewhere the ball never was. Cap how far ahead the prediction is allowed
# to move the target.
PRED_MAX_RAD = 0.25       # rad (14 deg) of forward prediction, max
LOSS_HOLD_S = 1.5         # coast this long on a lost track, then give up
CONTROL_HZ = 20.0


def focal_px(width_px: int = PROC_W) -> float:
    import math
    return (width_px / 2.0) / math.tan(math.radians(HFOV_DEG) / 2.0)


def range_from_diameter(diameter_px: float, width_px: int = PROC_W,
                        d_scale: float = None) -> float:
    """Slant range in metres from the ball's apparent diameter.

    diameter_px is the detector's THRESHOLDED blob diameter; D_SCALE converts
    it to the physical diameter before the pinhole division.
    """
    if diameter_px <= 1.0:
        return float("nan")
    k = D_SCALE if d_scale is None else d_scale
    return BALL_DIAMETER_M * focal_px(width_px) / (diameter_px * k)


# ---------------------------------------------------------------- bridge
# WildBridge runs on the Android phone plugged into the RC-N1.
# Find the phone's IP in Settings > About phone > Status, or from the hotspot.
# Video does NOT come straight off the phone. Read this once, it saves an
# afternoon at the field:
#
#   phone (WildBridge)  --WHIP/WebRTC-->  MediaMTX on THIS MAC  --RTSP-->  us
#
# The phone PUBLISHES; it does not serve. And it only starts publishing when
# something connects to its telemetry port -- WildBridge's
# `onFirstClientConnected` builds the WHIP URL from the *client's* IP and
# starts the stream. So the order is fixed and non-obvious:
#
#   1. MediaMTX running on the Mac      (./start_video.sh)
#   2. connect to phone telemetry :8081  <- this is what triggers video
#   3. only then does rtsp://127.0.0.1:8554/<drone_name> exist
#
# live.py does them in that order. If you open the RTSP URL first you will
# wait forever for frames that were never going to come.
BRIDGE = dict(
    host        = "192.168.1.50",  # <-- the PHONE's IP. change this, or use --discover
    cmd_port    = 8080,            # HTTP: /send/stick, /send/gimbal/..., ...
    tele_port   = 8081,            # TCP: newline JSON telemetry. ALSO starts video.
    drone_name  = "drone_1",       # WildBridge's DEFAULT_DRONE_NAME; GET /config confirms it
    mediamtx    = "127.0.0.1",     # MediaMTX runs HERE, on the laptop
    rtsp_port   = 8554,
    whip_port   = 8889,
)


def video_url(drone_name=None):
    """RTSP path MediaMTX republishes the phone's WHIP stream on."""
    n = drone_name or BRIDGE["drone_name"]
    return "rtsp://%s:%d/%s" % (BRIDGE["mediamtx"], BRIDGE["rtsp_port"], n)


# Stick mapping, DJI Mode 2.  WildBridge takes leftX,leftY,rightX,rightY in
# [-1,1] and saturates at +-0.3.
#   leftX  = yaw        leftY  = throttle (up/down)
#   rightX = roll (L/R) rightY = pitch    (fwd/back)
STICK_SCALE = 0.30        # keep at or below WildBridge's own saturation
# Video freshness. The old design was a hard cut: one frame older than 0.30 s
# and every command went to zero. Measured on 510 s of real flight, the link
# stalls 21 times a minute with a MEDIAN stall of 0.25 s -- so a hard 0.30 s
# threshold turns ordinary Wi-Fi jitter into 176 command dropouts and 13% of
# the flight spent commanding nothing. The aircraft would stutter constantly.
#
# Instead, fade. Full authority up to CMD_FADE_S, then linearly down to zero
# at CMD_TTL_S. A 0.25 s stall now costs a little authority instead of all of
# it, and a genuinely dead link still stops the aircraft.
CMD_FADE_S  = 0.25        # commands start fading past this frame age
CMD_TTL_S   = 0.80        # ...and reach zero here. Dead link -> stopped.

# m/s (rad/s for yaw) per unit of stick deflection.
#
# MEASURED IN FLIGHT 2026-09-06 at 11 m, calibrate.py, two deflections per
# axis in both directions. It replaces a guess that was wrong by ~2x on every
# axis -- which meant every command was roughly DOUBLE what the controller
# asked for. k_yaw=0.9 was really behaving like 2.0.
#
#   forward   19.68   (guessed 10.00, 1.97x)
#   lateral   16.83   (guessed 10.00, 1.68x)
#   yaw        3.37   (guessed  1.50, 2.24x)
#
#   vertical    1.00   (guessed  3.00, 0.33x)  MEASURED 2026-09-06 at 9.6 m
#
# The vertical guess was 3x too HIGH, so every altitude command was producing
# a third of the climb rate it asked for -- the sluggish climb was real, not
# an illusion. Both deflections agreed on the ratio (0.10 stick -> 0.100 m/s,
# 0.20 -> 0.200), which is what makes the number trustworthy; the individual
# up/down readings were coarse, because altitude telemetry is quantised to
# 0.1 m and the pulses are short. Worth re-running on a still day.
#
# The +/- readings were asymmetric (lateral +2.10 vs -1.29 m/s at 0.10 stick),
# which is wind: a steady breeze adds a constant offset that helps one
# direction and hinders the other. Averaging the two magnitudes cancels it,
# which is why the test pulses both ways. Re-run on a still day to tighten it.
STICK_MS_PER_UNIT = dict(forward=19.68, lateral=16.83, vertical=1.0, yaw=3.37)


# ---------------------------------------------------------------- gimbal
# The Mini 3's gimbal is 2-axis: pitch is commandable, yaw is not. WildBridge
# exposes /send/gimbal/{pitch,rel_pitch,yaw,rel_yaw}, but on this airframe the
# yaw endpoints have nothing to move -- horizontal centring has to come from
# rotating the whole aircraft.
#
# VERTICAL_MODE decides who owns the vertical half of the picture:
#
#   "forward"  the validated default. Gimbal is parked at the shot's pitch and
#              never moves. Ball low in frame -> fly forward. Range is a
#              readout only, so a wrong D_SCALE costs you nothing.
#
#   "gimbal"   gimbal pitch centres the ball vertically, and forward/back is
#              driven by RANGE error instead. These two cannot both chase the
#              vertical error: the gimbal would null it within a few frames and
#              the aircraft would stop closing distance while sitting at the
#              wrong stand-off. Switching modes moves range from a readout to a
#              control input, so CALIBRATE D_SCALE FIRST.
VERTICAL_MODE = "forward"

GIMBAL = dict(
    hz          = 5.0,    # command rate. 20 Hz of absolute-angle calls floods it.
    k_pitch     = 0.55,   # deg of gimbal per deg of vertical bearing error
    deadband_deg= 1.2,    # smaller than this, do not bother moving
    max_rate_dps= 25.0,   # deg/s slew ceiling, so one bad frame cannot
                          # whip the camera off the subject
    min_deg     = -90.0,  # straight down
    max_deg     = 0.0,    # horizon. positive is up; the Mini 3 allows a little.
)

# In "gimbal" mode, forward/back holds this stand-off instead of centring ey.
RANGE_HOLD = dict(
    side  = 9.0,          # m, slant range to hold
    front = 8.0,
)
K_RANGE = 0.45            # m/s per metre of range error
RANGE_DEADBAND_M = 1.0    # hold anywhere in this band; do not hunt

# Range is measured from the diameter of a ~20 px blob, so a single bad frame
# can report 22 m when the ball is at 10. In "forward" mode that is harmless
# because range is only a readout. In "gimbal" mode range IS the forward
# command, and an unfiltered spike like that commanded 4 m/s straight at the
# subject in mock testing. So the filtered range is rate-limited by what the
# geometry can actually do: closing speed cannot exceed the drone's own limit
# plus a sprinting human.
MAX_RANGE_RATE_MS = 8.0
V_FWD_GIMBAL = 2.0        # m/s ceiling on the range loop, tighter than v_forward


# ------------------------------------------------------- angle-hold geometry
# Hold a constant depression angle to the ball instead of a constant range.
# theta = gimbal_pitch - vertical_bearing;  R = alt/sin(theta);  g = alt/tan(theta).
#
# At 45 deg the ground distance equals the altitude, which is a steeper, more
# top-down look than it sounds -- it flattens the player and takes the speed
# out of the shot. 30-40 deg keeps the horizon and the run in the frame.
# This is a look decision, so it is a knob, not a constant.
HOLD_ANGLE_DEG = dict(side=38.0, front=30.0)

GEOM = dict(
    min_alt_m     = 2.0,   # below this the triangle is too flat to trust
    min_theta_deg = 12.0,  # near the horizon a 1 deg bias is a 20% range error
    angle_deadband_deg = 2.0,
    k_angle       = 0.16,  # m/s of forward per degree of angle error.
                           # Deliberately small: this is the OUTER loop of a
                           # cascade whose inner loop is the gimbal. Make them
                           # comparable in speed and they fight.
    v_fwd_max     = 2.0,   # m/s ceiling on the angle loop
    alt_offset_m  = 0.0,   # takeoff point above the ball's ground. Set this if
                           # you launch off a curb or the field slopes.
)


# ----------------------------------------------------------------- orbit
# A 360 around the ball at constant altitude and constant depression angle.
#
# The geometry: fly sideways at v_orbit while yawing so the nose keeps
# tracking the ball. For a circle of ground radius R the required yaw rate is
# exactly v_orbit / R -- and the sign is opposite to the strafe, because
# strafing right makes a stationary target drift LEFT across the frame.
#
# That yaw is fed FORWARD, not left to the bearing loop. The loop alone would
# work, but only by letting the ball fall off centre first and then chasing
# it, which at 0.5 s of dead time produces a visible weave. Feed-forward puts
# the turn in immediately and leaves the loop to correct the residual, which
# is what a feedback loop is good at.
#
# R is the GROUND distance (altitude / tan(theta)), not the slant range: you
# are circling a point on the ground, not the camera's line of sight.
ORBIT = dict(
    speed_ms      = 1.2,   # lateral speed along the circle
    min_radius_m  = 4.0,   # below this the required yaw rate gets silly
    max_radius_m  = 25.0,  # above this the geometry is probably wrong
    max_yaw_ff    = 0.30,  # rad/s ceiling on the feed-forward term alone
    # Stop after one full lap. A 360 shot is a lap, not a permanent state, and
    # an orbit nobody remembers to cancel is an aircraft slowly circling on a
    # falling battery. Set to 0 to orbit until you press 'o' again.
    auto_stop_deg = 360.0,
)

# ---------------------------------------------------------------------------
# Fine-tuned single-class ball detector.
#
# MEASURED 2026-09-06 on flights 133325 and 133543, 1342 real frames, against
# the COCO yolov8n we had been flying (bench_detectors.py). COCO class 32
# "sports ball" competes with 79 other classes and was trained mostly on large
# close-up balls; this head has one class and was fine-tuned on match footage
# where the ball is 10-25 px -- the size ours actually is.
#
# On the mock it is useless: it boxes the bleached-grass decoys in
# make_synthetic.py at 0.79 and ignores the drawn ball, 7.3 boxes a frame.
# On real footage it is 0.74 boxes a frame and they sit on the ball. Do not
# judge a detector on the mock again.
#
# d_scale: COCO's 0.75 was validated in flight (D_SCALE check 0.982). This
# model's median box on 133543 was 18.8 px where COCO's was 18.4, so
# 0.75 * 18.4/18.8 = 0.73. Re-read the D_SCALE line at the end of the next
# flight and correct it if it is not near 1.00.
BALL_MODEL = dict(
    weights   = "ball_yolov8n_soccer.pt",
    conf      = 0.10,     # single-class head; 0.10 was the bench optimum
    conf_roi  = 0.06,
    imgsz_full= 1280,     # a 20 px ball at 640 is 10 px. it needs the pixels.
    imgsz_roi = 320,
    d_scale   = 0.73,
)

# How long to wait for a single command POST. At 20 Hz a stick command that
# has not landed in 120 ms has already been superseded by a newer one, so a
# longer timeout buys nothing and costs a stalled sender. The old 250 ms was
# a quarter of a second of dead air per failure.
CMD_TIMEOUT_S = 0.12

# ---------------------------------------------------------------- damping
# The damping term already exists -- it just was not named.
#
# The controller predicts the error forward through the measured dead time:
#     u = k_p * (e + T_DEAD_S * de/dt)
#       = k_p * e  +  k_p * T_DEAD_S * de/dt
# which is a PD controller whose derivative gain is k_p * T_DEAD_S. With
# k_yaw = 0.9 and T_DEAD_S = 0.50 that is an effective k_d of 0.45, chosen by
# the latency measurement rather than by anyone deciding how damped the loop
# should be.
#
# These split the two jobs apart. T_DEAD_S stays what it is -- a measured
# property of the video link, not a tuning knob. LEAD_*_S is how many seconds
# of error rate to feed forward, and IS the damping coefficient, in seconds.
# Both default to T_DEAD_S, so changing nothing changes nothing.
#
#   raise it  -> more damping, slower approach, less overshoot
#   lower it  -> quicker, more willing to overshoot and hunt
#
# Do not raise it far past ~1.0 s: past that the loop is flying the ball's
# velocity estimate more than its position, and that estimate is noisy at
# 20 px.
# 0.60, not T_DEAD_S. MEASURED on flight 155921: two centring approaches from
# +19.5 deg and -17.2 deg overshot by 32% and 47% and took 7 s and 9 s to
# settle. That is underdamped, so this is one grid step up from where it was.
# The tuner takes it from here -- logs/autodamp_yaw.json is seeded with that
# measurement so 0.50 does not have to be re-learned from scratch.
# The tuner tried 0.60 and came back: it scored 1.232 against 0.50's 1.195,
# so 0.50 stands until more approaches say otherwise. logs/autodamp_yaw.json
# is the live value; this is only the starting point if that file is deleted.
LEAD_YAW_S  = 0.50        # damping on the yaw / horizontal axis, seconds
# Vertical showed NO overshoot on the same flight: ey went +12.6 -> +4.0 deg
# straight down without crossing zero once. Nothing to fix, so it starts where
# it was and the tuner explores from there.
LEAD_VERT_S = T_DEAD_S    # damping on the forward / vertical axis, seconds

# ---------------------------------------------------------- gimbal parking
# Phase one of using the gimbal, and deliberately not a control loop: on arm,
# tilt the camera to a FIXED angle and leave it there. The aircraft then flies
# to the one position where the ball sits on that camera axis, which is what
# "forward" mode already does -- it just used to be aiming at whatever angle
# the wheel happened to be left at.
#
# Flight 155921 ran with the camera at -29 deg and the ball settled 4 deg low.
# Parking removes that variable: the angle is now a number in a file instead
# of a thing you set by hand before every flight.
#
# The gimbal is NOT tracking here. It is commanded once at arm, checked
# against telemetry, and re-sent only if something knocks it off.
PARK_PITCH_DEG = 30.0     # degrees below horizontal
PARK_TOL_DEG   = 3.0      # re-send if telemetry drifts further than this
PARK_CHECK_S   = 2.0      # how often to check, while armed

# ------------------------------------------------------------ altitude hold
# Fly to a set altitude on arm and stay there. Until now v_vertical was
# hardcoded to 0.0 and the throttle stick was never driven at all -- the
# aircraft simply held whatever height you left it at, on GPS.
#
# THE GATE. STICK_MS_PER_UNIT["vertical"] = 3.0 is a GUESS; it was never
# measured, because nothing used it. The three axes that were measured turned
# out to be off by 1.7x to 2.2x. An unmeasured gain on the one axis that can
# fly the aircraft into the ground is not something to find out about in the
# air, so while VERTICAL_MEASURED is False the climb rate is capped hard and
# live.py says so on every run.
#
# To clear it:   ./run.sh calibrate.py --axes vertical --live
# then put the number in STICK_MS_PER_UNIT and set VERTICAL_MEASURED = True.
VERTICAL_MEASURED = True

ALT_HOLD = dict(
    # Hysteresis, so we stop fighting the aircraft for its own job.
    #
    # The Mini 3 holds altitude very well on its own. Every command we send is
    # a disturbance to a loop that was already doing better than we are, and
    # flight 112314 had us commanding vertical on 85% of ticks -- continuously
    # nudging a drone that would have sat still. So: only take over when it
    # has genuinely drifted, and hand it straight back.
    engage_m     = 0.8,    # start correcting once the error exceeds this
    release_m    = 0.25,   # stop the moment it is back inside this
    deadband_m   = 0.3,    # (kept for the geometry checks elsewhere)
    # 0.15, chosen to match a STICK DEFLECTION, not a speed.
    #
    # The vertical stick gain is genuinely unknown. The pulse calibration was
    # quantised to 0.2 m/s and returned two readings of exactly zero; fitting
    # it from flight data gives -0.93 on one flight and +2.02 on the next,
    # with scatter larger than the signal, because a loop that is oscillating
    # cannot be used to identify its own plant.
    #
    # But flight 162808 flew stably with a maximum stick of 0.117 -- that is a
    # measured, working operating point that needs no gain to interpret. With
    # STICK_MS_PER_UNIT["vertical"] = 1.0 the code sends stick = command, so a
    # cap of 0.15 reproduces that deflection with a little margin. It climbs
    # slowly -- 2 m takes the better part of 15 s, exactly as it did yesterday
    # -- and it does not hunt.
    #
    # To go faster, do NOT raise this blind. Measure the gain properly first:
    # hover high, hold one deflection for 10+ seconds, and read the altitude
    # slope. Short pulses cannot beat the 0.1 m quantisation.
    max_rate_ms  = 0.15,   # stick units, effectively, while vertical == 1.0
    # Damping. A deadband plus a proportional term plus a second of lag is a
    # limit cycle generator: the loop is always either commanding hard or
    # nothing, and it learns nothing from the fact that it is already moving.
    # This term opposes the climb rate itself, so it eases off on approach
    # instead of arriving at full tilt and reversing.
    k_rate       = 1.1,    # m/s of command per m/s of climb rate
    # Telemetry is now sticky -- bridge.py keeps the last blob through a
    # dropout, so the mission is not killed by a blink. That is right for a
    # state machine and WRONG for a control loop: a frozen altitude reads as
    # "not moving", the climb-rate estimate collapses to zero, and the loop
    # commands hard against a height the aircraft left seconds ago. MEASURED
    # on flight 105446: the command led the actual climb rate by 1.4 s even
    # with fresh data. Stale data on top of that is what made it hunt over
    # three metres. So: past this age, stop commanding vertical at all.
    max_tele_age = 0.6,    # seconds
    rate_lp      = 0.12,   # low-pass on the measured climb rate, per tick.
                           # Altitude telemetry is quantised to 0.1 m, so the
                           # raw derivative at 20 Hz is mostly quantisation.
    unsure_rate  = 0.35,   # m/s ceiling while VERTICAL_MEASURED is False. If
                           # the gain is 2x off this is still only 0.7 m/s.
    min_alt_m    = 2.5,    # never command DOWN below this
    max_alt_m    = 30.0,   # never command UP above this
)

# ------------------------------------------------------- mission: search
SEARCH = dict(
    yaw_rate       = 0.30,   # rad/s, ~17 deg/s. A full turn takes 21 s, which
                             # is slow enough that a 20 px ball is not smeared
                             # past the detector between frames.
    sweep_deg      = 400.0,  # sweep this far, then reverse. Slightly past a
                             # full circle so a ball sitting exactly at the
                             # start heading is not missed by a hair.
    confirm_frames = 5,      # consecutive detections before believing it.
                             # One frame of grass is not an acquisition.
    lost_s         = 2.0,    # give up on an acquisition and search again
)

# --------------------------------------------------------- mission: rail
# A north-south line through wherever the aircraft was standing when it
# finished centring. From then on it moves along that line only.
RAIL = dict(
    # MEASURED on flight 112314: the aircraft sat in ACQUIRE for 88 seconds
    # and never latched. The gate wanted both axes inside 2.6 deg for 2.0 s
    # UNBROKEN; the longest run it managed was 1.45 s. Horizontal error was
    # hunting at a 6.3 deg median and tracking only held 69% of frames, so a
    # single dropped frame reset the whole run.
    #
    # Three changes, each for its own reason:
    #  - horizontal gate 2.6 -> 5.0 deg. Being within 5 deg is plenty to start
    #    a rail; the rail's own loop closes the rest.
    #  - vertical gate separate and loose. On the rail the GIMBAL owns
    #    vertical, and it is far better at it than flying forward and back is,
    #    so demanding tight vertical centring first tests the wrong thing.
    #  - "steady" now means inside the gate for most of a window, not every
    #    tick of it. One missed frame should not restart the clock.
    centred_rad   = 0.087,   # horizontal, 5.0 deg
    centred_ey_rad= 0.157,   # vertical, 9.0 deg -- the gimbal will fix it
    steady_s      = 1.5,     # window length
    steady_frac   = 0.70,    # ...and this much of it must be inside
    # Losing sight of the ball for a moment is not a reason to abandon a rail
    # that is already established and pointing the right way. Coast on the
    # last known ball speed, keep the heading, and keep looking. Only give up
    # after this much, and only THEN sweep.
    lost_s        = 6.0,     # was 2.5 -- flight 121601 bailed to SEARCH 11
                             # times, each time discarding a good heading
    # MEASURED on flight 170342: the ball ran +/-3 m ahead and behind, which
    # is 25 deg of horizontal frame error at a 7 m stand-off -- ex rms was
    # 19.5 deg. Proportional-plus-feedforward was not enough on the turns.
    # More gain, and a lead term so it stops chasing and starts anticipating,
    # the same idiom as LEAD_YAW_S.
    # TUNED 2026-09-07 against a plant identified from flight 113445 itself,
    # not from a guess. Cross-correlating the commanded along-track velocity
    # against the along-track position actually achieved:
    #
    #     response delay   1.30 s   (r = 0.81)
    #     achieved/asked   1.19
    #
    # Simulated with that delay, that gain, and the 42% detector hit rate that
    # flight actually had, the OLD gains predict 37% overshoot settling in
    # 8.2 s. The flight showed 43% and about 8 s -- so the model earns the
    # right to choose the new ones.
    #
    #                       overshoot   settle
    #     old 0.55 / 0.25      36%       8.1 s
    #     new 0.40 / 0.50       4%       3.7 s
    #
    # Less proportional gain, twice the lead. The delay is 1.3 s: acting on
    # where the error is going matters more than how big it is right now.
    # Walked up with the fixed protocol, one change per flight:
    #
    #   flight 135807   k 0.40   settle 14.6 s   overshoot 0%   residual 0.14 m
    #   flight 150520   k 0.55   settle  6.1 s   overshoot 0%   residual 0.04 m
    #
    #   flight 152454   k 0.70   settle  6.2 s   overshoot 9%   residual 0.15 m
    #
    #   flight 164147   k 0.60   settle  4.7 s   overshoot 0%   residual 0.24 m
    #
    # 0.60 is the answer: fastest settle of any flight with zero overshoot.
    # 0.70 is the edge, and crossing it bought nothing: the settle time did
    # not move (6.1 -> 6.2 s) while overshoot appeared and the residual got
    # four times worse. So the settle time is NOT gain-limited -- raising k
    # only excites the lag. 0.60 splits the two and is where the X axis
    # stops. What actually limits the settle is the stand-off drifting, and
    # that is fixed below with k_trim, not with more gain here.
    k_along       = 0.60,    # m/s per metre of the ball's north offset
    lead_along_s  = 0.50,    # seconds of lead on the along-track error
    v_along_slew  = 6.0,     # m/s per second. Was 2.5, which needed a full
                             # second to reach 2.5 m/s -- longer than a kick
                             # lasts. 6.0 gets there in 0.4 s. This is a rate
                             # limit for smoothness, not a safety limit; the
                             # speed cap is what bounds the aircraft.
    # 0.8, not 1.0. Feeding forward the ball's full speed OVERSHOOTS it --
    # the aircraft ends up 0.4-0.8 m AHEAD, because the proportional term is
    # still adding to it. Swept against the identified plant:
    #     k_ff 0.6 -> 0.84 m behind      k_ff 0.9 -> 0.21 m ahead
    #     k_ff 0.8 -> 0.14 m behind      k_ff 1.0 -> 0.56 m ahead
    # 0.8 lands nearest zero at every walking speed tested.
    k_ff          = 1.0,     # fraction of the ball's own speed, fed forward
                             # 1.0, not 0.8: 0.8 was tuned for the old
                             # non-cascade path where the proportional term
                             # was also large. Here feedforward IS the
                             # pacing, so it should match the ball outright.
    ball_v_lp     = 0.10,    # low-pass on the speed estimate, per tick
    ball_v_max    = 8.0,     # m/s; a jump bigger than this is a re-acquire,
                             # not a person running, so do not learn from it
    v_along_max   = 4.5,     # m/s. A dribbling run is 2-3 m/s; at a cap of
                             # 3.0 the simulator could not pace a 3.5 m/s ball
                             # at all -- the gap was the cap, not the gains.
    max_along_m   = 40.0,    # never get further than this from the lock point
    min_theta_deg = 12.0,    # below this the ground-range triangle is junk
    # --- heading. On the rail the aircraft does NOT chase the ball with
    # yaw. It points perpendicular to the line -- due east or west -- and
    # holds that, and horizontal centring comes from sliding along the rail
    # instead: abreast of the ball IS the ball in the centre of frame. A
    # fixed camera direction with the drone tracking alongside is the shot;
    # a head panning to follow is not.
    blocked_s     = 1.5,     # position/heading missing THIS long before
                             # giving up. Flight 170342 blocked on a single
                             # dropped telemetry line and sat there for 80 s.
    recover_s     = 0.7,     # ...and back for this long before resuming
    # ---- INNER LOOP: yaw centres the ball (Phase 2).
    #
    # Flight 164809 is why this exists. The rail alone lost the ball on 30%
    # of ticks once the dribbling got quick: horizontal frame error can only
    # be worked off by sliding the whole aircraft along the line, and at
    # 2.5 m/s that is far too slow to catch a ball that changes direction.
    # The camera can cover the same angle in a fifth of the time.
    #
    # k_yaw 2.0 rad/s per rad closes the inner loop in about 0.5 s. The rail
    # closes in about 12 s (k_along 0.60 at a 7 m stand-off is 0.086 rad/s
    # per rad). A 20:1 separation in TIME is what keeps the two from fighting
    # over the same error -- it is the whole reason this is a cascade and not
    # the "lean" hack that was tried and removed.
    # FLIGHT 133328 CORRECTED THESE. k_yaw 2.0 with the rail seeing the full
    # bearing limit-cycled at ~0.4 Hz and never settled once in 23 s. Two
    # changes came out of it: the rail now sees the low-passed LEAN only
    # (see mission.py), and the inner loop is backed off with more damping,
    # because 2.0 rad/s against a third of a second of latency is a loop
    # gain-delay product of 0.8 -- marginal on its own before any coupling.
    # ---- MEASURED ON THE BENCH, flight 150312 (--yaw-only, gain swept in
    # the air, rail held off so nothing translated under the measurement):
    #
    #   k_yaw   rise    overshoot   settle   |ex| median
    #    0.50   4.55 s      0%      4.55 s     2.3 deg
    #    0.90   1.89 s      6%      1.89 s     1.1 deg   <- locked here
    #    1.40   1.23 s     66%      3.13 s     1.1 deg
    #
    # The knee is sharp: 6% to 66% between 0.9 and 1.4, so there is no
    # margin worth chasing in between. 0.9 settles a step in under two
    # seconds and holds the ball 1.1 deg off centre, which is better framing
    # than anything the coupled loops ever managed. Locked.
    yaw_track     = True,    # set False (or --no-yaw) to fly the old way
    yaw_only      = False,   # --yaw-only: hold station, tune the inner loop
    k_yaw         = 0.9,     # rad/s per rad of horizontal frame error
    lead_yaw_ex_s = 0.35,    # damping on the inner loop
    # The outer loop's gain when yaw is doing the centring. Separation has
    # to be bought with GAIN, not with a filter: a filter in the feedback
    # path is delay, and delay is what was oscillating in the first place.
    # 0.17 gives a ~6 s time constant against the ~1.2 s of lag that is
    # really in the loop (yaw time constant + control latency). Raise it
    # only if the lean settles off-square and stays there.
    # 0.17 was a guess made while afraid of the oscillation, and flight
    # 135420 says it was far too timid: 25 SECONDS to settle a 4.7 m error,
    # 0% overshoot, four direction changes in 63 s. Nothing about that flight
    # is near the stability edge -- it is heavily overdamped and it reads, in
    # the air, as the aircraft never locking on at all. 0.30 gives a ~3.3 s
    # time constant and should settle that same error in 7-8 s.
    # SWEPT, not guessed -- against a simulator that finally models the
    # 2 Hz telemetry and 0.3 s lag the real aircraft has:
    #   k_yaw 0.8 -> 2.5 improves centring 6.8 -> 3.2 deg
    #   k_rail 0.15 -> 0.50 makes everything worse: worst command 1.6 -> 3.8
    #     m/s, trailing gap 4.0 -> 6.1 m. Raising it to 0.30 last flight was
    #     the wrong direction.
    # 1.8 / 0.15 is the best row: 4.3 deg centring, worst command 1.58 m/s.
    # ...and back up from 0.15. That sweep optimised the WRONG THING --
    # smoothness of the command, when the actual complaint is that it never
    # gets there. And it was swept with the gate open, which on the real
    # aircraft it never was. 0.25 closes a 2 m offset in about 7 s.
    # MEASURED, flight 160723, three gains swept in the air over 199 s:
    #
    #   gain  |north_err| med / p90   |lean| med / p90   |ex| med
    #   0.20      0.56 m / 4.22          6.0 / 37.9 deg    1.1 deg
    #   0.35      0.30 m / 1.46          2.6 / 12.8 deg    1.7 deg  <- best
    #   0.50      0.37 m / 1.61          2.7 / 10.0 deg    2.3 deg
    #
    # 0.35 holds the tightest station and the squarest nose. 0.50 buys
    # nothing and costs framing. My 8:1 calculation said 0.20 and it was
    # the worst of the three -- lagging enough that the ball sat over a
    # metre up the rail 38% of the time, against 11% at 0.35.
    #
    # Note what "no scoreable approach" meant in the report for 0.35 and
    # 0.50: not failure, but that the loop never let the error grow to the
    # 1.2 m the step-response scorer needs. The absence of steps WAS the
    # result.
    k_along_yaw   = 0.35,    # m/s per metre, while yaw is tracking
    # The rest state. Set just above the noise floor the heading sensor
    # feeds into north_err: 3 deg of hover wander at a 7 m stand-off is
    # 0.37 m, which at k 0.35 is a 0.13 m/s phantom command. 0.15 m/s of
    # dead-zone puts the aircraft to sleep below that and costs about
    # 0.43 m of position resolution -- invisible in frame at this range,
    # and the difference between a drone that holds and one that creeps.
    v_dead_ms     = 0.15,    # m/s subtracted from the rail command
    # ---- KEEPING UP, as opposed to catching up.
    #
    # A proportional law only commands speed in proportion to how far behind
    # it ALREADY is: at k 0.35, reaching 2.5 m/s means being 7 m adrift.
    # That is a catch-up law. Pacing a kicked ball needs velocity matching,
    # so the feedforward does the work and the proportional term only trims
    # what is left.
    ball_v_fast_tau = 0.15,  # s. Filter on the image-rate ball speed. Short,
                             # because the whole point is that it is quick.
    chase_v_ms    = 0.8,     # ball speed above which the unwind gate is
                             # overridden entirely -- a ball that is moving
                             # is not a lean waiting to be unwound
    
    # ...and how much of that gain applies while the ball is actually
    # moving. Below unwind_v_ms the full gain comes back and the lean
    # unwinds; above it the aircraft paces on feedforward alone and lets
    # yaw hold the framing. This is the part that does not depend on my
    # having measured the loop lag correctly, which I have now got wrong
    # twice: it removes the competing dynamics instead of out-tuning them.
    # The rail waits for the inner loop to FINISH, not for the ball to stop.
    # Until ex is centred, lean is not the bearing to the ball -- it is the
    # bearing plus whatever yaw has not caught up on yet -- and unwinding it
    # is unwinding a meaningless number. Centre first, then unwind.
    unwind_ramp_s = 1.0,     # ramp the rail in over this once ex is centred
    # The gate is a RAMP, not a threshold. 5 deg was inside the inner loop's
    # own steady-state error, so the rail was switched off for entire
    # flights. Full authority inside 7 deg, fading to none at 22 deg.
    gate_full_rad = 0.122,   # 7 deg
    gate_zero_rad = 0.384,   # 22 deg
    k_moving_frac = 0.25,    # (unused now; kept for the --no-yaw path)
    unwind_v_ms   = 0.60,    # (unused now)
    # Yaw anticipates the aircraft's own motion instead of watching for it.
    # Exact geometry: dlean/dt = v_n / (R cos(lean) side). Commanding that
    # outright removes the aircraft's translation as a disturbance to the
    # yaw loop entirely, which is the coupling that has been oscillating.
    # Feedforward adds no phase, so it cannot destabilise anything.
    yaw_ff        = True,
    yaw_ff_max    = 0.45,    # rad/s cap on the anticipation term alone
    # ...and it only runs when the aircraft is really moving. Below this the
    # anticipation is off entirely: there is nothing to anticipate, and its
    # input (ball_vn, built from the lean) is contaminated by yaw itself.
    yaw_ff_min_v  = 0.15,    # m/s of commanded rail speed to enable it
    yaw_rate_max  = 0.60,    # rad/s. Below LIMITS so the shot stays smooth.
    yaw_dead_rad  = 0.010,   # ~0.6 deg. Below this the camera stays still,
                             # because a head that twitches is worse footage
                             # than a ball a few pixels off centre.
    max_lean_deg  = 50.0,    # yaw may lean this far off perpendicular; past
                             # it the rail has to do the work, which is the
                             # right division of labour anyway
    k_head        = 1.2,     # rad/s per rad of heading error
    head_tol_deg  = 3.0,     # inside this, hold still
    # A SOFT perpendicular, not a rigid one.
    #
    # Holding exactly perpendicular means only translation can bring the ball
    # back to centre, and translation is slow: 2.5 m/s through 1.3 s of lag.
    # Flight 121601 shows the consequence -- the ball ran to 41.8 deg, past
    # the 37 deg edge of frame, the lock dropped, and the mission fell into a
    # blind yaw sweep that threw the heading away. Eleven round trips of that.
    #
    # So the heading is allowed to lean toward the ball, up to this much,
    # while the aircraft catches up by moving. The camera keeps the ball while
    # the rail does the real work, and the lean unwinds itself as the error
    # closes. It is not yaw-tracking: it is bounded, and it returns to
    # perpendicular whenever the ball is centred.
    nominal_range_m = 9.0,   # used when the altitude/angle triangle is not
                             # trustworthy, so the X axis keeps working on a
                             # slightly wrong gain instead of stopping

    # --- vertical, as a cascade. The gimbal is the fast inner loop and gets
    # +/- this much travel around the parked angle. The aircraft only spends
    # cross-track distance once the gimbal has run out.
    gim_range_deg = 15.0,    # so 15 to 45 deg with a 30 deg park
    # INTEGRAL, not proportional. A proportional gimbal law cannot centre the
    # ball, ever: commanding pitch = park + k*ey changes ey itself, and it
    # settles where ey = (theta - park) / (1 + k). At k = 0.6 that leaves 62%
    # of the error standing -- flight 170342 sat at ey = +6.3 deg for exactly
    # that reason. An integrator winds until the error is gone and then stops,
    # and clamping it to the travel limit is its own anti-windup.
    k_gim_i       = 0.50,    # deg of tilt per second per DEG of error. At a
                             # 6 deg error that is 3 deg/s -- a couple of
                             # seconds to centre, not a quarter of one.
    lead_gim_s    = 0.50,    # the Y axis's damping, matching lead_along_s on
                             # X. An integrator with 1.3 s of loop delay and
                             # no damping is what swept the camera corner to
                             # corner on flight 171549.
    gim_hz        = 5.0,     # command rate; the gimbal cannot use more

    # CROSS-TRACK: the outer loop of the vertical cascade, and NOT a deadband.
    #
    # It used to do nothing while within 2 m of the arming line, then shove
    # hard at the edge. That is a bang-bang controller, and flight 135807 flew
    # exactly like one: 24 crossings of the band, v_forward pinned at its 1.0
    # limit for the last 30 seconds, drifting and being shoved back.
    #
    # Worse, the thing it was regulating was the wrong quantity. A rail fixes
    # the stand-off at whatever it happened to be when you armed -- that
    # flight armed about 4.4 m out where the geometry wanted 6.9 -- and the
    # gimbal spent the whole flight jammed against its stop trying to make up
    # the difference.
    #
    # So it now regulates the GIMBAL, smoothly and with no deadband: move the
    # aircraft until the camera no longer has to hold an offset. Gimbal tilted
    # down means too close, so back off; the gimbal unwinds to its park angle
    # and the aircraft stops. Same cascade shape as the planned yaw/rail one:
    # fast inner loop does the work, slow outer loop removes the need for it.
    # TWO PHASES, because the stand-off and the rail are different jobs.
    #
    # Phase 1, SETTLING: the aircraft is allowed to move across the line to
    # put itself at the distance where the camera sits at its park angle. A
    # rail otherwise freezes whatever stand-off you happened to arm at, and
    # flight 135807 armed 4.4 m out where the geometry wanted 6.9 -- the
    # gimbal spent the entire flight jammed against its stop.
    #
    # Phase 2, LOCKED: once the camera has been near its park angle for a
    # moment, the line is re-anchored HERE and held. From then on the gimbal
    # absorbs framing changes on its own +/- 15 deg and the aircraft stays on
    # the line -- which is the whole point of a rail. Flight 140634 wandered
    # 4.19 m off because it never stopped chasing stand-off.
    #
    # The line only unlocks again if the gimbal runs out of travel and stays
    # out for a few seconds, which means the geometry really has changed.
    # A locked line is not a frozen stand-off. Flight 152454 locked at t=20 s
    # and then held that exact east coordinate for two more minutes while the
    # ball drifted out: gimbal 30 -> 19 deg, stand-off 7 -> 13 m, ball 13.5 ->
    # 9.7 px. Nothing unlocked, because 11 deg never reached the 12 deg
    # threshold. So the line now creeps in and out to keep the camera near
    # park -- at 0.20 m/s, an order of magnitude below the along-track speed,
    # so it can never read as chasing, and dead inside 2.5 deg so ordinary
    # dribbling leaves it alone. unlock_gim_deg drops to 7 as the backstop for
    # a change too fast for the creep.
    # CONFIRMED, flight 164147: the camera left park twice (to 25.8 and 26.1
    # deg) when the ball drifted in, and the creep brought it back to 31 deg
    # within 15 s both times. Stand-off held 5.5-7.9 m for the whole 159 s
    # against 7.6-13.0 m before, ball 9.7 -> 12.3 px, and the line itself
    # moved a total of 1.34 m. That is the fix.
    k_trim        = 0.06,    # m/s per degree off park, while locked
    v_trim_max    = 0.20,    # m/s. The line creeps; it does not move.
    trim_dead_deg = 2.5,     # inside this the line does not move at all
    k_standoff    = 0.09,    # m/s per degree off park, while settling
    lock_gim_deg  = 3.0,     # camera this close to park...
    lock_s        = 2.0,     # ...for this long, and the line is locked
    unlock_gim_deg= 7.0,     # camera this far off park...
    unlock_s      = 3.0,     # ...for this long, and it re-settles
    max_cross_m   = 6.0,     # governor: never this far off the arming line
    k_frame       = 6.0,     # (legacy, kept for the saturated case)
    k_cross       = 0.5,
    v_cross_max   = 1.0,
)
