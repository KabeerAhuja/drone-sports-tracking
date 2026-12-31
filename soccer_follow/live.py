#!/usr/bin/env python3
"""The live loop. Video in -> SAM 2 -> control -> sticks on the phone.

SAFETY, read this once:
  * It starts DISARMED. Nothing is sent to the aircraft until you press SPACE.
  * --dry-run (the default) never opens a socket to the bridge at all.
  * q or ESC   -> zeros the sticks, then exits.
  * l          -> land.
  * If no fresh frame arrives for CMD_TTL_S, it sends zeros. Every tick.
  * Your friend on the controller overrides all of this, always.

Three threads on purpose: video reads as fast as the link delivers, perception
runs as fast as the model allows, and control ticks on a fixed 20 Hz clock
regardless of either. Coupling them is what turns a slow frame into a twitch.
"""
import argparse, csv, math, os, subprocess, threading, time

import autodamp
import mission
import cv2, numpy as np
import config, trackers
from controller import Controller
from bridge import Bridge, locate


class VideoThread:
    def __init__(self, src):
        self.src = int(src) if str(src).isdigit() else src
        # Force RTSP over TCP. MediaMTX is configured TCP-only, and FFmpeg
        # tries UDP first by default -- it recovers, but only after a failed
        # SETUP and a retry ("461 Unsupported Transport"), which is dead time
        # on every start. Also drop the buffer: this is a control loop, the
        # newest frame is the only one worth having.
        if isinstance(self.src, str) and self.src.startswith("rtsp://"):
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;300000")
        self.cap = cv2.VideoCapture(self.src)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # want newest, not queued
        except Exception:
            pass
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video source: {src}")
        self.frame, self.t, self.n = None, 0.0, 0
        self.ok = True
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.ok:
            r, f = self.cap.read()
            if not r:
                time.sleep(0.02)
                continue
            f = cv2.resize(f, (config.PROC_W, config.PROC_H))
            with self.lock:
                self.frame, self.t, self.n = f, time.monotonic(), self.n + 1

    def latest(self):
        with self.lock:
            return (None, 0.0) if self.frame is None else (self.frame.copy(), self.t)

    def stop(self):
        self.ok = False
        time.sleep(0.05)
        self.cap.release()


class PerceptionThread:
    def __init__(self, video, tracker):
        self.video, self.tracker = video, tracker
        self.det, self.t_det, self.hz, self.ms = None, 0.0, 0.0, 0.0
        self.ok = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        last_n, ema = -1, None
        while self.ok:
            with self.video.lock:
                n = self.video.n
                f = None if self.video.frame is None else self.video.frame
                ft = self.video.t
                if f is not None and n != last_n:
                    f = f.copy()
                else:
                    f = None
            if f is None:
                time.sleep(0.004)
                continue
            last_n = n
            t0 = time.monotonic()
            try:
                d = self.tracker.update(f)
            except Exception as e:
                print(f"tracker error: {e}")
                d = None
            dt = time.monotonic() - t0
            ema = dt if ema is None else 0.85*ema + 0.15*dt
            self.ms = ema * 1000.0
            self.hz = 1.0 / max(ema, 1e-3)
            self.det, self.t_det = d, ft


def seed_tracker(video, tracker, mode):
    """SAM 2 needs to be told where the ball is once. Two ways to do that."""
    print("waiting for first frame ...")
    for _ in range(300):
        f, _t = video.latest()
        if f is not None:
            break
        time.sleep(0.05)
    if f is None:
        raise SystemExit("no frames arrived - check the video URL")

    if mode == "auto":
        finder = trackers.ColorTracker()
        for _ in range(60):
            f, _t = video.latest()
            got = finder.update(f)
            if got:
                print(f"auto-seeded at ({got[0]:.0f}, {got[1]:.0f}), "
                      f"diameter {got[2]:.1f} px "
                      f"(~{config.range_from_diameter(got[2], f.shape[1]):.1f} m)")
                tracker.seed(f, (got[0], got[1]))
                return
            time.sleep(0.05)
        raise SystemExit("auto-seed failed - use --seed click")

    pt = {}
    scale = 960.0 / float(f.shape[1])      # from the real frame, see main()
    def cb(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pt["xy"] = (x/scale, y/scale)
    win = "click the ball, then any key"
    cv2.namedWindow(win); cv2.setMouseCallback(win, cb)
    while True:
        f, _t = video.latest()
        d = cv2.resize(f, None, fx=scale, fy=scale)
        if "xy" in pt:
            cv2.circle(d, (int(pt["xy"][0]*scale), int(pt["xy"][1]*scale)), 9,
                       (0, 0, 255), 2)
        cv2.imshow(win, d)
        k = cv2.waitKey(30)
        if k != -1 and "xy" in pt:
            break
        if k == 27:
            cv2.destroyAllWindows(); raise SystemExit("cancelled")
    cv2.destroyAllWindows()
    tracker.seed(f, pt["xy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None, help="RTSP/HTTP URL, file, or webcam index")
    ap.add_argument("--method",
                    choices=["dual", "ballyolo", "color", "yolo", "hybrid",
                             "sam2"],
                    default="dual",
                    help="color = the HSV detector measured from your own "
                         "footage (92%% on the 2026-09-05 clips, 220 fps). "
                         "sam2 = heavier, needs a checkpoint, use it when the "
                         "colour detector actually fails.")
    ap.add_argument("--shot", choices=list(config.SHOTS), default="side")
    ap.add_argument("--seed", choices=["auto", "click"], default="auto")
    ap.add_argument("--host", default=None, help="phone IP (overrides config)")
    ap.add_argument("--discover", action="store_true",
                    help="find the phone by UDP broadcast instead of a fixed IP")
    ap.add_argument("--live", action="store_true",
                    help="actually talk to the bridge. without this it is a dry run.")
    ap.add_argument("--log", default="logs")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--yolo-imgsz", type=int, default=640,
                    help="full-frame inference size for --method yolo/hybrid. "
                         "Smaller is faster and worse at first acquisition; "
                         "once locked it uses a small crop anyway.")
    ap.add_argument("--yolo-conf", type=float, default=0.15)
    ap.add_argument("--orbit-speed", type=float, default=None,
                    help="lateral speed for the 360 orbit, m/s. Press 'o' in "
                         "flight to start/stop it, '[' and ']' to reverse. "
                         "Defaults to config.ORBIT['speed_ms'].")
    ap.add_argument("--record", action="store_true",
                    help="save the incoming video to logs/. Do this whenever "
                         "something looks wrong -- 'it flickered' is not "
                         "something anyone can debug, a clip is.")
    ap.add_argument("--reader", choices=["auto", "ffmpeg", "opencv"],
                    default="auto",
                    help="auto = ffmpeg for rtsp:// (low latency), opencv for "
                         "files and webcams. Measure the difference with "
                         "latency_probe.py before changing it.")
    ap.add_argument("--no-mission", action="store_true",
                    help="disable the arm-and-it-does-everything sequence "
                         "(ascend, search, acquire, rail) and go back to plain "
                         "centring, which is what every flight before this "
                         "one did. See mission.py.")
    ap.add_argument("--rail", default=None,
                    help="rail.json from rail_setup.py -- runs the rail "
                         "along a recorded sideline instead of due north. "
                         "Without it the rail is north/south, as before.")
    ap.add_argument("--yaw-only", action="store_true",
                    help="hold along-rail station and tune the yaw loop "
                         "alone. The aircraft points at the ball and does "
                         "not chase it. Use this to measure the inner "
                         "loop's settle time without the rail moving the "
                         "aircraft underneath the measurement.")
    ap.add_argument("--k-rail-sweep", default=None,
                    help="comma-separated k_along_yaw values to step through "
                         "during one flight -- the outer-loop equivalent of "
                         "--k-yaw-sweep. Measure the rail instead of "
                         "guessing at it.")
    ap.add_argument("--k-yaw-sweep", default=None,
                    help="comma-separated k_yaw values to step through "
                         "during one flight, e.g. 0.6,0.9,1.2 -- each held "
                         "for --sweep-hold seconds. One battery, three "
                         "gains, all scored from the same log.")
    ap.add_argument("--sweep-hold", type=float, default=45.0,
                    help="seconds to hold each --k-yaw-sweep value.")
    ap.add_argument("--k-yaw", type=float, default=None,
                    help="override RAIL['k_yaw'] for this flight, so a gain "
                         "can be swept without editing config.py.")
    ap.add_argument("--lead-yaw", type=float, default=None,
                    help="override RAIL['lead_yaw_ex_s'] for this flight.")
    ap.add_argument("--no-yaw", action="store_true",
                    help="fly the rail with yaw locked square to the line, "
                         "the way every flight up to 164809 did. The ball is "
                         "then centred horizontally by sliding along the rail "
                         "alone. Use it to A/B the yaw cascade.")
    ap.add_argument("--takeoff-height", type=float, default=0.0,
                    help="metres. How high the surface you took off FROM sits "
                         "above the ground the ball is on. Altitude telemetry "
                         "is relative to the takeoff point, so launching from "
                         "a table or a wall makes every height and every "
                         "stand-off wrong by that much -- including the "
                         "triangle that works out how far away the ball is. "
                         "Give it once and everything downstream is measured "
                         "from the ball's ground.")
    ap.add_argument("--altitude", type=float, default=None,
                    help="metres. On arm, fly to this height and hold it. "
                         "Default config.SHOTS[shot]['altitude_m']. Pass 0 to "
                         "leave the throttle alone, which is what every "
                         "flight before this one did.")
    ap.add_argument("--gimbal-park", type=float, default=None,
                    help="degrees below horizontal to park the camera at when "
                         "you arm, in 'forward' vertical mode. The camera does "
                         "not move after that -- the AIRCRAFT flies to the "
                         "position where the ball sits on that axis. Default "
                         "config.PARK_PITCH_DEG. Pass 0 to leave the camera "
                         "wherever the wheel left it.")
    ap.add_argument("--no-autodamp", action="store_true",
                    help="freeze the damping constants instead of learning "
                         "them. See autodamp.py.")
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="auto-stop after N seconds (for testing)")
    ap.add_argument("--vertical", choices=["forward", "gimbal", "angle"],
                    default=config.VERTICAL_MODE,
                    help="who centres the ball vertically. 'forward' (default, "
                         "validated) flies forward/back and never moves the "
                         "camera. 'gimbal' pitches the camera and holds a "
                         "stand-off RANGE instead -- calibrate D_SCALE first, "
                         "because range stops being a readout and becomes a "
                         "control input. 'angle' also pitches the camera but "
                         "holds a constant DEPRESSION ANGLE from telemetry "
                         "(altitude + gimbal pitch), which needs no D_SCALE "
                         "at all.")
    a = ap.parse_args()

    if a.discover:
        import bridge as _b
        print("looking for the phone on this network ...")
        found = _b.discover()
        if not found:
            raise SystemExit("no WildBridge found. is the app running and are you "
                             "both on the same wifi?")
        print(f"found it at {found}")
        a.host = found

    # ORDER MATTERS, and not in the way you would guess.
    #
    # The phone does not serve video; it PUBLISHES it, by WHIP, to MediaMTX
    # running on this laptop -- and it only starts publishing when something
    # connects to its telemetry port. So: bridge up, telemetry connected,
    # THEN open the RTSP URL. Open the video first and you sit staring at a
    # black window waiting for a stream nobody asked for.
    #
    # Telemetry is a read-only TCP connection, so it runs in dry-run too.
    # Without it there is no video to dry-run against.
    # Find the phone rather than trusting config. status.py has done this for
    # a while; live.py did not, so a DHCP move showed up here as "no GET
    # /config answer" followed by an RTSP 404 -- two confusing symptoms of one
    # boring cause, discovered with the aircraft powered and the clock running.
    host = locate(a.host)
    if host != (a.host or config.BRIDGE["host"]):
        print(f"bridge moved: using {host}")
    br = Bridge(host=host, dry_run=not a.live)
    br.start_sender()          # commands go out on their own thread now
    br.start_telemetry()

    cfg = br.get_config()
    name = (cfg or {}).get("droneName") or config.BRIDGE["drone_name"]
    if cfg:
        print(f"bridge says: droneName={name}  videoMode={cfg.get('videoMode')}")
    else:
        print(f"no GET /config answer; assuming droneName={name}")

    src = a.video or config.video_url(name)
    print(f"video source: {src}")
    if src.startswith("rtsp://"):
        print("  (if this hangs: is MediaMTX up? ./start_video.sh)")

    os.makedirs(a.log, exist_ok=True)

    # For RTSP, read through ffmpeg with every buffer switched off. OpenCV's
    # own capture is built for smooth playback -- it probes for seconds, keeps
    # a reorder queue and buffers ahead, which showed up as 2+ s of video
    # delay against a 0.33 s dead-time budget. That is not a tuning problem,
    # it is an unflyable system. See stream.py.
    use_ff = (a.reader == "ffmpeg"
              or (a.reader == "auto" and str(src).startswith("rtsp://")))
    if use_ff:
        from stream import FFmpegReader
        print("video reader: ffmpeg, low-latency flags")
        video = FFmpegReader(src, log=os.path.join(a.log, "ffmpeg_live.log"))
    else:
        print("video reader: opencv")
        video = VideoThread(src)
    tk = {}
    if a.method in ("yolo", "hybrid"):
        tk = dict(imgsz_full=a.yolo_imgsz, conf=a.yolo_conf)
    elif a.method in ("ballyolo", "dual"):
        # Defaults come from config.BALL_MODEL; only override what was asked
        # for explicitly, so the measured settings are what normally fly.
        if a.yolo_imgsz != 640:
            tk["imgsz_full"] = a.yolo_imgsz
        if a.yolo_conf != 0.15:
            tk["conf"] = a.yolo_conf
    tracker = trackers.make(a.method, **tk)
    if a.method == "sam2":
        seed_tracker(video, tracker, a.seed)
    percep = PerceptionThread(video, tracker)

    # Build the controller for the size of frame that actually arrives, not
    # the size in config. Every error in the control law is a bearing in
    # radians, and pixels-to-radians is the focal length in pixels, which
    # scales with frame width. Hand 1280x720 frames to a controller built for
    # 1920x1080 and every gain is quietly 1.5x too small -- the drone just
    # feels sluggish and you chase it in the gain table forever.
    _f0, _ = video.latest()
    _t_wait = time.time()
    while _f0 is None:
        if time.time() - _t_wait > 20:
            raise SystemExit(
                "no frames after 20 s.\n"
                "  1. is MediaMTX running on this laptop?   ./start_video.sh\n"
                "  2. does the WildBridge screen show a telemetry client?\n"
                "  3. curl http://127.0.0.1:9997/v3/paths/list  -- is the path there?")
        time.sleep(0.05)
        _f0, _ = video.latest()
    _H, _W = _f0.shape[:2]
    print(f"video is {_W}x{_H}, focal {config.focal_px(_W):.0f} px")

    ctl = Controller(a.shot, width=_W, height=_H, vertical_mode=a.vertical,
                     d_scale=getattr(tracker, "d_scale", None))
    if a.vertical in ("gimbal", "angle"):
        g = config.GIMBAL
        print(f"gimbal mode: parking camera at {config.SHOTS[a.shot]['camera_pitch_deg']:.0f} deg, "
              f"then pitch-tracking at {g['hz']:.0f} Hz")
        ctl.gim_deg = -abs(config.SHOTS[a.shot]["camera_pitch_deg"])
        if a.live:
            br.gimbal_pitch(ctl.gim_deg)

    os.makedirs(a.log, exist_ok=True)
    logpath = os.path.join(a.log, time.strftime("live_%Y%m%d_%H%M%S.csv"))
    lf = open(logpath, "w", newline="")
    log = csv.writer(lf)
    log.writerow(["t", "seen", "cx", "cy", "diameter", "range_m", "state",
                  "yaw_rate", "v_forward", "v_lateral", "v_vertical", "armed",
                  "percep_hz", "frame_age_s", "gimbal_deg",
                  "alt_m", "gimbal_pitch_tel", "theta_deg", "range_geom_m",
                  "flight_mode", "manual_override", "tx_ok", "tx_bad",
                  "ex_raw", "ey_raw", "theta_smooth", "lead_yaw", "lead_vert",
                  "mission", "along_m", "cross_m", "north_err_m", "gimbal_cmd",
                  "lean_deg", "unwind", "yaw_lim", "k_yaw",
                  "tx_fps_out", "tx_fps_drop", "tx_proc_ms", "tx_saturation"])

    def _n(v, nd=2):
        return "" if (v is None or math.isnan(v)) else round(v, nd)

    link_ok = link_n = 0
    orbit_on = False
    orbit_dir = 1.0
    orbit_speed = a.orbit_speed if a.orbit_speed is not None else config.ORBIT["speed_ms"]
    orbit_note = ""
    orbit_deg = 0.0           # arc travelled this lap, degrees
    armed = False
    sweep_t = 0.0
    ad_yaw = autodamp.AutoDamp("yaw", start=config.LEAD_YAW_S,
                               path=os.path.join(a.log, "autodamp_yaw.json"),
                               enabled=not a.no_autodamp)
    ad_vert = autodamp.AutoDamp("vert", start=config.LEAD_VERT_S,
                                path=os.path.join(a.log, "autodamp_vert.json"),
                                enabled=not a.no_autodamp)
    config.LEAD_YAW_S, config.LEAD_VERT_S = ad_yaw.lead, ad_vert.lead
    if not a.no_autodamp:
        print("autodamp: yaw LEAD %.2f s, vert LEAD %.2f s "
              "(%d/%d windows learned so far)"
              % (ad_yaw.lead, ad_vert.lead, ad_yaw.windows, ad_vert.windows))
    tx_ok = tx_bad = 0
    tx_bad_seen = 0
    alt_target = (config.SHOTS[a.shot]["altitude_m"] if a.altitude is None
                  else a.altitude)
    if a.takeoff_height:
        print("taking off %.2f m above the ball's ground -- every altitude "
              "below is measured\n   from the ground, not from the launch "
              "point." % a.takeoff_height)
    if alt_target and not config.VERTICAL_MEASURED:
        print("\n!! altitude hold is ON (target %.1f m) but the vertical stick\n"
              "   gain has never been measured -- STICK_MS_PER_UNIT['vertical']\n"
              "   is a guess, and the three axes that WERE measured came out\n"
              "   1.7x to 2.2x off. Climb rate is therefore capped at %.2f m/s\n"
              "   instead of %.2f. To fix it properly:\n"
              "     ./run.sh calibrate.py --axes vertical --live\n"
              % (alt_target, config.ALT_HOLD["unsure_rate"],
                 config.ALT_HOLD["max_rate_ms"]))
    rail_bearing = 0.0
    if a.rail:
        import json as _json
        with open(a.rail) as _f:
            _r = _json.load(_f)
        rail_bearing = float(_r["bearing_deg"])
        print("[live] rail bearing %.1f deg from %s  (%.0f m of sideline, "
              "worst fix %.2f m off the line)"
              % (rail_bearing, a.rail, _r.get("span_m", 0),
                 max(_r.get("residuals_m", [0]))))
    if a.yaw_only:
        config.RAIL["yaw_only"] = True
        print("[live] YAW-ONLY -- holding station, tuning the inner loop")
    sweep = None
    sweep_key = "k_yaw"
    if a.k_rail_sweep:
        sweep = [float(x) for x in a.k_rail_sweep.split(",") if x.strip()]
        sweep_key = "k_along_yaw"
        config.RAIL[sweep_key] = sweep[0]
        print("[live] k_along_yaw sweep %s, %.0f s each"
              % (sweep, a.sweep_hold))
    if a.k_yaw_sweep:
        sweep = [float(x) for x in a.k_yaw_sweep.split(",") if x.strip()]
        config.RAIL["k_yaw"] = sweep[0]
        print("[live] k_yaw sweep %s, %.0f s each" % (sweep, a.sweep_hold))
    if a.k_yaw is not None:
        config.RAIL["k_yaw"] = a.k_yaw
        print("[live] k_yaw = %.2f" % a.k_yaw)
    if a.lead_yaw is not None:
        config.RAIL["lead_yaw_ex_s"] = a.lead_yaw
        print("[live] lead_yaw_ex_s = %.2f" % a.lead_yaw)
    if a.no_yaw:
        config.RAIL["yaw_track"] = False
        print("[live] yaw tracking OFF -- rail-only centring")
    msn = None if a.no_mission else mission.Mission(
        # `or None` matters: --altitude 0 means "leave the throttle alone",
        # and a target of 0.0 would otherwise leave ASCEND waiting forever for
        # the aircraft to descend to ground level before it would ever search.
        alt_target=((config.SHOTS[a.shot]["altitude_m"] if a.altitude is None
                     else a.altitude) or None),
        park_deg=(config.PARK_PITCH_DEG if a.gimbal_park is None
                  else abs(a.gimbal_park)))
    if msn is not None:
        msn.rail_bearing = rail_bearing
    park_deg = (config.PARK_PITCH_DEG if a.gimbal_park is None
                else abs(a.gimbal_park))
    park_on = a.vertical == "forward" and park_deg > 0
    park_next = 0.0
    park_warned = False
    gim_next = 0.0
    gim_warned = False
    period = 1.0 / config.CONTROL_HZ
    t0 = time.monotonic()
    nxt = time.monotonic()
    # Preview scale from the ACTUAL frame, not from config.
    #
    # The bug this replaces: the view was resized to config.PROC_W*0.5 (960 px
    # regardless of the source) while detections were multiplied by a fixed
    # 0.5. With a 1280-wide stream the image was therefore scaled by 0.75 and
    # the marker by 0.50, so the circle landed at two thirds of the way to the
    # ball -- up and to the left of it, every time, by a constant factor.
    # The tracker was correct throughout; only the drawing lied. Exactly the
    # same class of mistake as the controller's focal length, which I fixed in
    # the control path and left here.
    VIEW_W = 960
    scale = min(1.0, VIEW_W / float(_W))
    W, H = int(_W * scale), int(_H * scale)
    focal_view = config.focal_px(_W) * scale
    VIEW_W_PX, VIEW_H_PX = W, H

    def _mp4(path, w, h, crf="23"):
        return subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", "%dx%d" % (w, h), "-r", "%.1f" % config.CONTROL_HZ, "-i", "-",
             "-c:v", "libx264", "-crf", crf, "-preset", "veryfast",
             "-pix_fmt", "yuv420p",
             # Fragmented MP4. A normal MP4 writes its index (the moov atom)
             # at the very end, so a recording that is killed -- Ctrl-C twice,
             # a crash, a closed laptop -- leaves a file no player will open,
             # and you lose the flight you were trying to review. Fragments
             # make every second self-contained: whatever got written plays.
             "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
             "-g", "20",   # a fragment every second, so little is ever at risk
             path], stdin=subprocess.PIPE)

    # Two recordings, on purpose.
    #   _overlay  what you review: HUD, marker, arrows, state.
    #   _raw      what you re-analyse: the clean feed at full resolution, so a
    #             different detector or different gains can be run against the
    #             exact footage that produced a given flight, months later.
    # The overlay alone cannot be re-processed; the raw alone cannot be read.
    rec = rec_raw = None
    if a.record:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        ov_path = os.path.join(a.log, "rec_%s_overlay.mp4" % stamp)
        rw_path = os.path.join(a.log, "rec_%s_raw.mp4" % stamp)
        rec = _mp4(ov_path, VIEW_W_PX, VIEW_H_PX)
        rec_raw = _mp4(rw_path, _W, _H, crf="21")
        print(f"recording overlay -> {ov_path}")
        print(f"recording raw     -> {rw_path}")
    print(f"\n{'LIVE' if a.live else 'DRY RUN'}  tracker={a.method}  shot={a.shot}")
    print(f"logging to {logpath}")
    print("SPACE = arm/disarm    o = orbit    [ ] = orbit direction")
    print("l = land    q/ESC = zero sticks and quit\n")

    try:
        while True:
            now = time.monotonic()
            if now < nxt:
                time.sleep(min(nxt - now, 0.005)); continue
            nxt += period
            if now - nxt > 0.5:
                nxt = now + period            # we fell behind; resync

            frame, ft = video.latest()
            det, tdet = percep.det, percep.t_det
            age = now - tdet if tdet else 999.0
            fresh = age < config.CMD_TTL_S

            # Telemetry, if the phone is talking. Altitude and gimbal pitch
            # turn the ball's position in frame into a real triangle, which
            # is a better range than the ball's diameter and needs no
            # calibration. Both are optional: without them the controller
            # falls back to diameter exactly as before.
            tl = br.telemetry or {}
            ctl.tele_age = br.tele_age()
            alt = (tl.get("location") or {}).get("altitude")
            # Everything downstream -- altitude hold, the depression-angle
            # triangle, the ball's ground range -- wants height above the
            # BALL's ground, not above wherever the aircraft happened to lift
            # off. One offset here, applied once, keeps every one of them
            # consistent.
            if alt is not None and a.takeoff_height:
                alt += a.takeoff_height
            gpitch = (tl.get("gimbalAttitude") or {}).get("pitch")
            wrtc = tl.get("webRtc") or {}

            # Authority scales with how stale the picture is, instead of an
            # all-or-nothing cutoff. See config.CMD_FADE_S.
            if age <= config.CMD_FADE_S:
                vfade = 1.0
            elif age >= config.CMD_TTL_S:
                vfade = 0.0
            else:
                vfade = 1.0 - (age - config.CMD_FADE_S) / (
                    config.CMD_TTL_S - config.CMD_FADE_S)

            if det and fresh:
                c = ctl.step(now - t0, det[0], det[1], det[2],
                             alt_m=alt, gimbal_pitch_deg=gpitch)
            else:
                c = ctl.step(now - t0, alt_m=alt, gimbal_pitch_deg=gpitch)
            # ---- orbit: constant lateral + coordinated yaw feed-forward
            orbit_r = c.get("ground_m", float("nan"))
            orbit_active = False
            orbit_note = ""
            if orbit_on:
                if c["state"] != "TRACKING":
                    orbit_note = "needs TRACKING"
                elif math.isnan(orbit_r):
                    orbit_note = "no ground distance (telemetry?)"
                elif orbit_r < config.ORBIT["min_radius_m"]:
                    orbit_note = "too close (%.1f m)" % orbit_r
                elif orbit_r > config.ORBIT["max_radius_m"]:
                    orbit_note = "too far (%.1f m)" % orbit_r
                else:
                    v = orbit_dir * orbit_speed
                    # strafe right -> target drifts left -> yaw left
                    yaw_ff = -v / orbit_r
                    yaw_ff = max(-config.ORBIT["max_yaw_ff"],
                                 min(config.ORBIT["max_yaw_ff"], yaw_ff))
                    c["v_lateral"] += v
                    c["yaw_rate"] += yaw_ff
                    c["v_lateral"] = max(-config.LIMITS["v_lateral"],
                                         min(config.LIMITS["v_lateral"], c["v_lateral"]))
                    c["yaw_rate"] = max(-config.LIMITS["yaw_rate"],
                                        min(config.LIMITS["yaw_rate"], c["yaw_rate"]))
                    # Track the lap. The arc rate is v/r, which is exactly
                    # the yaw feed-forward, so this is the same number the
                    # aircraft is being asked to turn at -- integrate it and
                    # you know how far round you are without any position fix.
                    orbit_deg += math.degrees(abs(v) / orbit_r) * period
                    orbit_active = True
                    stop_at = config.ORBIT.get("auto_stop_deg", 0.0)
                    if stop_at and orbit_deg >= stop_at:
                        orbit_on = False
                        print("\nORBIT COMPLETE -- %.0f deg. Lateral zeroed."
                              % orbit_deg)

            # Keep the camera where it was parked. This is not a tracking
            # loop -- it is one absolute command, re-sent only if telemetry
            # says something has knocked the camera off the parked angle
            # (the RC wheel, a gimbal recentre, a dropped command).
            # On the rail the mission asks for a specific angle within
            # +/- RAIL["gim_range_deg"] of the park, and it moves every tick,
            # so that gets its own faster loop. Everywhere else the camera is
            # simply parked and only corrected if something knocks it off.
            _want = None if msn is None else msn.gimbal_want
            if armed and _want is not None:
                if now >= gim_next:
                    gim_next = now + 1.0 / config.RAIL["gim_hz"]
                    br.gimbal_pitch(round(_want, 1))
            elif park_on and armed and now >= park_next:
                park_next = now + config.PARK_CHECK_S
                if gpitch is not None:
                    off = abs(gpitch - (-park_deg))
                    if off > config.PARK_TOL_DEG:
                        br.gimbal_pitch(-park_deg)
                        if not park_warned and off > 10.0:
                            park_warned = True
                            print("\n!! camera is at %.0f deg, %.0f off the "
                                  "parked %.0f. Re-sending. If it does not "
                                  "move, run gimbal_check.py."
                                  % (gpitch, off, -park_deg))

            # ---- the mission sequence. It can replace the translation
            # terms and, while searching, the yaw as well. It never touches
            # altitude: that loop is telemetry-driven and runs underneath
            # everything, including the search.
            # ---- gain sweep. One battery, several gains, each held long
            # enough to score half a dozen step responses. Which gain was
            # live is logged per tick, so yaw_report can group by it.
            # Count CUMULATIVE armed-and-tracking time, not wall clock from
            # first RAIL. Flight 143849 spent 40 s disarmed in the middle and
            # the clock restarted, so the whole flight ran at 0.5 and the
            # sweep produced one data point instead of three.
            if sweep and msn is not None:
                if armed and msn.state == msn.RAIL:
                    sweep_t += period
                idx = min(len(sweep) - 1, int(sweep_t // a.sweep_hold))
                if sweep[idx] != config.RAIL[sweep_key]:
                    config.RAIL[sweep_key] = sweep[idx]
                    print("\n[sweep] %.0f s in: %s -> %.2f  (%d of %d)"
                          % (sweep_t, sweep_key, sweep[idx], idx + 1,
                             len(sweep)))

            _ov = None
            if msn is not None and armed and not orbit_active:
                _ov = msn.step(now, c, tl, alt,
                               c["state"] == "TRACKING", period)
                if _ov:
                    c.update(_ov)
                if msn.state != msn.RAIL:
                    msn.gimbal_want = None      # hand the camera back to park
            elif msn is not None:
                msn.gimbal_want = None

            # ---- learn the damping. Only from armed, tracking, non-orbiting
            # flight: the orbit injects its own yaw feed-forward, and scoring
            # the loop while something else is driving it measures nothing.
            # The tuner scores centring approaches. With the rail set at arm
            # time there is no ACQUIRE phase any more -- SEARCH hands straight
            # to RAIL -- so it only has something to measure when the mission
            # is switched off with --no-mission. Idle is the honest state for
            # it; better than scoring a rail chase and calling it damping.
            _learn = armed and not orbit_active and msn is None
            # The vertical axis has a second disqualifier the yaw axis does
            # not: while the aircraft is climbing to its target altitude, the
            # ball moves vertically in frame BECAUSE the altitude is changing,
            # not because the loop is doing anything. Flight 162808 scored a
            # 102% "overshoot" on an axis that had shown none the flight
            # before, purely because it was climbing 3.1 -> 6.0 m at the time.
            # Scoring damping during a climb measures the climb.
            _alt_settled = (ctl.alt_target is None or alt is None
                            or abs(alt - ctl.alt_target)
                            <= config.ALT_HOLD["deadband_m"])
            config.LEAD_YAW_S = ad_yaw.update(
                now, c["state"] == "TRACKING", c.get("ex_raw"), freeze=not _learn)
            config.LEAD_VERT_S = ad_vert.update(
                now, c["state"] == "TRACKING", c.get("ey_raw"),
                freeze=not (_learn and _alt_settled))

            link_n += 1
            if age <= config.CMD_FADE_S:
                link_ok += 1

            if vfade < 1.0:
                c["yaw_rate"] *= vfade
                c["v_forward"] *= vfade
                c["v_lateral"] *= vfade
                # v_vertical is deliberately NOT faded. It is driven by
                # telemetry altitude, not by the ball, so a stale picture is
                # no reason to stop holding height.
                if vfade <= 0.0:
                    c["state"] = "NO_VIDEO"
                elif c["state"] == "TRACKING":
                    c["state"] = "STALE_VIDEO"

                # ...but NOT the mission's own yaw. The fade exists so the
                # aircraft will not fly on a stale ball position. A search
                # sweep does not use the ball position at all -- it is what
                # you do BECAUSE you cannot see anything -- and holding a
                # heading comes from telemetry, not video. Fading those to
                # zero is self-defeating.
                #
                # MEASURED on flight 111028: 604 of 802 SEARCH ticks commanded
                # exactly zero yaw, every one of them with NO_VIDEO. The
                # aircraft swept 107 degrees in 40 seconds instead of ~690,
                # panning in bursts whenever a frame happened to arrive.
                if (_ov and "yaw_rate" in _ov and msn is not None
                        and msn.state in (msn.SEARCH, msn.RAIL)):
                    c["yaw_rate"] = _ov["yaw_rate"]

            # The RC outranks us. Touching its sticks silently revokes virtual
            # stick, so treat that as the disarm it already is, and SAY so --
            # two flights were lost to this happening invisibly.
            if armed and tl.get("isManualOverrideActive"):
                armed = False
                sweep_t = 0.0
                ctl.alt_target = None
                br.set_sticks(0, 0, 0, 0)
                print("\n!! RC OVERRIDE -- disarmed. Centre the sticks and "
                      "press SPACE to hand control back.")

            # ---- send. this is the only place anything reaches the aircraft.
            s = config.STICK_MS_PER_UNIT
            lx = c["yaw_rate"]   / s["yaw"]
            ly = c["v_vertical"] / s["vertical"]
            rx = c["v_lateral"]  / s["lateral"]
            ry = c["v_forward"]  / s["forward"]
            # Hand the sender the newest command and move on. This call does
            # not touch the network -- see Bridge.start_sender().
            if armed:
                br.set_sticks(lx, ly, rx, ry)
            else:
                br.set_sticks(0, 0, 0, 0)
            tx_ok, tx_bad = br.tx_ok, br.tx_bad
            if tx_bad > tx_bad_seen + 40:
                tx_bad_seen = tx_bad
                print("\n!! %d stick commands have failed to send (%.0f%% of "
                      "%d). Last: %s" % (tx_bad, 100.0*tx_bad/max(1,tx_ok+tx_bad),
                                         tx_ok+tx_bad, br.last_error))

            # Gimbal, at its own much slower rate. Absolute angle, not
            # relative: a dropped relative command leaves the camera
            # permanently off by that much and nothing ever corrects it,
            # whereas a dropped absolute command is fixed by the next one.
            if a.vertical in ("gimbal", "angle") and armed and now >= gim_next:
                gim_next = now + 1.0 / config.GIMBAL["hz"]
                br.gimbal_pitch(round(c["gimbal_deg"], 1))
                if c.get("gimbal_stuck_s", 0.0) > 2.0 and not gim_warned:
                    gim_warned = True
                    print("\n!! gimbal pinned at %.0f deg and the ball is still "
                          "off-centre.\n   the camera is not responding, or the "
                          "pitch sign is inverted. DISARM." % c["gimbal_deg"])

            log.writerow([round(now-t0, 3), int(bool(det and fresh)),
                          round(det[0], 1) if det else "",
                          round(det[1], 1) if det else "",
                          round(det[2], 1) if det else "",
                          "" if math.isnan(c["range_m"]) else round(c["range_m"], 2),
                          c["state"], round(c["yaw_rate"], 4),
                          round(c["v_forward"], 3), round(c["v_lateral"], 3),
                          round(c.get("v_vertical", 0.0), 3),
                          int(armed), round(percep.hz, 1), round(age, 3),
                          round(c.get("gimbal_deg", 0.0), 2),
                          "" if alt is None else round(alt, 2),
                          "" if gpitch is None else round(gpitch, 1),
                          _n(c.get("theta_deg")), _n(c.get("range_geom_m")),
                          tl.get("flightMode", ""),
                          tl.get("isManualOverrideActive", ""),
                          tx_ok, tx_bad,
                          _n(c.get("ex_raw")), _n(c.get("ey_raw")),
                          _n(c.get("theta_smooth_deg")),
                          round(config.LEAD_YAW_S, 2),
                          round(config.LEAD_VERT_S, 2),
                          "" if msn is None else msn.state,
                          "" if msn is None else round(msn.along_m, 2),
                          "" if msn is None else round(msn.cross_m, 2),
                          "" if msn is None else _n(msn.north_err),
                          "" if msn is None or msn.gimbal_want is None
                          else round(msn.gimbal_want, 1),
                          "" if msn is None else round(msn.lean_deg, 1),
                          "" if msn is None else round(msn.unwind_frac, 2),
                          "" if msn is None else int(msn.yaw_saturated),
                          round(config.RAIL[sweep_key], 3),
                          wrtc.get("outputFps", ""), wrtc.get("droppedFps", ""),
                          wrtc.get("averageFrameProcessingMs", ""),
                          wrtc.get("saturationState", "")])

            if a.seconds and (now - t0) > a.seconds:
                break

            if rec_raw is not None and frame is not None:
                try:
                    rec_raw.stdin.write(frame.tobytes())
                except Exception:
                    rec_raw = None

            # ---- overlay
            # Built whenever we are previewing OR recording. The recording used
            # to save the raw feed, which is the one thing you cannot review:
            # "did it point the right way" is a question about the overlay, not
            # about the picture underneath it.
            if frame is not None and (not a.no_preview or rec is not None):
                view = cv2.resize(frame, (W, H))
                view = (view*0.72).astype(np.uint8)
                cx0, cy0 = W//2, H//2
                db = config.DEADBAND*focal_view
                cv2.line(view, (cx0-26, cy0), (cx0+26, cy0), (205, 212, 205), 2)
                cv2.line(view, (cx0, cy0-26), (cx0, cy0+26), (205, 212, 205), 2)
                cv2.rectangle(view, (int(cx0-db), int(cy0-db)),
                              (int(cx0+db), int(cy0+db)), (205, 212, 205), 1)
                if det and fresh:
                    bx, by = det[0]*scale, det[1]*scale
                    cv2.circle(view, (int(bx), int(by)),
                               int(det[2]*scale/2)+5, (200, 150, 30), 2)
                    cv2.line(view, (cx0, cy0), (int(bx), int(by)), (200, 150, 30), 1)
                col = ((110, 190, 130) if armed else (140, 150, 140))
                if c["state"] in ("HOLD", "NO_VIDEO", "MIN_RANGE"):
                    col = (70, 60, 200)
                elif c["state"] == "STALE_VIDEO":
                    col = (40, 150, 220)
                elif c["state"] == "COASTING":
                    col = (40, 150, 220)
                ax, ay = cx0, H-90
                cv2.arrowedLine(view, (ax, ay),
                                (ax, int(ay-c["v_forward"]*26)), col, 3, tipLength=.28)
                cv2.arrowedLine(view, (ax, ay),
                                (int(ax+c["yaw_rate"]*190), ay), col, 3, tipLength=.28)
                _fm = tl.get("flightMode") or "--"
                hud = [("ARMED" if armed else "DISARMED") +
                       ("" if a.live else "  (dry run)"),
                       # The one line that would have caught this in the air:
                       # ARMED means "we are sending", VIRTUAL_STICK means
                       # "the aircraft is listening". They are not the same.
                       "mode   " + _fm
                       + ("" if _fm == "VIRTUAL_STICK" or not armed
                          else "   <-- NOT LISTENING"),
                       c["state"],
                       f"v_fwd  {c['v_forward']:+5.2f} m/s",
                       f"yaw    {c['yaw_rate']:+5.2f} rad/s",
                       "range  " + ("--" if math.isnan(c['range_m'])
                                    else format(c['range_m'], '.1f')) + " m",
                       f"percep {percep.hz:4.1f} Hz ({percep.ms:.0f} ms)",
                       f"video  {age*1000:4.0f} ms old"
                       + ("" if vfade >= 1.0 else "   authority %.0f%%" % (100*vfade)),
                       f"link   {100*link_ok/max(1,link_n):4.0f}%% frames on time",
                       # Altitude and depression angle: you cannot fly the shot
                       # geometry without them. theta is what actually sets the
                       # look -- gimbal pitch minus where the ball sits in
                       # frame -- and with the ball centred it IS the gimbal
                       # angle, so it is the number to fly to.
                       # "alt" and "ground" next to each other read as two
                       # heights. They are not: one is how high, the other is
                       # how far away, and they differ by a factor of 1.73 at
                       # a 30 deg camera angle -- 6 m up is 10 m back, which
                       # is exactly the pair that got misread.
                       "height " + ("--" if alt is None else f"{alt:4.1f} m")
                       + ("" if not ctl.alt_target
                          else f"  -> {ctl.alt_target:.1f}  ({c['v_vertical']:+.2f} m/s)"),
                       # smoothed, because the raw one is built from a 20 px
                       # detection and flickers half a degree per frame
                       "theta  " + ("--" if math.isnan(c.get("theta_smooth_deg", float("nan")))
                                    else f"{c['theta_smooth_deg']:4.1f} deg"
                                         + (f"  (want {park_deg:.0f})" if park_on
                                            else f"  (want {config.HOLD_ANGLE_DEG[a.shot]:.0f})")),
                       "camera " + ("--" if gpitch is None
                                    else f"{gpitch:5.1f} deg"
                                         + ("  parked" if park_on and
                                            abs(gpitch + park_deg) <= config.PARK_TOL_DEG
                                            else "")),
                       "back   " + ("--" if math.isnan(c.get("ground_m", float("nan")))
                                    else f"{c['ground_m']:4.1f} m from ball"),
                       f"damp   yaw {config.LEAD_YAW_S:.2f}  "
                       f"vert {config.LEAD_VERT_S:.2f} s"]
                if msn is not None:
                    hud.insert(2, msn.hud())
                    if sweep:
                        hud.insert(3, "%s %.2f (%d/%d)"
                                   % (sweep_key, config.RAIL[sweep_key],
                                      min(len(sweep),
                                          int(sweep_t // a.sweep_hold) + 1),
                                      len(sweep)))
                if orbit_on:
                    hud.append("ORBIT  " + (
                        f"{orbit_dir*orbit_speed:+.1f} m/s  r={orbit_r:.1f} m"
                        f"  {orbit_deg:3.0f}/360 deg"
                        if orbit_active else f"blocked: {orbit_note}"))
                for j, line in enumerate(hud):
                    cc = col if j < 2 else (232, 235, 228)
                    cv2.putText(view, line, (16, 30+j*22),
                                cv2.FONT_HERSHEY_SIMPLEX, .52, cc, 1, cv2.LINE_AA)
                if br.last_error:
                    cv2.putText(view, f"bridge: {br.last_error[:52]}",
                                (16, H-18), cv2.FONT_HERSHEY_SIMPLEX, .45,
                                (70, 60, 200), 1, cv2.LINE_AA)
                if rec is not None:
                    try:
                        rec.stdin.write(view.tobytes())
                    except Exception:
                        rec = None
                if not a.no_preview:
                    cv2.imshow("ballfollow - live", view)

            k = (cv2.waitKey(1) & 0xFF) if not a.no_preview else 255
            if a.no_preview and not armed and (now - t0) > 1.0:
                armed = True
                if a.live: br.enable_vs()
                print("auto-armed (headless test mode)")
            if k == ord(" "):
                want = not armed
                if want and a.live:
                    # MEASURED 2026-09-06 with stick_check.py: while the RC
                    # holds the override, enableVirtualStick returns ok, the
                    # phone is happy, and the AIRCRAFT throws it away --
                    # flightMode stays GPS_NORMAL. That is what happened on
                    # flights 133543 and 151851: 36 s of yaw commanded at the
                    # 0.35 rad/s limit into a drone that was never listening.
                    # So arming now has to be confirmed, not assumed.
                    if tl.get("isManualOverrideActive"):
                        print("\n!! NOT ARMED -- the RC has the override.")
                        print("   Centre the sticks and take your hands off,")
                        print("   then press SPACE again.")
                        want = False
                    elif not br.enable_vs():
                        print("!! enableVirtualStick FAILED: %s" % br.last_error)
                        want = False
                    else:
                        t_vs = time.monotonic()
                        while time.monotonic() - t_vs < 1.5:
                            if (br.telemetry or {}).get("flightMode") == "VIRTUAL_STICK":
                                break
                            time.sleep(0.05)
                        else:
                            print("\n!! NOT ARMED -- asked for virtual stick and "
                                  "flightMode is still %s."
                                  % (br.telemetry or {}).get("flightMode"))
                            want = False
                    br.tx_ok = br.tx_bad = 0
                    tx_bad_seen = 0
                    ctl.alt_target = alt_target or None
                    if want and msn is not None:
                        msn.reset()
                        print("mission: ASCEND -> SEARCH -> ACQUIRE -> RAIL")
                    if want and alt_target:
                        _a = (br.telemetry or {}).get("location", {}).get("altitude")
                        print("altitude hold: target %.1f m%s"
                              % (alt_target,
                                 "" if _a is None else "  (now %.1f m)" % _a))
                    if want and park_on:
                        br.gimbal_pitch(-park_deg)
                        park_next = time.monotonic() + config.PARK_CHECK_S
                        print("camera parked at -%.0f deg; the aircraft will "
                              "fly to where the ball sits on that axis."
                              % park_deg)
                armed = want
                if not armed:
                    ctl.alt_target = None      # never climb while disarmed
                if not armed:
                    br.set_sticks(0, 0, 0, 0)
                print("ARMED" if armed else "DISARMED")
            elif k == ord("o"):
                orbit_on = not orbit_on
                orbit_deg = 0.0            # 'o' always starts a fresh lap
                print("ORBIT ON  %.1f m/s  %s" % (orbit_speed,
                      "clockwise" if orbit_dir > 0 else "anticlockwise")
                      if orbit_on else "ORBIT OFF")
            elif k == ord("["):
                orbit_dir = -1.0
                print("orbit direction: anticlockwise")
            elif k == ord("]"):
                orbit_dir = 1.0
                print("orbit direction: clockwise")
            elif k == ord("l"):
                br.set_sticks(0, 0, 0, 0); br.land(); armed = False
                print("LAND commanded")
            elif k in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        # Stop the sender FIRST, then zero by hand. Otherwise the sender keeps
        # posting whatever was last in the slot while we try to stand down.
        br.set_sticks(0, 0, 0, 0)
        br._stop.set()
        time.sleep(0.1)
        for _ in range(6):
            br.zero(); time.sleep(0.02)
        br.close(); video.stop(); lf.close()
        for _r in (rec, rec_raw):
            if _r is not None:
                try:
                    _r.stdin.close(); _r.wait(timeout=15)
                except Exception:
                    pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print(f"\nstopped. sticks zeroed. log: {logpath}")
        # The two range estimates disagree by exactly D_SCALE. If telemetry
        # was present for long enough, say what this flight thinks it is --
        # but never write it. You decide whether to believe a number the
        # system measured about itself.
        print("\n" + ad_yaw.report())
        print(ad_vert.report())
        if hasattr(tracker, "report"):
            print("\n" + tracker.report())
        rep = ctl.scale_est.report() if "ctl" in dir() else None
        if rep:
            print(f"\nD_SCALE check: geometry and ball-diameter ranges agree "
                  f"at D_SCALE = {rep['d_scale']} "
                  f"(config says {rep['current']}, {rep['samples']} samples)")
            if abs(rep["d_scale"] - rep["current"]) > 0.08:
                print("  -> worth updating config.D_SCALE to that.")


if __name__ == "__main__":
    main()
