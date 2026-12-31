"""Low-latency RTSP reader.

OpenCV's built-in FFmpeg capture is fine for files and hopeless for a control
loop: it probes the stream for seconds, keeps a reorder queue, and buffers
ahead, which is exactly right for smooth playback and exactly wrong here. Two
seconds of video delay against a 0.33 s dead-time budget is not a tuning
problem, it is an unflyable system.

This runs ffmpeg as a subprocess with every buffer turned off and reads raw
BGR frames off its stdout. A reader thread keeps only the NEWEST frame -- if
this process ever falls behind, the right answer is to throw frames away, not
to queue them.

    r = FFmpegReader("rtsp://127.0.0.1:8554/drone_1")
    frame, t = r.latest()

Same latest()/stop() interface as the OpenCV path in live.py, so it drops in.
"""
import os
import re
import subprocess
import threading
import time

import numpy as np

# Every one of these is here to remove a buffer:
#   nobuffer            do not buffer input packets
#   low_delay           tell the decoder not to hold frames for reordering
#   probesize/analyze   stop inspecting the stream before starting; costs
#                       ~1-2 s at startup otherwise
#   reorder_queue_size  no RTSP jitter buffer at all
#   max_delay 0         do not wait for late packets
#   tcp                 MediaMTX is TCP-only; UDP costs a failed SETUP first
LOW_LATENCY = [
    "-fflags", "nobuffer+discardcorrupt",
    "-flags", "low_delay",
    "-probesize", "32",
    "-analyzeduration", "0",
    "-reorder_queue_size", "0",
    "-max_delay", "0",
    "-rtsp_transport", "tcp",
]


def probe_size(url, timeout=6.0, wait=30.0):
    """(width, height, fps). Waits for the stream instead of failing at once.

    The phone starts publishing only when something connects to its telemetry
    port, and it can take a few seconds after that. A single 8 s probe turned
    that ordinary startup delay into a Python traceback at the field, with the
    aircraft airborne and the battery running down. Retry, and when it really
    is not coming, say what to check rather than printing a stack trace.
    """
    t0 = time.time()
    last = ""
    while time.time() - t0 < wait:
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-rtsp_transport", "tcp",
                 "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,r_frame_rate",
                 "-of", "default=nw=1:nk=1", url],
                capture_output=True, text=True, timeout=timeout)
            vals = [v for v in out.stdout.strip().splitlines() if v]
            if len(vals) >= 3:
                w, h = int(vals[0]), int(vals[1])
                num, den = (vals[2].split("/") + ["1"])[:2]
                return w, h, float(num) / float(den or 1)
            last = out.stderr.strip()[:120]
        except subprocess.TimeoutExpired:
            last = "ffprobe timed out"
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e)
        print("  waiting for the stream ... (%s)" % (last or "no video yet"))
        time.sleep(2.0)

    raise SystemExit(
        "\nNo video on %s after %.0f s.\n"
        "  1. Is WildBridge on its Default Layout screen?\n"
        "  2. WildBridge starts publishing on the FIRST telemetry client. If\n"
        "     anything connected earlier this session, the latch is stale --\n"
        "     leave Default Layout and re-enter it, or force-close and reopen\n"
        "     the app, then try again.\n"
        "  3. Is MediaMTX running?  ./start_video.sh\n"
        "  4. curl -s http://127.0.0.1:9997/v3/paths/list   <- is a path ready?\n"
        % (url, wait))


_SIZE_RE = re.compile(r"Stream #\d+:\d+.*?Video:.*?[\s,](\d{3,5})x(\d{3,5})")


def _size_from_ffmpeg(url, wait=20.0, log=None):
    """Start ffmpeg and read the frame size out of its own banner.

    ffmpeg keeps trying to connect where ffprobe gives up, and it prints
    "Stream #0:0: Video: h264 ... 1920x1080 ..." the moment it has a header.
    That is the stream's real size, from the tool that is about to decode it,
    rather than a number we picked.
    """
    cmd = (["ffmpeg", "-hide_banner", "-loglevel", "info"] + LOW_LATENCY
           + ["-i", url, "-an", "-sn", "-f", "null", "-"])
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, bufsize=0)
    except Exception:
        return None
    t0 = time.time()
    buf = b""
    try:
        while time.time() - t0 < wait:
            chunk = p.stderr.read(256)
            if not chunk:
                if p.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            buf += chunk
            m = _SIZE_RE.search(buf.decode("utf-8", "replace"))
            if m:
                return int(m.group(1)), int(m.group(2))
        return None
    finally:
        try:
            p.kill()
        except Exception:
            pass


class FFmpegReader:
    def __init__(self, url, width=None, height=None, log=None,
                 fallback=(1280, 720)):
        """Probe for the real size, but never depend on the probe.

        MediaMTX has to wait for a keyframe before it can describe a WebRTC
        stream to an RTSP reader, and a throttling phone can take longer to
        emit one than any sane probe timeout.

        The old fallback FORCED 1280x720 with a scale filter. That was wrong,
        and it cost real quality: flights 155921 and 162808 were publishing
        1920x1080 -- three earlier runs that day probed cleanly and printed
        "video is 1920x1080" -- and both got scaled down to 720p before the
        detector ever saw a frame, purely because ffprobe lost a race with the
        stream coming up. A 20 px ball became a 20 px ball instead of a 30 px
        one, on the axis where the whole system is marginal.

        So the fallback no longer guesses. ffmpeg is more patient about
        connecting than ffprobe is, and it announces the stream size on stderr
        as soon as it has one. Start it with no scale filter, read the size it
        reports, and use that. Only if ffmpeg cannot say either does it force
        a size, and then it says so in as many words.
        """
        self.url = url
        self.scaled = False
        if width is None or height is None:
            try:
                width, height, _ = probe_size(url, timeout=5.0, wait=12.0)
            except SystemExit:
                print("  probe gave up; asking ffmpeg directly "
                      "(NOT assuming a size)")
                got = _size_from_ffmpeg(url, log=log)
                if got:
                    width, height = got
                    print("  ffmpeg reports %dx%d" % (width, height))
                else:
                    width, height = fallback
                    self.scaled = True
                    print("  !! ffmpeg could not report a size either; forcing "
                          "%dx%d.\n     If the stream is actually 1080p this "
                          "is throwing away half the pixels --\n     quit, "
                          "wait for the feed, and relaunch." % (width, height))
        self.W, self.H = width, height
        self.nbytes = width * height * 3

        cmd = (["ffmpeg", "-hide_banner", "-loglevel", "error"]
               + LOW_LATENCY
               + ["-i", url,
                  "-an", "-sn"]
               + (["-vf", "scale=%d:%d" % (width, height)] if self.scaled else [])
               + [
                  "-f", "rawvideo", "-pix_fmt", "bgr24",
                  "-vsync", "0",           # never duplicate or drop to fit a clock
                  "-"])
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE,
            stderr=(open(log, "wb") if log else subprocess.DEVNULL),
            bufsize=0)

        self.frame, self.t, self.n = None, 0.0, 0
        self.ok = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        buf = bytearray()
        stdout = self.proc.stdout
        while self.ok:
            chunk = stdout.read(self.nbytes - len(buf))
            if not chunk:
                self.ok = False
                break
            buf += chunk
            if len(buf) < self.nbytes:
                continue
            arr = np.frombuffer(bytes(buf), np.uint8).reshape(self.H, self.W, 3)
            buf = bytearray()
            with self.lock:
                # newest only. deliberately no queue.
                self.frame, self.t, self.n = arr, time.monotonic(), self.n + 1

    def latest(self):
        with self.lock:
            return self.frame, self.t

    @property
    def frames(self):
        return self.n

    def stop(self):
        self.ok = False
        try:
            self.proc.kill()
        except Exception:
            pass
