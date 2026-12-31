#!/usr/bin/env python3
"""A fake WildBridge, so you can test the entire live loop today.

Pretends to be the phone: serves video over HTTP MJPEG, accepts the same
POST /send/* endpoints, and streams plausible telemetry. Nothing flies.

  Terminal 1:  python mock_bridge.py --clip clips/synthetic.mp4
  Terminal 2:  python live.py --video http://127.0.0.1:8888/video \
                              --host 127.0.0.1 --method color --live

Then press SPACE in the live window and watch terminal 1 print the sticks it
receives. If that works, the only untested thing left is the real phone.
"""
import argparse, json, math, socket, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np
import config
import vidio

CLIP = None
FPS = 30.0
GIM_NOMINAL = -35.0        # where the mock camera starts
STATE = dict(n=0, last="", vs=False, t0=time.monotonic(),
             gim_cmd=GIM_NOMINAL, gim_now=GIM_NOMINAL)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/config":
            body = json.dumps({"droneName": "drone_1", "ipAddress": "127.0.0.1",
                               "httpPort": 8080, "telemetryPort": 8081,
                               "videoMode": "whip"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body); return
        if not self.path.startswith("/video"):
            self.send_error(404); return
        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        cap = cv2.VideoCapture(CLIP)
        try:
            while True:
                r, f = cap.read()
                if not r:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                # Close the camera loop. Tilting the gimbal down by dp
                # degrees moves everything below the axis UP in the frame by
                # dp * focal_px / 57.3. Without this the mock is open-loop:
                # the gimbal command changes nothing the tracker can see, the
                # vertical error never nulls, and the integrator walks into
                # the -90 endstop looking exactly like a real fault.
                dp = STATE.get("gim_now", GIM_NOMINAL) - GIM_NOMINAL
                if abs(dp) > 0.05:
                    fpx = config.focal_px(f.shape[1])
                    shift = int(round(dp * fpx / 57.2958))
                    M = np.float32([[1, 0, 0], [0, 1, shift]])
                    f = cv2.warpAffine(f, M, (f.shape[1], f.shape[0]),
                                       borderMode=cv2.BORDER_REPLICATE)
                ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue
                b = jpg.tobytes()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 b"Content-Length: " + str(len(b)).encode() +
                                 b"\r\n\r\n" + b + b"\r\n")
                time.sleep(1.0/FPS)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            cap.release()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n).decode() if n else ""
        path = self.path
        STATE["n"] += 1
        if path == "/send/stick":
            STATE["last"] = body
            try:
                lx, ly, rx, ry = [float(v) for v in body.split(",")]
                # pretend the aircraft responds at these true rates, so
                # calibrate.py can be exercised without an aircraft. These are
                # NOT config values -- the point of the test is that the script
                # recovers them from telemetry alone.
                STATE["v_fwd"] = ry * 8.4
                STATE["v_lat"] = rx * 7.1
                STATE["v_up"] = ly * 2.6
                STATE["yaw_rate"] = lx * 1.9
                STATE["stick_t"] = time.monotonic()
            except Exception:
                pass
            if STATE["n"] % 10 == 0:
                try:
                    lx, ly, rx, ry = [float(v) for v in body.split(",")]
                    bar = lambda v: ("=" * int(abs(v)*40)).rjust(12) if v < 0 else \
                                    " "*12 + "=" * int(abs(v)*40)
                    print(f"  stick  yaw{lx:+6.3f} thr{ly:+6.3f} "
                          f"roll{rx:+6.3f} pitch{ry:+6.3f}   |{bar(ry)}")
                except Exception:
                    print(f"  stick  (unparsed) {body!r}")
        elif path == "/send/gimbal/pitch":
            try:
                STATE["gim_cmd"] = float(body.split(",")[1])
            except Exception:
                pass
            if STATE["n"] % 5 == 0:
                print(f"  gimbal  pitch -> {STATE.get('gim_cmd')} deg")
        else:
            print(f"  >>> {path}  {body!r}")
            if path == "/send/enableVirtualStick":
                STATE["vs"] = True
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")


def telemetry_server(port):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port)); srv.listen(4)
    while True:
        c, _ = srv.accept()
        threading.Thread(target=_tele_client, args=(c,), daemon=True).start()


def _sim_loop():
    """ONE thread owns the pretend aircraft's state.

    It used to live inside the per-client telemetry loop, so with two clients
    connected the heading got integrated twice and the mock reported ~1.7x the
    true yaw rate. A calibration run against that would have produced a
    confidently wrong number and the aircraft would have got the blame.
    Physics belongs in one place, stepped on wall-clock time.
    """
    while True:
        now = time.monotonic()
        dt = min(0.2, now - STATE.get("sim_t", now))
        STATE["sim_t"] = now

        # commands expire, same as the real deadman
        if now - STATE.get("stick_t", 0.0) > 0.6:
            for k in ("v_fwd", "v_lat", "v_up", "yaw_rate"):
                STATE[k] = 0.0

        lag = 1.0 - math.exp(-dt / 0.35) if dt > 0 else 0.0
        for k in ("v_fwd", "v_lat", "v_up", "yaw_rate"):
            ak = "a_" + k
            STATE[ak] = STATE.get(ak, 0.0) + lag * (STATE.get(k, 0.0) - STATE.get(ak, 0.0))

        STATE["hdg"] = (STATE.get("hdg", 0.0)
                        + math.degrees(STATE.get("a_yaw_rate", 0.0)) * dt) % 360

        want = STATE.get("gim_cmd", GIM_NOMINAL)
        cur = STATE.get("gim_now", GIM_NOMINAL)
        STATE["gim_now"] = cur + max(-25.0 * dt, min(25.0 * dt, want - cur))

        time.sleep(0.02)


def _tele_client(c):
    """Telemetry in WildBridge's ACTUAL schema.

    This used to emit a flat dict I made up -- altitude, gimbalPitch -- which
    meant every test against the mock passed while the field code would have
    read None from the real nested JSON and silently disabled the geometry.
    A mock whose schema differs from the thing it mocks tests nothing.
    Fields below match buildTelemetryJson() in WildBridgeDefaultLayoutActivity.
    """
    try:
        while True:
            t = time.monotonic() - STATE["t0"]
            hr = math.radians(STATE.get("hdg", 0.0))
            vf, vl = STATE.get("a_v_fwd", 0.0), STATE.get("a_v_lat", 0.0)
            vn = vf * math.cos(hr) - vl * math.sin(hr)
            ve = vf * math.sin(hr) + vl * math.cos(hr)
            msg = {
                "droneName": "drone_1",
                "location": {"latitude": 37.7749, "longitude": -122.4194,
                             "altitude": round(12.0 + 0.2 * math.sin(t), 2)},
                "attitude": {"pitch": 0.0, "roll": 0.0,
                             "yaw": round(STATE.get("hdg", 0.0), 2)},
                "gimbalAttitude": {"pitch": round(STATE.get("gim_now", GIM_NOMINAL), 2),
                                   "roll": 0.0, "yaw": 0.0},
                "speed": {"x": round(vn, 3), "y": round(ve, 3),
                          "z": round(-STATE.get("a_v_up", 0.0), 3)},
                "heading": round(STATE.get("hdg", 0.0), 2),
                "batteryLevel": 88 - int(t / 60),
                "satelliteCount": 14,
                "flightMode": "GPS",
                "isManualOverrideActive": False,
                "homeSet": True,
            }
            c.sendall((json.dumps(msg) + "\n").encode())
            time.sleep(0.1)
    except Exception:
        pass
    finally:
        c.close()


def main():
    global CLIP, FPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="clips/synthetic.mp4")
    ap.add_argument("--cmd-port", type=int, default=8080)
    ap.add_argument("--tele-port", type=int, default=8081)
    ap.add_argument("--video-port", type=int, default=8888)
    a = ap.parse_args()
    cap, FPS, CLIP = vidio.open_clip(a.clip)
    cap.release()

    threading.Thread(target=_sim_loop, daemon=True).start()
    threading.Thread(target=telemetry_server, args=(a.tele_port,),
                     daemon=True).start()
    threading.Thread(
        target=lambda: ThreadingHTTPServer(("0.0.0.0", a.video_port),
                                           Handler).serve_forever(),
        daemon=True).start()

    print(f"mock bridge up")
    print(f"  video      http://127.0.0.1:{a.video_port}/video   ({CLIP}, {FPS:.0f} fps, loops)")
    print(f"  commands   http://127.0.0.1:{a.cmd_port}/send/*")
    print(f"  telemetry  tcp  127.0.0.1:{a.tele_port}")
    print(f"\nnow run:  python live.py --video http://127.0.0.1:{a.video_port}/video "
          f"--host 127.0.0.1 --method color --live\n")
    ThreadingHTTPServer(("0.0.0.0", a.cmd_port), Handler).serve_forever()


if __name__ == "__main__":
    main()
