#!/usr/bin/env python3
"""Walk the whole chain and say exactly which link is broken.

Run this before every session. It takes ten seconds and it replaces the
twenty minutes of guessing you would otherwise do standing on a field.

    python3 check_link.py            # uses config.BRIDGE["host"]
    python3 check_link.py --discover # find the phone by UDP broadcast

The chain, in the order it has to come up:

    laptop -> MediaMTX (8889 WHIP in, 8554 RTSP out, 9997 API)
    laptop -> phone :8080  HTTP commands, and GET /config for the drone name
    laptop -> phone :8081  telemetry -- THIS is what makes the phone publish
    phone  -> MediaMTX     WHIP video appears as a path
    laptop -> RTSP         frames actually decode
"""
import argparse, json, os, socket, subprocess, sys, time, urllib.request
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import config
import bridge as B

OK, BAD, WARN = "  OK  ", " FAIL ", " ??   "


def say(tag, label, detail=""):
    print(f"[{tag}] {label}" + (f"   {detail}" if detail else ""))


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return None
    finally:
        s.close()


def http_json(url, timeout=1.5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--host", default=None)
    a = ap.parse_args()

    fails = []
    print()
    ip = lan_ip()
    say(OK if ip else WARN, "this laptop", ip or "no route found")

    # 1. MediaMTX
    try:
        paths = http_json("http://127.0.0.1:9997/v3/paths/list")
        say(OK, "MediaMTX API on 9997", f"{paths.get('itemCount', 0)} path(s)")
        mtx = True
    except Exception as e:
        say(BAD, "MediaMTX API on 9997", f"{type(e).__name__}")
        print("       -> start it:  ./start_video.sh")
        fails.append("mediamtx")
        mtx, paths = False, None

    # 2. find the phone
    host = a.host or config.BRIDGE["host"]
    if a.discover:
        found = B.discover()
        if found:
            say(OK, "discovery", f"WildBridge at {found}")
            host = found
        else:
            say(BAD, "discovery", "no answer on UDP 30000")
            fails.append("discovery")
    say(OK, "using phone address", host)

    # 3. HTTP + drone name
    br = B.Bridge(host=host, dry_run=True)
    cfg = br.get_config()
    if cfg:
        say(OK, "phone HTTP :8080", json.dumps(cfg))
    else:
        say(BAD, "phone HTTP :8080", br.last_error or "no answer")
        print("       -> is WildBridge open and on the same wifi?")
        fails.append("http")
    name = (cfg or {}).get("droneName") or config.BRIDGE["drone_name"]

    # 4. telemetry -- and this is what starts the video
    br.start_telemetry()
    t0 = time.time()
    while time.time() - t0 < 6 and not br.telemetry:
        time.sleep(0.2)
    if br.telemetry:
        t = br.telemetry
        say(OK, "phone telemetry :8081",
            f"{len(t)} fields, flightMode={t.get('flightMode', '?')}, "
            f"sats={t.get('satelliteCount', '?')}, "
            f"battery={t.get('batteryLevel', '?')}%")
        rid = t.get("uasRemoteId")
        if rid is None:
            say(WARN, "Remote ID",
                "not reported -- app predates the RemoteID patch, rebuild it")
        elif "error" in str(rid).lower() or "exception" in str(rid).lower():
            say(BAD, "Remote ID", str(rid))
            fails.append("remoteid")
        else:
            say(OK, "Remote ID", str(rid))
        if t.get("takeoffBlockReason"):
            say(WARN, "takeoff blocked", str(t["takeoffBlockReason"]))
    else:
        say(BAD, "phone telemetry :8081", "connected but no JSON arrived")
        fails.append("telemetry")

    # 5. did the phone start publishing?
    if mtx:
        found_path = None
        t0 = time.time()
        while time.time() - t0 < 12:
            try:
                paths = http_json("http://127.0.0.1:9997/v3/paths/list")
                for it in paths.get("items", []):
                    if it.get("ready"):
                        found_path = it
                        break
            except Exception:
                pass
            if found_path:
                break
            time.sleep(1.0)
        if found_path:
            say(OK, "phone is publishing", f"path '{found_path.get('name')}' ready")
            name = found_path.get("name") or name
        else:
            say(BAD, "phone is publishing", "no ready path after 12 s")
            print("       -> WildBridge starts WHIP on the FIRST telemetry client.")
            print("          If you had another client connected already, restart the app.")
            fails.append("whip")

    # 6. frames
    url = config.video_url(name)
    try:
        import cv2
        # TCP, same as live.py -- MediaMTX is TCP-only and FFmpeg's default
        # UDP attempt costs a failed SETUP before it falls back
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                              "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
        cap = cv2.VideoCapture(url)
        got, shape = False, None
        t0 = time.time()
        while time.time() - t0 < 10:
            ok, f = cap.read()
            if ok and f is not None:
                got, shape = True, f.shape
                break
        cap.release()
        if got:
            say(OK, "RTSP frames", f"{url}  {shape[1]}x{shape[0]}")
        else:
            say(BAD, "RTSP frames", f"nothing decoded from {url}")
            fails.append("rtsp")
    except Exception as e:
        say(BAD, "RTSP frames", f"{type(e).__name__}: {e}")
        fails.append("rtsp")

    print()
    if fails:
        print("BROKEN LINKS: " + ", ".join(fails))
        print("Fix them top to bottom -- each one below depends on the ones above.")
        return 1
    print("Whole chain is up. You can run:")
    print(f"    python3 live.py --host {host}            # dry run, nothing is sent")
    print(f"    python3 live.py --host {host} --live     # SPACE to arm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
