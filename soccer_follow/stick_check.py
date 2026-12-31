"""Find out why virtual stick commands are not moving the aircraft.

THE EVIDENCE THIS EXISTS TO EXPLAIN
-----------------------------------
Flight 20260906_151851, armed 48.1 s to 119.3 s. For 36 seconds straight the
controller commanded yaw at or near the 0.35 rad/s limit -- 20 deg/s -- and
the ball sat at +325 px off centre the entire time, never moving. At 20 deg/s
that error sweeps through zero in about two seconds. The aircraft did not turn
at all. Altitude held 4.3-4.6 m the whole time: it was in a normal GPS hover,
ignoring us.

The same is true of flight 133543 from t=108: yaw commanded +0.15 to +0.29 for
ten seconds, ball parked at +250 to +300 px. It never responded either.

So the commands are computed correctly and are not taking effect. There are
only a few places that can happen, and each leaves a different fingerprint:

  1. the HTTP POST never lands            -> low ok%, last_error set
  2. the POST lands, virtual stick is off -> high ok%, flightMode unchanged
  3. virtual stick is on, RC overrides it -> isManualOverrideActive true
  4. all of the above fine, aircraft still ignores it -> firmware/mode issue

This prints which one it is.

    python3 stick_check.py --live            # safe: enables VS, sends zeros
    python3 stick_check.py --live --move     # commands a small yaw. AIRCRAFT
                                             # MUST BE HOVERING, CLEAR SPACE.

Run the safe version first. If it already shows the fingerprint, you never
need the moving one.
"""
import argparse
import time

import config
from bridge import Bridge, locate

KEYS = ("flightMode", "isManualOverrideActive", "readyToTakeoff",
        "takeoffBlockReason", "isFlying", "areMotorsOn")


def snap(br):
    t = br.telemetry or {}
    d = {k: t.get(k) for k in KEYS}
    loc = t.get("location") or {}
    d["altitude"] = loc.get("altitude")
    att = t.get("attitude") or {}
    d["yaw"] = att.get("yaw", t.get("heading"))
    return d


def show(tag, d):
    print("  %-8s %s" % (tag, "  ".join(
        "%s=%s" % (k, v) for k, v in d.items() if v is not None)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--move", action="store_true",
                    help="actually command yaw. Aircraft must be HOVERING in "
                         "clear space with nothing within 10 m.")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--yaw", type=float, default=0.35,
                    help="stick units, same axis live.py drives")
    a = ap.parse_args()

    host = locate(a.host)
    br = Bridge(host=host, dry_run=not a.live)
    br.start_telemetry()
    print("bridge %s   %s\n" % (host, "LIVE" if a.live else "DRY RUN"))

    t0 = time.time()
    while not br.telemetry and time.time() - t0 < 8:
        time.sleep(0.1)
    if not br.telemetry:
        raise SystemExit("no telemetry. Is the RC on and WildBridge running?")

    print("BEFORE")
    before = snap(br)
    show("state", before)
    t = br.telemetry or {}
    unknown = [k for k in KEYS if k not in t]
    if unknown:
        print("  (this build of WildBridge does not report: %s)"
              % ", ".join(unknown))
    print()

    if not a.live:
        print("DRY RUN. Re-run with --live.")
        return

    # ---- 1. can we even reach the command port? -------------------------
    ok = br.get_config()
    print("GET /config          %s" % ("ok" if ok else "FAILED: %s" % br.last_error))

    # ---- 2. enable virtual stick ----------------------------------------
    got = br.enable_vs()
    print("POST enableVirtualStick  %s"
          % ("ok" if got else "FAILED: %s" % br.last_error))
    time.sleep(1.0)
    after_vs = snap(br)
    show("after", after_vs)
    if before.get("flightMode") == after_vs.get("flightMode"):
        print("  flightMode did not change. On this airframe virtual stick")
        print("  usually shows as its own mode -- if it never appears, the")
        print("  aircraft is not accepting the request.")
    print()

    # ---- 3. hammer the stick endpoint -----------------------------------
    n_ok = n_bad = 0
    lat = []
    yaw_cmd = a.yaw if a.move else 0.0
    print("sending %.2f yaw for %.1f s at %.0f Hz%s"
          % (yaw_cmd, a.seconds, config.CONTROL_HZ,
             "" if a.move else "   (zeros -- nothing will move)"))
    y0 = snap(br).get("yaw")
    period = 1.0 / config.CONTROL_HZ
    nxt = time.time()
    end = time.time() + a.seconds
    while time.time() < end:
        now = time.time()
        if now < nxt:
            time.sleep(min(nxt - now, 0.002)); continue
        nxt += period
        t1 = time.time()
        good = br.sticks(yaw_cmd, 0, 0, 0)
        lat.append((time.time() - t1) * 1000.0)
        if good:
            n_ok += 1
        else:
            n_bad += 1
    br.zero()
    y1 = snap(br).get("yaw")

    lat.sort()
    print("  POSTs: %d ok, %d failed  (%.0f%% ok)   median %.0f ms, worst %.0f ms"
          % (n_ok, n_bad, 100.0 * n_ok / max(1, n_ok + n_bad),
             lat[len(lat) // 2], lat[-1]))
    if n_bad:
        print("  last error: %s" % br.last_error)
    print("AFTER")
    show("state", snap(br))
    if y0 is not None and y1 is not None:
        print("  heading %.1f -> %.1f  (moved %.1f deg)" % (y0, y1, y1 - y0))
    print()

    # ---- verdict ---------------------------------------------------------
    mo = snap(br).get("isManualOverrideActive")
    if n_bad > n_ok:
        print("VERDICT: the commands are not reaching the phone.")
        print("  The HTTP port is refusing or timing out. Check the phone has")
        print("  not changed IP, and that WildBridge is in the foreground.")
    elif mo:
        print("VERDICT: isManualOverrideActive is TRUE.")
        print("  The RC sticks are overriding virtual stick. Centre them, and")
        print("  do not touch them while armed.")
    elif a.move and y0 is not None and y1 is not None and abs(y1 - y0) < 3.0:
        print("VERDICT: every POST succeeded and the aircraft did not turn.")
        print("  Virtual stick is being accepted by the bridge and rejected by")
        print("  the aircraft. That is a mode or firmware problem, not ours.")
    else:
        print("VERDICT: POSTs are landing. Read the flightMode line above --")
        print("  if it never entered a virtual-stick mode, that is the fault.")


if __name__ == "__main__":
    main()
