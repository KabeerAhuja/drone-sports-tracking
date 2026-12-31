#!/usr/bin/env python3
"""What the aircraft says about itself, in plain language.

The banner at the top of the WildBridge screen -- the one that tells you why
it will not take off -- is DJIDeviceStatus, and WildBridge already publishes
it in telemetry as takeoffBlockReason. So there is no need to read the
warning off a phone screen or dig through logcat (DJI's SDK does not log its
status there anyway): ask the bridge.

    python3 status.py               # one snapshot
    python3 status.py --watch       # keep printing as it changes

Needs only the phone. No MediaMTX, no video.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config
from bridge import Bridge, discover, locate

# DJIDeviceStatus values that block takeoff, and what to do about each.
BLOCK_HELP = {
    "NORMAL": "ready",
    "NORMAL_IN_THE_AIR": "already flying -- this is not a fault",
    "NO_CONNECTION": "aircraft not connected to the RC",
    "GPS_SIGNAL_WEAK": "not enough satellites yet -- go outside, wait for 10+",
    "COMPASS_ERROR": "compass needs calibrating, or you are near metal",
    "IMU_CALIBRATION_NEEDED": "calibrate the IMU in DJI Fly, on a level surface",
    "IMU_ERROR": "IMU fault -- calibrate, then power cycle",
    "LOW_BATTERY": "battery too low to take off",
    "SERIOUS_LOW_BATTERY": "battery critically low",
    "BATTERY_ERROR": "battery fault or not seated",
    "IN_RESTRICTED_ZONE": "geofence: you are inside a DJI no-fly zone",
    "APPROACHING_RESTRICTED_ZONE": "geofence: close to a restricted area",
    "IN_AUTHORIZATION_ZONE": "geofence: needs unlocking in your DJI account",
    "IN_WARNING_ZONE": "geofence warning zone",
    "AIRCRAFT_NEED_ACTIVATION": "aircraft not activated -- open DJI Fly once, online",
    "AIRCRAFT_NEED_UPGRADE": "aircraft firmware update required",
    "FIRMWARE_UPGRADING": "firmware updating right now, wait",
    "REMOTE_ID_ERROR": "Remote ID not broadcasting -- see FIELD_TEST.md",
    "CANT_TAKEOFF_HMS": "a Health Management System fault -- see the hms list "
                        "below, or tap the warning banner in the app",
    "USER_NOT_LOGIN": "sign in to the DJI account in the app",
    "LOW_RC_POWER": "the CONTROLLER's battery is low -- charge the RC, not the "
                    "aircraft. The drone battery reads separately below.",
    "LOW_RADIO_QUALITY": "weak RC-to-aircraft link",
    "RC_CALIBRATION_NEEDED": "calibrate the RC sticks in DJI Fly",
}


def row(k, v, note=""):
    print("  %-22s %-28s %s" % (k, v, note))


def show(t):
    if not t:
        print("  (no telemetry yet)")
        return
    loc = t.get("location") or {}
    gim = t.get("gimbalAttitude") or {}
    reason = str(t.get("takeoffBlockReason", "?"))
    ready = t.get("readyToTakeoff")

    print("\n  --- can it fly? ---")
    row("readyToTakeoff", ready)
    row("takeoffBlockReason", reason, BLOCK_HELP.get(reason, ""))
    rid = t.get("uasRemoteId")
    ridtxt = str(rid) if rid is not None else "(not reported)"
    ridnote = ""
    if rid is None:
        ridnote = "app predates the RemoteID patch"
    elif "IDLE" in ridtxt:
        # Observed 2026-09-06: still IDLE while airborne at 9.7 m. So the
        # earlier note here -- "it starts at takeoff" -- was wrong. What
        # actually matters is that HMS is clear and the aircraft flies; this
        # field evidently does not track what the airframe is broadcasting.
        ridnote = "idle; not a blocker (HMS is what gates takeoff)"
    elif "isBroadcastRemoteIdEnabled=true" in ridtxt:
        ridnote = "broadcasting"
    row("uasRemoteId", ridtxt[:60], ridnote)

    hms = t.get("hms")
    if hms is None:
        row("hms", "(not reported)", "rebuild the app to get the actual fault")
    elif not hms:
        row("hms", "none", "no health faults")
    else:
        print("\n  --- health faults (this is what blocks takeoff) ---")
        for m in hms:
            if isinstance(m, dict):
                head = m.get("title") or m.get("code") or "?"
                print("    * %s" % head)
                for k in ("description", "level", "code", "component"):
                    v = m.get(k)
                    if v:
                        print("        %-12s %s" % (k, v))
            else:
                print("    * %s" % m)

    # The video link, from the SENDER's point of view. This is the half of the
    # story the Mac cannot see: whether the phone is dropping frames before
    # they ever hit the network (encoder/thermal) or sending them fine and the
    # Wi-Fi is losing them. Those have opposite fixes.
    w = t.get("webRtc") or {}
    if w:
        print("\n  --- video link (phone side) ---")
        row("source", "%sx%s" % (w.get("sourceWidth"), w.get("sourceHeight")))
        row("sending", "%sx%s" % (w.get("outputWidth"), w.get("outputHeight")))
        inf, outf, dropf = w.get("inputFps"), w.get("outputFps"), w.get("droppedFps")
        row("fps in / out / dropped", "%s / %s / %s" % (inf, outf, dropf),
            "phone is dropping frames before they reach the network"
            if isinstance(dropf, (int, float)) and dropf > 1 else "")
        row("frame processing", "%s ms" % w.get("averageFrameProcessingMs"),
            "phone is struggling to encode" if
            isinstance(w.get("averageFrameProcessingMs"), (int, float))
            and w["averageFrameProcessingMs"] > 25 else "")
        tot, td = w.get("totalFrames"), w.get("totalDroppedFrames")
        if isinstance(tot, int) and tot > 0 and isinstance(td, int):
            row("dropped overall", "%d / %d = %.1f%%" % (td, tot, 100.0 * td / tot))
        row("saturation", w.get("saturationState"))
        row("scale mode", w.get("scaleMode"))
        row("status", w.get("status"))
        if w.get("recoveryCount"):
            row("recoveries", w["recoveryCount"], "the stream has restarted itself")
        if w.get("lastError"):
            row("last error", str(w["lastError"])[:60])

    print("\n  --- where is it? ---")
    fm = str(t.get("flightMode"))
    row("flightMode", fm,
        "SPORT -- switch the RC to Normal before any autonomous command"
        if "SPORT" in fm else "")
    row("satellites", t.get("satelliteCount"),
        "10+ wanted before takeoff" if isinstance(t.get("satelliteCount"), int)
        and t["satelliteCount"] < 10 else "")
    row("altitude", loc.get("altitude"))
    row("homeSet", t.get("homeSet"))
    bat = t.get("batteryLevel")
    low = t.get("lowBatteryThreshold")
    crit = t.get("seriousLowBatteryThreshold")
    home = t.get("batteryNeededToGoHome")
    note = ""
    if isinstance(bat, int):
        if isinstance(crit, int) and bat <= crit:
            note = "CRITICAL -- it will force-land"
        elif isinstance(low, int) and bat <= low:
            note = "below the low-battery warning at %d%%" % low
        elif bat < 40:
            note = "enough to hover, not enough for a useful session"
    row("battery", "%s%%" % bat, note)
    row("  warn / critical", "%s%% / %s%%" % (low, crit))
    if home is not None:
        row("  needed to get home", "%s%%" % home)
    rem = t.get("remainingFlightTime")
    if rem:
        row("  est. flight time", "%s s" % rem)
    row("gimbal pitch", gim.get("pitch"))
    row("manualOverride", t.get("isManualOverrideActive"),
        "clear it in the app before any autonomous command"
        if t.get("isManualOverrideActive") else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None)
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--raw", action="store_true", help="dump the whole JSON")
    a = ap.parse_args()

    # Always locate rather than trust config: the phone's address is DHCP's
    # to change, and it does.
    host = locate(a.host)
    br = Bridge(host=host, dry_run=True)
    print("bridge at %s" % br.host)
    br.start_telemetry()

    t0 = time.time()
    while time.time() - t0 < 8 and not br.telemetry:
        time.sleep(0.2)
    if not br.telemetry:
        raise SystemExit(
            "no telemetry. Is WildBridge on its Default Layout screen? "
            "The servers only start there.")

    if a.raw:
        print(json.dumps(br.telemetry, indent=2))
        return 0

    if not a.watch:
        show(br.telemetry)
        print()
        return 0

    last = None
    print("watching. ctrl-c to stop.")
    try:
        while True:
            t = br.telemetry
            key = (t.get("takeoffBlockReason"), t.get("flightMode"),
                   t.get("satelliteCount"), t.get("isManualOverrideActive"))
            if key != last:
                print("\n[%s]" % time.strftime("%H:%M:%S"))
                show(t)
                last = key
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
