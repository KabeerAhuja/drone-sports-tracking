"""Record the sideline, so the rail can run along it instead of due north.

    ./run.sh rail_setup.py --host <phone-ip>

Fly the aircraft to a point on the sideline, press ENTER. Do that three
times, spread out along the line -- the ends and the middle. It fits a
straight line through the three fixes, prints the bearing, and writes
rail.json. Then:

    ./run.sh live.py --host <ip> --live --record --rail rail.json ...

WHY THREE AND NOT TWO
---------------------
Two points define a line exactly, which means any GPS error in either one
goes straight into the bearing with nothing to check it against. At 60 m
apart, 1.5 m of error is 1.4 deg of rail bearing -- and the aircraft holds
its heading square to that, so the error shows up as the ball sitting off
centre for the whole flight. The third point does not remove the error but
it does REVEAL it: this prints how far each fix sits off the fitted line,
so a bad one is obvious before you fly rather than after.
"""
import argparse
import json
import math
import sys

import bridge
import config

R_EARTH = 6378137.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=config.BRIDGE["host"])
    ap.add_argument("--out", default="rail.json")
    a = ap.parse_args()

    br = bridge.Bridge(a.host, dry_run=True)
    br.start_telemetry()
    print("waiting for telemetry from %s ..." % a.host)
    pts = []
    while len(pts) < 3:
        tl = br.telemetry or {}
        loc = (tl.get("location") or {})
        lat, lon = loc.get("latitude"), loc.get("longitude")
        alt = loc.get("altitude")
        ok = (lat is not None and lon is not None
              and not (abs(lat) < 0.001 and abs(lon) < 0.001))
        if not ok:
            sys.stdout.write("\r  no GPS fix yet ...            ")
            sys.stdout.flush()
            continue
        sys.stdout.write("\r  point %d of 3 -- fly to the sideline, "
                         "then press ENTER  (%.6f, %.6f  alt %.1f m)   "
                         % (len(pts) + 1, lat, lon, alt or 0.0))
        sys.stdout.flush()
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            print("\naborted")
            return 1
        tl = br.telemetry or {}
        loc = (tl.get("location") or {})
        lat, lon = loc.get("latitude"), loc.get("longitude")
        alt = loc.get("altitude")
        if lat is None or (abs(lat) < 0.001 and abs(lon) < 0.001):
            print("  no fix at that moment -- try again")
            continue
        pts.append((lat, lon, alt))
        print("\n  recorded point %d: %.6f, %.6f   alt %.1f m"
              % (len(pts), lat, lon, alt or 0.0))

    lat0 = sum(p[0] for p in pts) / 3.0
    lon0 = sum(p[1] for p in pts) / 3.0
    ne = [(math.radians(p[0] - lat0) * R_EARTH,
           math.radians(p[1] - lon0) * R_EARTH * math.cos(math.radians(lat0)))
          for p in pts]

    # Total-least-squares line through the three points: the principal axis
    # of their scatter. Ordinary least squares would assume the error is all
    # in one coordinate, which is not true of GPS.
    sxx = sum(n * n for n, e in ne)
    syy = sum(e * e for n, e in ne)
    sxy = sum(n * e for n, e in ne)
    bearing = math.degrees(0.5 * math.atan2(2 * sxy, sxx - syy))
    bearing = (bearing + 360.0) % 180.0        # a line has no direction

    b = math.radians(bearing)
    c, s = math.cos(b), math.sin(b)
    resid = [abs(-n * s + e * c) for n, e in ne]
    span = max(n * c + e * s for n, e in ne) - min(n * c + e * s for n, e in ne)

    print("\n" + "=" * 58)
    print("rail bearing %.1f deg   (%.0f m of sideline covered)"
          % (bearing, span))
    print("each fix sits this far off the fitted line:")
    for i, r in enumerate(resid):
        flag = "   <-- suspect" if r > 1.5 else ""
        print("   point %d: %.2f m%s" % (i + 1, r, flag))
    if span < 20:
        print("\n  WARNING: only %.0f m apart. Spread the points further --"
              % span)
        print("  a short baseline turns small GPS errors into big bearing"
              " errors.")
    if max(resid) > 1.5:
        print("\n  WARNING: one fix is well off the line. Redo it, or the"
              " aircraft")
        print("  will hold a heading that is square to the wrong line.")

    data = dict(bearing_deg=round(bearing, 2),
                lat0=lat0, lon0=lon0,
                points=[dict(lat=p[0], lon=p[1], alt=p[2]) for p in pts],
                span_m=round(span, 1),
                residuals_m=[round(r, 2) for r in resid])
    with open(a.out, "w") as f:
        json.dump(data, f, indent=2)
    print("\nwrote %s -- fly it with:  --rail %s" % (a.out, a.out))
    print("The rail line runs through the MIDDLE of your three points.")
    print("Arm anywhere on it; the arming spot sets the stand-off.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
