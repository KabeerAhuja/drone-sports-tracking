"""Replay saved flights through several ball detectors and score them.

WHAT THIS IS FOR
----------------
The control loop is finished. What limits the drone now is that the detector
loses the ball on individual frames -- 20 dropouts in 31 s on flight
133543, every one of them with the ball sitting near the middle of the
picture at 18-24 px. So the question is no longer "is the code right", it is
"which weights actually see a 20-pixel ball on YOUR grass, in YOUR light,
through YOUR video link".

That is not answerable by argument, and it is not answerable at the field
either -- you cannot fly the same 30 seconds twice. But every flight already
wrote logs/rec_<stamp>_raw.mp4 (the untouched frames) next to
logs/live_<stamp>.csv (what the detector reported for each of those frames,
one row per frame). So the flights can be flown again, offline, as many
times as we like, with a different detector each time.

    python3 bench_detectors.py --flights 5

HOW IT SCORES
-------------
Each config gets a plain full-frame pass -- no ROI crops, no memory, none of
the tracking machinery in yolo_detector.py. That is deliberate: the point is
to compare what the WEIGHTS see, so that whatever wins can then be wrapped in
the tracking code rather than being flattered by it.

A raw detection count is worthless here, because lowering the confidence
threshold always raises it and most of what it adds is grass. So every
detection is judged against where the ball actually is:

  hit%     frames where the config found something consistent with the track
  agree%   of the frames where the LIVE run had a lock, how often this config
           put the ball in the same place (within --gate px). This is the
           accuracy check -- a config can only be trusted if it is high.
  extra%   frames where the live run had NOTHING and this config found the
           ball anyway. THIS IS THE PRIZE. It is the dropouts, recovered.
  wrong%   frames where the live run had a lock and this config disagreed
           with it by more than --gate. False locks.
  stray/f  extra detections per frame that were nowhere near the track --
           the cost of a low threshold, measured.
  gaps     number of dropout runs, and the longest one in frames. The
           control loop does not care about the average; it cares about the
           worst blind stretch.

Read it this way: a config with a higher hit% AND a higher stray/f is not
better, it is guessing. Compare hit% and extra% only between configs whose
stray/f and wrong% are comparable.

The live run's own seen% is printed as the baseline for every flight. That
is the number to beat.

USAGE
-----
    python3 bench_detectors.py --flights 5              # last 5 recordings
    python3 bench_detectors.py --flights 5 --stride 1   # every frame, slower
    python3 bench_detectors.py logs/rec_20260906_133543_raw.mp4 \
        --from-frame 588 --to-frame 1065
    python3 bench_detectors.py --flights 5 --dump out/  # save missed frames

Timestamps in the mp4 are NOT timestamps in the flight log: recordings are
written at a nominal 20 fps while frames arrive at 7-10. Frame index is the
common clock -- one video frame per csv row.
"""
import argparse
import glob
import os
import statistics
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2

SPORTS_BALL = 32          # COCO


def pick_device(pref=None):
    if pref:
        return pref
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# --------------------------------------------------------------------------
# one detector setting under test
# --------------------------------------------------------------------------
class Config:
    def __init__(self, label, weights, conf, imgsz, classes=None,
                 ar_max=2.2, d_max=140.0):
        self.label, self.weights = label, weights
        self.conf, self.imgsz = conf, imgsz
        self.classes, self.ar_max, self.d_max = classes, ar_max, d_max
        self.model = None
        self.reset_stats()

    def reset_stats(self):
        self.n = 0            # frames processed
        self.hits = 0
        self.strays = 0
        self.agree = self.agree_of = 0
        self.wrong = 0
        self.extra = self.extra_of = 0
        self.gapruns, self.confs, self.ds, self.ms = [], [], [], []
        self.last = None
        self.miss = 0
        self._gap = 0

    def load(self, device):
        from ultralytics import YOLO
        self.model = YOLO(self.weights)
        self.device = device

    def new_flight(self):
        self.last = None
        self.miss = 0
        if self._gap:
            self.gapruns.append(self._gap)
            self._gap = 0

    def _infer(self, frame):
        t0 = time.perf_counter()
        kw = dict(imgsz=self.imgsz, conf=self.conf, device=self.device,
                  verbose=False)
        if self.classes is not None:
            kw["classes"] = list(self.classes)
        r = self.model.predict(frame, **kw)[0]
        self.ms.append((time.perf_counter() - t0) * 1000.0)
        out = []
        for box in (r.boxes or []):
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            w, h = x2 - x1, y2 - y1
            if w <= 1 or h <= 1:
                continue
            if max(w, h) / max(1e-6, min(w, h)) > self.ar_max:
                continue
            d = (w + h) / 2.0
            if self.d_max and d > self.d_max:
                continue
            out.append((( x1 + x2) / 2.0, (y1 + y2) / 2.0, d, float(box.conf[0])))
        return out

    def step(self, frame, live_xy, gate, reseed_after):
        """live_xy: (cx, cy) if the live run had a lock on this frame, else None."""
        self.n += 1
        cands = self._infer(frame)

        # what do we measure distance from? the last accepted detection while
        # it is still fresh; otherwise the live run's own answer; otherwise
        # nothing, and the best-confidence candidate seeds a new track.
        ref = None
        if self.last is not None and self.miss <= reseed_after:
            ref = self.last
        elif live_xy is not None:
            ref = live_xy

        hit = None
        if cands:
            if ref is None:
                hit = max(cands, key=lambda c: c[3])
            else:
                near = [c for c in cands
                        if (c[0] - ref[0]) ** 2 + (c[1] - ref[1]) ** 2
                        <= gate * gate]
                if near:
                    hit = min(near, key=lambda c: (c[0] - ref[0]) ** 2
                                                + (c[1] - ref[1]) ** 2)
            self.strays += len(cands) - (1 if hit else 0)

        if live_xy is not None:
            self.agree_of += 1
            if hit is not None:
                dx, dy = hit[0] - live_xy[0], hit[1] - live_xy[1]
                if dx * dx + dy * dy <= gate * gate:
                    self.agree += 1
                else:
                    self.wrong += 1
        else:
            self.extra_of += 1
            if hit is not None:
                self.extra += 1

        if hit is not None:
            self.hits += 1
            self.last = (hit[0], hit[1])
            self.miss = 0
            self.confs.append(hit[3])
            self.ds.append(hit[2])
            if self._gap:
                self.gapruns.append(self._gap)
                self._gap = 0
            return hit
        self.miss += 1
        self._gap += 1
        return None

    def finish(self):
        if self._gap:
            self.gapruns.append(self._gap)
            self._gap = 0

    def row(self):
        med = lambda v: statistics.median(v) if v else float("nan")
        pct = lambda a, b: (100.0 * a / b) if b else float("nan")
        return dict(label=self.label, n=self.n,
                    hit=pct(self.hits, self.n),
                    agree=pct(self.agree, self.agree_of),
                    extra=pct(self.extra, self.extra_of),
                    wrong=pct(self.wrong, self.agree_of),
                    stray=self.strays / max(1, self.n),
                    gaps=len(self.gapruns),
                    longest=max(self.gapruns) if self.gapruns else 0,
                    conf=med(self.confs), d=med(self.ds), ms=med(self.ms))


HDR = ("%-16s %5s %6s %6s %6s %6s %7s %5s %7s %5s %5s %5s"
       % ("config", "n", "hit%", "agree%", "extra%", "wrong%", "stray/f",
          "gaps", "longest", "conf", "d px", "ms"))


def print_table(cfgs, title):
    print()
    print(title)
    print(HDR)
    print("-" * len(HDR))
    for c in sorted(cfgs, key=lambda c: -(c.row()["hit"])):
        r = c.row()
        print("%-16s %5d %5.1f%% %5.1f%% %5.1f%% %5.1f%% %7.2f %5d %7d %5.2f %5.1f %5.0f"
              % (r["label"], r["n"], r["hit"], r["agree"], r["extra"],
                 r["wrong"], r["stray"], r["gaps"], r["longest"],
                 r["conf"], r["d"], r["ms"]))


# --------------------------------------------------------------------------
# flight discovery
# --------------------------------------------------------------------------
def find_flights(logdir, want, min_seen, exclude=(), only_stamps=()):
    import csv as _csv
    out = []
    for mp4 in sorted(glob.glob(os.path.join(logdir, "rec_*_raw.mp4"))):
        stamp = os.path.basename(mp4)[4:19]
        if only_stamps and not any(t in stamp for t in only_stamps):
            continue
        if any(t in stamp for t in exclude):
            continue
        cpath = os.path.join(logdir, "live_%s.csv" % stamp)
        if not os.path.exists(cpath):
            continue
        rows = list(_csv.DictReader(open(cpath)))
        seen = sum(1 for r in rows
                   if r.get("seen") in ("1", "True", "true"))
        if seen < min_seen:
            continue
        out.append(dict(stamp=stamp, mp4=mp4, csv=cpath, rows=rows, seen=seen))
    out.sort(key=lambda f: f["stamp"])
    return out[-want:] if want else out


def load_frames(mp4, i0, i1, stride, cap_n):
    cap = cv2.VideoCapture(mp4)
    if not cap.isOpened():
        return []
    if i0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    frames, idx = [], i0
    while idx < i1:
        ok, f = cap.read()
        if not ok:
            break
        if (idx - i0) % stride == 0:
            frames.append((idx, f))
            if cap_n and len(frames) >= cap_n:
                break
        idx += 1
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default=None,
                    help="a single rec_*_raw.mp4; omit and use --flights")
    ap.add_argument("--flights", type=int, default=0,
                    help="replay the N most recent recordings that have a log")
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--csv", default=None, help="log for a single --video run")
    ap.add_argument("--from-frame", type=int, default=0)
    ap.add_argument("--to-frame", type=int, default=0, help="0 = end")
    ap.add_argument("--stride", type=int, default=2,
                    help="process every Nth frame (2 halves the runtime; gap "
                         "lengths are then counted in processed frames)")
    ap.add_argument("--max-frames", type=int, default=700,
                    help="cap per flight; 0 = no cap")
    ap.add_argument("--min-seen", type=int, default=50,
                    help="skip recordings whose log never locked on")
    ap.add_argument("--exclude", default="20260906_163710,20260906_163753,"
                                         "20260906_172651,20260906_172732",
                    help="stamps to skip. THESE ARE NOT FLIGHTS -- they are "
                         "runs against clips/synthetic.mp4 from "
                         "make_synthetic.py. Scoring a detector on the mock "
                         "measures the mock. Pass an empty string to include "
                         "them anyway.")
    ap.add_argument("--stamps", default=None,
                    help="comma-separated: use exactly these flights")
    ap.add_argument("--gate", type=float, default=110.0,
                    help="px; a detection farther than this from the reference "
                         "is a stray, not a hit")
    ap.add_argument("--reseed-after", type=int, default=8,
                    help="processed frames of blindness before the track is "
                         "allowed to re-seed anywhere")
    ap.add_argument("--device", default=None)
    ap.add_argument("--coco", default="yolov8n.pt")
    ap.add_argument("--ball", default="ball_yolov8n_soccer.pt")
    ap.add_argument("--only", default=None,
                    help="comma-separated substrings; run only matching configs")
    ap.add_argument("--dump", default=None,
                    help="directory: save frames the live run missed and the "
                         "best ball config found, with the box drawn")
    a = ap.parse_args()

    device = pick_device(a.device)

    cfgs = []
    if os.path.exists(a.coco):
        cfgs += [
            Config("coco  960 c.20", a.coco, 0.20, 960, (SPORTS_BALL,)),
            Config("coco  960 c.08", a.coco, 0.08, 960, (SPORTS_BALL,)),
            Config("coco 1280 c.08", a.coco, 0.08, 1280, (SPORTS_BALL,)),
        ]
    else:
        print("!! %s not found -- skipping the COCO baseline" % a.coco)
    if os.path.exists(a.ball):
        cfgs += [
            Config("ball  640 c.25", a.ball, 0.25, 640),
            Config("ball  960 c.25", a.ball, 0.25, 960),
            Config("ball  960 c.10", a.ball, 0.10, 960),
            Config("ball 1280 c.10", a.ball, 0.10, 1280),
        ]
    else:
        print("!! %s not found -- skipping the fine-tuned ball model" % a.ball)
    if a.only:
        pats = [p.strip() for p in a.only.split(",") if p.strip()]
        cfgs = [c for c in cfgs if any(p in c.label for p in pats)]
    if not cfgs:
        sys.exit("no configs to run")

    if a.flights or a.stamps:
        excl = [t.strip() for t in (a.exclude or "").split(",") if t.strip()]
        only = [t.strip() for t in (a.stamps or "").split(",") if t.strip()]
        flights = find_flights(a.logdir, a.flights, a.min_seen, excl, only)
    elif a.video:
        import csv as _csv
        stamp = os.path.basename(a.video)[4:19]
        cpath = a.csv or os.path.join(os.path.dirname(a.video) or ".",
                                      "live_%s.csv" % stamp)
        rows = list(_csv.DictReader(open(cpath))) if os.path.exists(cpath) else []
        flights = [dict(stamp=stamp, mp4=a.video, csv=cpath, rows=rows,
                        seen=sum(1 for r in rows
                                 if r.get("seen") in ("1", "True", "true")))]
    else:
        sys.exit("give a video or --flights N")
    if not flights:
        sys.exit("no recordings with a matching log in %s" % a.logdir)

    print("device %s   stride %d   gate %.0f px" % (device, a.stride, a.gate))
    print("configs: %s" % ", ".join(c.label for c in cfgs))
    print("flights: %s" % ", ".join(f["stamp"] for f in flights))
    for c in cfgs:
        c.load(device)
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)

    totals = {c.label: Config(c.label, c.weights, c.conf, c.imgsz, c.classes)
              for c in cfgs}

    t_start = time.time()
    for f in flights:
        rows = f["rows"]
        i0 = a.from_frame
        i1 = a.to_frame if a.to_frame > 0 else (len(rows) or 10 ** 9)
        frames = load_frames(f["mp4"], i0, i1, a.stride, a.max_frames)
        if not frames:
            print("\n%s: could not read frames, skipped" % f["stamp"])
            continue

        live = {}
        for idx, _ in frames:
            if idx < len(rows):
                r = rows[idx]
                if r.get("seen") in ("1", "True", "true") and r.get("cx"):
                    live[idx] = (float(r["cx"]), float(r["cy"]))
        base = 100.0 * len(live) / len(frames)
        span = ""
        if rows:
            lo = float(rows[min(frames[0][0], len(rows) - 1)]["t"])
            hi = float(rows[min(frames[-1][0], len(rows) - 1)]["t"])
            span = "  t %.0f-%.0f s" % (lo, hi)
        print("\n=== %s   frames %d..%d, %d processed%s"
              % (f["stamp"], frames[0][0], frames[-1][0], len(frames), span))
        print("    live run on these frames: %d/%d locked  (%.1f%%)  <-- baseline"
              % (len(live), len(frames), base))

        for c in cfgs:
            c.reset_stats()
            c.new_flight()
            t0 = time.time()
            for idx, img in frames:
                hit = c.step(img, live.get(idx), a.gate, a.reseed_after)
                if (a.dump and hit is not None and idx not in live
                        and c.label.startswith("ball  960 c.10")):
                    vis = img.copy()
                    x, y, d = int(hit[0]), int(hit[1]), int(hit[2])
                    cv2.circle(vis, (x, y), max(6, d), (30, 160, 240), 2)
                    cv2.putText(vis, "%s f%d conf %.2f d %d"
                                % (f["stamp"], idx, hit[3], d),
                                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (30, 160, 240), 2)
                    cv2.imwrite(os.path.join(
                        a.dump, "%s_f%05d.jpg" % (f["stamp"], idx)), vis)
            c.finish()
            # fold into the running total
            t = totals[c.label]
            for k in ("n", "hits", "strays", "agree", "agree_of", "wrong",
                      "extra", "extra_of"):
                setattr(t, k, getattr(t, k) + getattr(c, k))
            t.gapruns += c.gapruns
            t.confs += c.confs
            t.ds += c.ds
            t.ms += c.ms
            print("    %-16s %5.1f%% hit  %5.1f%% extra  %.0fs"
                  % (c.label, c.row()["hit"], c.row()["extra"],
                     time.time() - t0))

        print_table(cfgs, "--- %s ---" % f["stamp"])

    print_table(list(totals.values()),
                "=== ALL %d FLIGHTS COMBINED ===" % len(flights))
    print("""
extra% is the one that matters: frames the live run was blind on and this
config was not. agree% and wrong% say whether it can be trusted; stray/f
says what the threshold is costing. A config that wins on hit% while also
leading on stray/f is guessing, not seeing.""")
    print("total wall time %.0f s" % (time.time() - t_start))


if __name__ == "__main__":
    main()
