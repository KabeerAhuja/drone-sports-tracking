# Jersey-number recognition — feasibility report (win_3-10)

**Verdict: NOT legible at this altitude. Numbers cannot be read reliably enough to stitch tracks.**
This is a documented negative result backed by evidence, not a pipeline failure. Number-based
stitching was therefore **not** implemented (task step 5 is gated on "reliably readable", not met).

## What was set up

| Component | Choice | Notes |
|---|---|---|
| Recognizer (primary) | **PARSeq** (`baudm/parseq` via torch.hub, pretrained) | Exact scene-text model at the core of the SoccerNet-winning Koshkina & Elder *jersey-number-pipeline*. Loaded after adding `timm`, `pytorch_lightning`, `nltk`. |
| Recognizer (independent check) | **EasyOCR**, digits-only allowlist | CRAFT detector + CRNN. |

The full Koshkina pipeline (legibility classifier -> pose/torso crop -> PARSeq -> voting) was **not**
installed end-to-end (detectron2 / ViTPose are heavy + brittle on macOS arm64). Its decisive
component — PARSeq on upscaled torso crops — was run directly, which settles feasibility: if the
SoccerNet-winning text model can't read these digits, the wrapper around it won't either.

## The crux: resolution

- Player boxes in this clip: **median height 40 px, width ~20 px** (static drone, H=31 m).
- Jersey band cropped (central width, y1+0.12h .. y1+0.55h): **median 17 px tall x 14 px wide** native
  (p10 11 px, p90 23 px). Crops upscaled **6x Lanczos** before OCR.
- A back number occupies only a fraction of that band -> **single-digit height ~ 6-10 px, strokes 1-2 px**,
  below the ~15-20 px/char floor where scene-text OCR works at all.

## Evidence

**`jersey_crops.jpg`** — montage of upscaled crops for the flagged tracks (1, 2, 9, 18, 23, 67) plus
the two best-scoring tracks (85, 76), each labelled with native px size + PARSeq raw output:conf.
The jersey bands are mostly indistinct dark blobs. The one track where a number is *humanly* visible
(**t76**, a closer/larger player showing "64"/"G4") is the exception that proves the rule: even there
PARSeq reads `'C'` at conf 0.4-0.74.

**Quantified (745 crops across 65 tracks, 12 frames/track):**

- PARSeq per-crop confidence: **median 0.215**, p90 0.63. Valid 0-99 number on only 254/745 crops,
  and only **43/745 (5.8 %)** at conf >= 0.5 — mostly one-off noise.
- **Temporal self-consistency (the killer):** of 11 tracks with >=2 "legible" (conf >= 0.5) PARSeq
  frames, **only 1 had all its legible frames agree** on a number. The recognizer contradicts itself
  frame-to-frame on the *same* player (t18 -> {4, 3, 17}; t24 -> {30, 11, 3}; t7 -> {23, 77}). A real
  number would be stable across a track; this is noise.
- **EasyOCR**: its text *detector* fired on essentially nothing — median/p90 confidence 0.000. It
  cannot even localise a digit region.
- Raw PARSeq outputs on flagged tracks are scene-text hallucinations on jersey texture — letters, not
  digits: t1 -> `C, you, i, D, A, D, S, OF, P, G, B, OF`; t2 -> `O, 45, G, 4, 10, S, S, A, B, e, 9, r`.

## The flagged fragment pairs

Flagged same-split-player pairs: **2<->23, 9<->18, 1<->67**. If numbers worked, each pair would share
a high-confidence number. They do **not**:

| Pair | Track A | Track B | Share a number? |
|---|---|---|---|
| 2 <-> 23 | none legible (noise) | one-off '9' (1/12) | No |
| 9 <-> 18 | none legible (letters + stray 3/1/8) | {4, 3, 17}, inconsistent | No |
| 1 <-> 67 | none legible (all letters) | one-off '4' (1/12) | No |

No pair is matched by number, and no pair produces a stable number within itself. Numbers give
**zero** usable signal for re-ID here.

## Recommendation

Jersey numbers are a dead end at H=31 m with ~40 px players. Keep stitching fragments with signals
that survive at this scale — **jersey/pant colour (team), field-position continuity, motion/velocity**
(existing `isolation.py` + `colors_310.pkl` colour re-link). Using numbers would require flying much
lower (players >=120-150 px, digits >=20 px) or a zoomed/second camera — not achievable by upscaling
this footage.
