#!/usr/bin/env python3
"""Run this first. It tells you exactly what is and isn't working."""
import os, sys, platform

ok = True
def chk(label, fn):
    global ok
    try:
        msg = fn()
        print(f"  OK    {label}" + (f"  ({msg})" if msg else ""))
    except Exception as e:
        ok = False
        print(f"  FAIL  {label}\n        {type(e).__name__}: {e}")

print(f"\nPython {sys.version.split()[0]} on {platform.machine()}\n")

if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1":
    print("  WARN  PYTORCH_ENABLE_MPS_FALLBACK is not set to 1.")
    print("        SAM 2 will crash on Apple Silicon without it. Run:")
    print("        export PYTORCH_ENABLE_MPS_FALLBACK=1\n")

def _np():
    import numpy; return numpy.__version__
def _cv():
    import cv2;   return cv2.__version__
def _torch():
    import torch; return torch.__version__
def _mps():
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS not available - you'll fall back to CPU and it will be slow")
    x = torch.randn(64, 64, device="mps") @ torch.randn(64, 64, device="mps")
    return f"matmul on mps ok, {x.shape}"
def _sam2():
    from sam2.build_sam import build_sam2_video_predictor  # noqa
    import sam2, os
    return os.path.dirname(sam2.__file__)
def _ckpt():
    import glob
    hits = glob.glob("**/sam2.1_hiera_tiny.pt", recursive=True) + \
           glob.glob(os.path.expanduser("~/**/sam2.1_hiera_tiny.pt"), recursive=True)
    if not hits:
        raise FileNotFoundError("sam2.1_hiera_tiny.pt not found - run download_ckpts.sh")
    return hits[0]

chk("numpy",        _np)
chk("opencv",       _cv)
chk("torch",        _torch)
chk("Metal (MPS)",  _mps)
chk("sam2 package", _sam2)
chk("tiny checkpoint", _ckpt)

print("\n" + ("All good. Next: python make_synthetic.py" if ok else
              "Fix the FAILs above before going further.") + "\n")
sys.exit(0 if ok else 1)
