#!/usr/bin/env python3
"""Which video codecs work here? Run this if anything says 'cannot open'
or a clip comes out empty."""
import sys, cv2, vidio
print(f"python {sys.version.split()[0]}")
print(f"opencv {cv2.__version__}\n")
ok = vidio.probe_codecs()
if not ok:
    print("\nNothing works. Try:")
    print("  pip uninstall -y opencv-python opencv-python-headless")
    print("  pip install 'opencv-python==4.10.0.84'")
    sys.exit(1)
print(f"\nusing {ok[0][0]}{ok[0][1]} for anything this project writes.")
if sys.version_info < (3, 10):
    print(f"\n!! Python {sys.version_info.major}.{sys.version_info.minor} detected. "
          "SAM 2 requires 3.10 or newer.")
    print("   The colour tracker works fine on 3.9, but you need a 3.11 env")
    print("   before you can run SAM 2. See README, 'Python version'.")
