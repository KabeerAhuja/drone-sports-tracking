"""Video writing that actually checks whether it worked."""
import contextlib
import os
import cv2


@contextlib.contextmanager
def _quiet():
    """OpenCV shouts through stderr when a codec is missing. We are probing on
    purpose, so a failed attempt is information, not an error worth printing."""
    prev = None
    try:
        from cv2.utils import logging as cvlog
        prev = cvlog.getLogLevel()
        cvlog.setLogLevel(cvlog.LOG_LEVEL_SILENT)
    except Exception:
        pass
    fd = None
    try:
        fd = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
        yield
    finally:
        if fd is not None:
            os.dup2(fd, 2)
            os.close(fd)
        if prev is not None:
            try:
                from cv2.utils import logging as cvlog
                cvlog.setLogLevel(prev)
            except Exception:
                pass

CODECS = [("avc1", ".mp4"), ("mp4v", ".mp4"), ("MJPG", ".avi"), ("XVID", ".avi")]


def probe_codecs(size=(320, 240), fps=30.0, verbose=True):
    import numpy as np
    ok = []
    for fourcc, ext in CODECS:
        p = f".codec_probe_{fourcc}{ext}"
        try:
            with _quiet():
                w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*fourcc), fps, size)
            if w.isOpened():
                for _ in range(5):
                    w.write(np.zeros((size[1], size[0], 3), np.uint8))
                w.release()
                c = cv2.VideoCapture(p)
                good = c.isOpened() and c.read()[0]
                c.release()
                if good:
                    ok.append((fourcc, ext))
            else:
                w.release()
        except Exception:
            pass
        finally:
            if os.path.exists(p):
                os.remove(p)
    if verbose:
        print("working codecs:", ", ".join(f"{c}{e}" for c, e in ok) or "NONE")
    return ok


class Writer:
    def __init__(self, path, fps, size):
        base, _ = os.path.splitext(path)
        self.path = None
        for fourcc, ext in CODECS:
            cand = base + ext
            with _quiet():
                w = cv2.VideoWriter(cand, cv2.VideoWriter_fourcc(*fourcc), fps, size)
            if w.isOpened():
                self.w, self.path, self.fourcc = w, cand, fourcc
                return
            w.release()
        raise RuntimeError("no working video codec found. run: python check_video.py")

    def write(self, frame):
        self.w.write(frame)

    def release(self):
        self.w.release()
        c = cv2.VideoCapture(self.path)
        good = c.isOpened() and c.read()[0]
        c.release()
        if not good:
            raise RuntimeError(
                f"wrote {self.path} with '{self.fourcc}' but it reads back empty.\n"
                f"run: python check_video.py")
        return self.path


def open_clip(path):
    if not os.path.exists(path):
        base, _ = os.path.splitext(path)
        for _, ext in CODECS:
            if os.path.exists(base + ext):
                path = base + ext
                break
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}\n"
                         f"  does it exist?  ls -la {os.path.dirname(path) or '.'}\n"
                         f"  codecs ok?      python check_video.py")
    return cap, (cap.get(cv2.CAP_PROP_FPS) or 30.0), path
