"""Safety-relevant behaviour, checked without a drone."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_simulated_mission_finds_and_follows_the_ball():
    out = subprocess.run([sys.executable, "sim_mission.py"], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr
    assert "ASCEND -> SEARCH -> RAIL" in out.stdout
    assert "fell back to searching: 0" in out.stdout


def test_synthetic_clip_is_tracked_through_occlusion(tmp_path):
    os.makedirs(os.path.join(ROOT, "clips"), exist_ok=True)
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert run("make_synthetic.py").returncode == 0
    out = run("track.py", "clips/synthetic.mp4", "--method", "color")
    assert out.returncode == 0, out.stderr
    share = float(out.stdout.split("frames tracked")[1].split("%")[0].strip(" ("))
    assert share > 85
