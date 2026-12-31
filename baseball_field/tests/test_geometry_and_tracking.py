"""Runs without a drone, video or model weights."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "player_tracking")]

import pnpl_homography as pnpl  # noqa: E402
from field import Field, WORLD  # noqa: E402
from track import FeetTracker  # noqa: E402


def test_field_corners_map_to_a_90_foot_diamond():
    f = Field()
    for name, pixel in f.corners.items():
        assert np.allclose(f.img2field(*pixel), WORLD[name], atol=0.01)
    assert abs(f.dist_ft(f.corners["HOME"], f.corners["1B"]) - 90) < 0.01


def test_points_and_lines_recover_a_known_camera():
    true = np.array([[2.0, 0.3, 400], [0.1, 1.5, 200], [3e-4, 8e-4, 1]])
    world = np.array([[0, 0], [-1, 46.0], [1, 46.0]], float)
    project = lambda x, y: (true @ [x, y, 1])[:2] / (true @ [x, y, 1])[2]
    image = np.array([project(x, y) for x, y in world])
    lines = [np.linalg.inv(true).T @ line for line in pnpl.WLD_LINES]
    H = pnpl.solve_H(image, world, lines, pnpl.WLD_LINES)
    assert pnpl.reproj_err(H, image, world) < 0.1


def test_tracker_keeps_two_separate_runners_apart():
    tracker = FeetTracker(fps=25)
    for frame in range(100):
        t = frame / 25
        tracker.step(frame, [
            {"frame": frame, "field": (20 * t, 10.0), "conf": 0.9},
            {"frame": frame, "field": (-15 * t, 60.0), "conf": 0.9},
        ])
    tracks = tracker.finish()
    assert len(tracks) == 2
    assert all(t.hits == 100 for t in tracks)


def test_tracker_carries_a_player_through_a_short_gap():
    tracker = FeetTracker(fps=25)
    for frame in range(60):
        hidden = 25 <= frame < 35
        tracker.step(frame, [] if hidden else [{"frame": frame, "field": (0.5 * frame, 30.0), "conf": 0.9}])
    assert len(tracker.finish()) == 1
