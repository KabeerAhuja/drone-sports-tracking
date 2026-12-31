# Baseball field and player tracking

Start with the [project overview](../README.md).

| File | Role |
|---|---|
| `drone_video/drone_feed.py` | Live controller video over USB |
| `drone_video/live_pnp.py` | Live field mapping, with `--track` for player positions |
| `labeling/infield_pnp.py`, `pnpl_homography.py`, `conic_homography.py` | Field solvers |
| `labeling/framing.py` | Tells the pilot whether enough of the infield is visible |
| `player_tracking/` | Field-coordinate tracking and re-linking |
| `main_tracker.py`, `pnp_homography.py`, `train_pose.py` | First version, using seven field landmarks |

Trained weights are not included. `docs/BUILD_SPEC.md` is the original plan, and some details changed during the build.
