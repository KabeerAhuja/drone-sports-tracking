# Soccer ball follow

Start with the [project overview](../README.md).

| Task | Command |
|---|---|
| Fly the simulated mission | `python sim_mission.py` |
| Test tracking on a made-up clip | `python make_synthetic.py && python track.py clips/synthetic.mp4 --method color` |
| Check the phone link | `python check_link.py --discover` |
| Watch live video without sending commands | `python live.py --discover` |
| Send commands to the drone | `python live.py --discover --live` |

| File | Role |
|---|---|
| `config.py` | Every tunable number, with the flight that set it |
| `yolo_detector.py`, `detector.py`, `trackers.py` | Ball detection |
| `controller.py`, `geometry.py` | Turns pixels into velocity commands |
| `mission.py` | Climb, search, acquire, follow |
| `bridge.py`, `stream.py` | Commands, telemetry and video |
| `calibrate.py`, `latency_probe.py`, `tune_report.py` | Measurement and tuning |

Setup guides: [connecting the drone](docs/BRIDGE_SETUP.md), [field testing](docs/FIELD_TEST.md), [offline walkthrough](docs/OFFLINE_WALKTHROUGH.md). The guides were written early on, so where a number differs, `config.py` is current.
