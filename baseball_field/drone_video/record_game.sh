#!/bin/bash
# record_game.sh — crash-safe RAW drone recording to the Mac (no SD card needed).
# Streams the RC Pro screen (DJI live video) over USB as H.264 straight to disk via scrcpy.
# MKV is written continuously + is recoverable even if the process is hard-killed.
# Stop with Ctrl+C (or close the window) — the file is already on disk.
set -u
cd "$(dirname "$0")/.."                       # project root
OUT="drone_video/raw/game_$(date +%Y%m%d_%H%M%S).mkv"

echo "=================================================="
echo " RAW GAME RECORDING"
echo " saving to : $OUT"
echo " free disk : $(df -h . | awk 'NR==2{print $4}') (a 3-hr game is ~20 GB)"
echo " stop with : Ctrl+C  (file is saved continuously)"
echo "=================================================="

# caffeinate -i : keep the Mac awake for the whole game
# --no-control  : read-only, scrcpy can NEVER move the drone (you fly on the RC as normal)
# -b 16M        : 16 Mbps (crisp enough to see small players)  --max-fps=30 : lean + plenty for tracking
caffeinate -i scrcpy \
  --no-control --no-audio \
  -b 16M --max-fps=30 -m 1920 \
  --record-format=mkv --record="$OUT"

echo ""
echo "=================================================="
if [ -f "$OUT" ]; then
  echo " SAVED: $OUT  ($(ls -lh "$OUT" | awk '{print $5}'))"
  ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,width,height,r_frame_rate \
    -of default=noprint_wrappers=1 "$OUT" 2>/dev/null
else
  echo " WARNING: no file written — check that 'adb devices' lists the RC Pro."
fi
echo "=================================================="
