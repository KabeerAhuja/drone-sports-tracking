#!/usr/bin/env bash
# Start MediaMTX on this laptop so the phone has somewhere to publish video.
#
# The phone will NOT start streaming until something connects to its telemetry
# port (8081). live.py does that. So: run this first, leave it running, then
# run live.py in another terminal.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v mediamtx >/dev/null 2>&1; then
  echo "mediamtx not found. Install it with:"
  echo "    brew install mediamtx"
  exit 1
fi

IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || echo "?")
echo "MediaMTX starting."
echo "  this laptop : $IP"
echo "  WHIP in     : http://$IP:8889/<drone_name>/whip   (the phone finds this itself)"
echo "  RTSP out    : rtsp://127.0.0.1:8554/<drone_name>  (what live.py reads)"
echo "  paths       : curl http://127.0.0.1:9997/v3/paths/list"
echo
exec mediamtx mediamtx.yml
