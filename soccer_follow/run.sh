#!/usr/bin/env bash
# Run any ballfollow command and keep a copy of everything it printed.
#
#   ./run.sh check_link.py --discover
#   ./run.sh calibrate.py --host 192.168.x.x --live
#   ./run.sh live.py --discover --live
#
# Everything printed also lands in logs/console_*.txt, so a field session can be
# reviewed afterwards.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
STAMP=$(date +%Y%m%d_%H%M%S)
NAME=$(basename "${1:-run}" .py)
OUT="logs/console_${NAME}_${STAMP}.txt"
echo "logging console output to $OUT"
{
  echo "=== $(date)  cmd: python3 -u $*"
  # -u is not optional here. Piping into tee makes stdout a pipe, and Python
  # then block-buffers it: a live tool like status.py --watch prints nothing
  # at all until several KB accumulate, which looks exactly like a hang.
  # (Same trap as grep needing --line-buffered.)
  python3 -u "$@"
  echo "=== exit code $?"
} 2>&1 | tee "$OUT"
