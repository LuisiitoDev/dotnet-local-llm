#!/bin/bash
# Double-click in Finder: starts the detector (no OpenCV window) and opens the page.
# To stop it: the "Stop" button on the page, or close this Terminal window.
# Everything the detector prints is also saved to the log file shown below.
cd "$(dirname "$0")" || exit 1
URL="http://localhost:8000/"
LOG="${TMPDIR:-/tmp/}edge-ai-detector.log"

fail() {
  echo
  echo "ERROR: $1"
  echo "Full log: $LOG"
  read -r -p "Press Enter to close this window." _
  exit 1
}

if [ ! -x .venv/bin/python ]; then
  fail "cannot find .venv in $(pwd). Create the Python environment first (see README)."
fi
if curl -s -o /dev/null -m 2 "$URL"; then
  echo "The detector is already running; opening $URL"
  open "$URL"
  exit 0
fi

echo "Log: $LOG"
echo "Loading models and camera…"
.venv/bin/python -u detector_ane.py > >(tee "$LOG") 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT HUP INT TERM

for _ in $(seq 1 120); do
  if curl -s -o /dev/null -m 2 "$URL"; then
    open "$URL"
    break
  fi
  kill -0 $PID 2>/dev/null || break
  sleep 1
done

wait $PID
CODE=$?
trap - EXIT
if [ $CODE -ne 0 ]; then
  fail "the detector stopped with exit code $CODE (see the messages above)."
fi
echo "Detector closed. You can close this window."
