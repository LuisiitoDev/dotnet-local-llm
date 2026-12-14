#!/bin/bash
# Double-click in Finder: starts the detector (no OpenCV window) and opens the page.
# To stop it: the "Stop" button on the page, or close this Terminal window.
cd "$(dirname "$0")" || exit 1
URL="http://localhost:8000/"
if [ ! -x .venv/bin/python ]; then
  echo "Cannot find .venv in $(pwd). Create the Python environment first (see README)."
  read -r -p "Press Enter to close." _
  exit 1
fi
.venv/bin/python detector_ane.py &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT HUP INT TERM
echo "Loading models and camera…"
for _ in $(seq 1 120); do
  if curl -s -o /dev/null "$URL"; then open "$URL"; break; fi
  kill -0 $PID 2>/dev/null || break
  sleep 1
done
wait $PID
echo "Detector closed. You can close this window."
