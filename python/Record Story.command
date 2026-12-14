#!/bin/bash
# Double-click in Finder: records a 30-second vertical video of the live demo for a
# WhatsApp story and saves it on the Desktop.
#  1. starts the detector if it is not running (and stops it again at the end)
#  2. opens the page in a tall, separate Chrome window (story layout)
#  3. 3-second countdown, then records that window for 30 s while you draw
#  4. converts it to a 1080x1920 H.264 MP4 on the Desktop and shows it in Finder
cd "$(dirname "$0")" || exit 1
URL="http://localhost:8000/"
SECONDS_TO_RECORD=30
TITLE_BAR=32  # points of the Chrome window title bar left out of the recording
CHROME_PROFILE="${TMPDIR:-/tmp/}edge-ai-story-chrome"
MOV="${TMPDIR:-/tmp/}edge-ai-story.mov"
OUT="$HOME/Desktop/edge-ai-story-$(date +%Y%m%d-%H%M%S).mp4"
LOG="${TMPDIR:-/tmp/}edge-ai-detector.log"
STARTED_DETECTOR=""

fail() {
  echo
  echo "ERROR: $1"
  read -r -p "Press Enter to close this window." _
  exit 1
}

cleanup() {
  pkill -f "user-data-dir=$CHROME_PROFILE" 2>/dev/null
  if [ -n "$STARTED_DETECTOR" ]; then
    curl -s -o /dev/null -m 3 -X POST -H 'Content-Type: application/json' \
      -d '{"accion":"detener"}' "${URL}control"
  fi
}
trap cleanup EXIT

[ -x .venv/bin/python ] || fail "cannot find .venv in $(pwd). Create the Python environment first (see README)."
[ -d "/Applications/Google Chrome.app" ] || fail "this needs Google Chrome in /Applications."

# 1. Detector
if ! curl -s -o /dev/null -m 2 "$URL"; then
  echo "Starting the detector (log: $LOG)…"
  .venv/bin/python -u detector_ane.py > "$LOG" 2>&1 &
  STARTED_DETECTOR=$!
  for _ in $(seq 1 120); do
    curl -s -o /dev/null -m 2 "$URL" && break
    kill -0 "$STARTED_DETECTOR" 2>/dev/null || fail "the detector did not start. Last lines of the log:
$(tail -5 "$LOG")"
    sleep 1
  done
fi

# 2. Tall window (9:16 content) on the right side of the main screen
read -r SW SH < <(system_profiler SPDisplaysDataType | awk '/UI Looks like/ {print $4, $6; exit}')
SW=${SW:-1920}; SH=${SH:-1080}
HC=$(( SH - 200 ))              # recorded height: leaves room for the menu bar and the Dock
W=$(( HC * 9 / 16 ))
X=$(( SW - W - 40 )); Y=60
open -na "Google Chrome" --args --user-data-dir="$CHROME_PROFILE" --no-first-run \
  --no-default-browser-check --app="${URL}?story" \
  --window-size="$W,$(( HC + TITLE_BAR ))" --window-position="$X,$Y"
echo "Opening the story window…"
sleep 5

# 3. Countdown and recording
echo
echo "Get ready: raise only your index finger and draw a shape."
for n in 3 2 1; do echo "  $n…"; afplay /System/Library/Sounds/Tink.aiff 2>/dev/null & sleep 1; done
echo "RECORDING for $SECONDS_TO_RECORD seconds. Draw now!"
rm -f "$MOV"
screencapture -x -v -V"$SECONDS_TO_RECORD" -R"$X,$(( Y + TITLE_BAR )),$W,$HC" "$MOV"
afplay /System/Library/Sounds/Glass.aiff 2>/dev/null &
if [ ! -s "$MOV" ]; then
  fail "nothing was recorded. macOS probably needs permission: open System Settings >
Privacy & Security > Screen & System Audio Recording, turn on Terminal, then run this again."
fi

# 4. Convert for WhatsApp
echo "Converting for WhatsApp…"
.venv/bin/python story_video.py "$MOV" "$OUT" --segundos "$SECONDS_TO_RECORD" || fail "the conversion failed."
rm -f "$MOV"
open -R "$OUT"
echo
echo "Done: $OUT"
echo "Send it to your phone (AirDrop, or WhatsApp 'Message yourself') and post it to your Status."
read -r -p "Press Enter to close this window." _
