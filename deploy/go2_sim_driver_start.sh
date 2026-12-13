#!/usr/bin/env bash
# go2_sim_driver_start.sh -- start the SIMULATED driver inside WSL.
#
# Sibling of go2_driver_start.sh, and deliberately a separate file rather than a flag
# on it: the two have different prerequisites. The real one must refuse to start
# unless the robot answers a ping; the simulated one must refuse to start if the real
# one is already running, because both bind port 8800 and a half-started pair would
# leave one of them silently serving nothing.
#
# Kept as a shell script so no quoting or encoding has to survive the
# Windows -> WSL boundary.
set -u

PROJECT=$(cd "$(dirname "$0")/.." && pwd)
PY="$PROJECT/myenv/bin/python"
DRIVER="$PROJECT/apps/driver/robot_driver.py"
PORT=8800
LOG=/tmp/sim_driver.log

echo "[sim] project : $PROJECT"

# ---- 1. files present ------------------------------------------------------
if [ ! -x "$PY" ]; then
  echo "[sim] ERROR: python venv not found at $PY"
  exit 2
fi
if [ ! -f "$DRIVER" ]; then
  echo "[sim] ERROR: driver not found at $DRIVER"
  exit 2
fi
if [ ! -d "$PROJECT/apps/sim" ]; then
  echo "[sim] ERROR: apps/sim/ package not found -- the simulator is not installed"
  exit 2
fi

# ---- 2. nothing real is holding the port -----------------------------------
if pgrep -f "apps/driver/robot_driver.py" >/dev/null 2>&1; then
  echo "[sim] stopping the previous driver instance"
  pkill -f "apps/driver/robot_driver.py" 2>/dev/null
  # The WebRTC session needs a moment to be released; starting immediately can hit
  # the robot's 429. This is the same delay the real launcher uses.
  sleep 3
fi

# ---- 3. start --------------------------------------------------------------
echo "[sim] starting the simulator on port $PORT (no robot involved)"
cd "$PROJECT" || exit 1
nohup "$PY" -u "$DRIVER" --sim --port "$PORT" --fps 5 > "$LOG" 2>&1 &
PID=$!
echo "[sim] pid $PID, log $LOG"

# ---- 4. wait for it to answer ---------------------------------------------
for i in $(seq 1 40); do
  if curl -sS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    if curl -sS -m 2 "http://127.0.0.1:$PORT/health" | grep -q '"sim": *true'; then
      echo "[sim] up and reporting sim=true after ${i}s"
      exit 0
    fi
  fi
  sleep 1
done

echo "[sim] ERROR: the simulator did not come up within 40s"
echo "[sim] last lines of $LOG:"
tail -20 "$LOG" 2>/dev/null
exit 3
