#!/usr/bin/env bash
# go2_driver_start.sh -- start the robot driver inside WSL.
#
# Called by start_all.ps1 in the project root. Kept as a separate file so no
# quoting or encoding has to survive the Windows -> WSL boundary.
#
# What it does:
#   1. refuse to start if the WSL venv or the driver script is missing
#   2. refuse to start if the robot is not reachable (better than a silent
#      retry loop that looks like a hang)
#   3. stop any previous driver instance
#   4. start it with nohup so it survives this shell
#   5. wait, then verify /health
set -u

PROJECT=$(cd "$(dirname "$0")/.." && pwd)
PY="$PROJECT/myenv/bin/python"
DRIVER="$PROJECT/apps/driver/robot_driver.py"
PORT=8800
LOG=/tmp/robot_driver.log
ROBOT_IP=192.168.12.1

echo "[driver] project : $PROJECT"

# ---- 1. files present ------------------------------------------------------
if [ ! -x "$PY" ]; then
  echo "[driver] ERROR: python venv not found at $PY"
  echo "[driver]        create it, or check the WSL distro name"
  exit 2
fi
if [ ! -f "$DRIVER" ]; then
  echo "[driver] ERROR: driver not found at $DRIVER"
  exit 2
fi

# ---- 2. robot reachable ----------------------------------------------------
echo "[driver] pinging the robot at $ROBOT_IP ..."
if ! timeout 5 ping -c 2 "$ROBOT_IP" >/dev/null 2>&1; then
  echo "[driver] ERROR: robot $ROBOT_IP is not reachable."
  echo "[driver]        Connect this PC to the Go2 wifi access point first"
  echo "[driver]        (the SSID on this robot is 47243), then run this again."
  exit 3
fi
echo "[driver] robot reachable"

# ---- 3. stop the previous instance ----------------------------------------
if pgrep -f "apps/driver/robot_driver.py" >/dev/null 2>&1; then
  echo "[driver] stopping the previous instance ..."
  pkill -f "apps/driver/robot_driver.py" 2>/dev/null
  # The robot keeps a stale peer registered for a while after a hard kill, so
  # give it a moment to release the WebRTC session before reconnecting.
  sleep 5
fi

# ---- 4. start --------------------------------------------------------------
echo "[driver] starting on port $PORT (log: $LOG)"
: > "$LOG"
cd "$PROJECT" || exit 2
nohup "$PY" -u apps/driver/robot_driver.py --port "$PORT" --fps 5 >> "$LOG" 2>&1 &
echo "[driver] pid=$!"

# ---- 5. verify -------------------------------------------------------------
# The first connect can take a while: ICE + DTLS + validation, and the robot
# refuses a new session while it still remembers the old peer.
for i in $(seq 1 30); do
  sleep 2
  if curl -sS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    health=$(curl -sS -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null)
    echo "[driver] /health (after $((i * 2))s): $health"
    case "$health" in
      *'"link":"connected"'*)
        echo "[driver] READY"
        exit 0
        ;;
    esac
  else
    echo "[driver] waiting for the port to open ... (${i})"
  fi
done

echo "[driver] WARNING: the port responds but the robot is not connected yet."
echo "[driver]          Last log lines:"
tail -n 20 "$LOG" 2>/dev/null | sed 's/^/[driver]   /'
exit 4
