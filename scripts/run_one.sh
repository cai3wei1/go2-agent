#!/usr/bin/env bash
# run_one.sh -- run exactly one action, log to /tmp, print a readable result.
# Usage: bash run_one.sh <action> [K=V ...]
set -u
ACTION=${1:?usage: run_one.sh <action> [K=V ...]}
shift || true
cd "$(dirname "$0")/.." || exit 1
LOG=/tmp/one_${ACTION}.log

echo "=== 动作: $ACTION   参数: $* ==="
timeout 180 ./myenv/bin/python -u do_action.py "$ACTION" "$@" > "$LOG" 2>&1
rc=$?

echo "=== 结果（已过滤库的刷屏）==="
tr -d '\r' < "$LOG" \
  | grep -vE "Received message|message sent|CandidatePair|Heartbeat|Track received|Network status|Creating offer|connected$" \
  | tail -20

echo "=== 退出码: $rc ==="
echo "=== 完整日志: $LOG ==="
