#!/usr/bin/env bash
# one_action.sh -- run exactly ONE action on the robot, with a rate-limit-safe
# pause afterwards. Usage:  bash one_action.sh <action> [K=V ...]
set -u
ACTION=${1:?usage: one_action.sh <action> [K=V ...]}
shift || true
cd "$(dirname "$0")/.." || exit 1

echo "=== 执行动作: $ACTION  参数: $* ==="
timeout 180 ./myenv/bin/python -u do_action.py "$ACTION" "$@"
rc=$?
echo "=== 退出码: $rc ==="

# The dog rate-limits its signalling port (HTTP 429) if connections come too
# fast, so leave a gap before the next run.
echo "=== 冷却 15 秒（避免触发狗的信令限流 429）==="
sleep 15
echo "=== 可以执行下一个动作了 ==="
