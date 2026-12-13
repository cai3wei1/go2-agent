#!/usr/bin/env bash
# selftest_wsl.sh -- guardrail for the refactor: did the change break anything?
#
# Run BEFORE and AFTER each structural change; the two reports are diffed. A
# refactor that tidies the tree and breaks the system is a regression.
#
# Design note: the Python checks write to /tmp/selftest_checks.json rather than
# stdout, because importing our packages mutes stdout on purpose (see
# logging_setup). Reading a file also means this harness is immune to however the
# caller happens to capture output.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PROJECT=$(cd "$HERE/.." && pwd)
cd "$PROJECT" || exit 1

# Which interpreter? A fresh checkout has no venv until setup_env.sh runs, and a
# check that fails because the environment has not been created yet tells the
# reader nothing about the code. Accept an explicit override, then the venv, then
# whatever python3 is on PATH, and say which was used.
PY="${GO2_PY:-$PROJECT/myenv/bin/python}"
if [ ! -x "$PY" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PY=$(command -v python3)
    echo "  [note] no venv at $PROJECT/myenv; using $PY" >&2
  else
    echo "  [FAIL] no usable python interpreter" >&2
    exit 1
  fi
fi
OUT=${1:-/tmp/selftest_wsl.txt}
: > "$OUT"

pass=0
fail=0
ok()   { echo "  [ok]   $1"; pass=$((pass+1)); }
bad()  { echo "  [FAIL] $1"; fail=$((fail+1)); }
note() { echo "         $1"; }

{
  echo "=== WSL self-test $(date +%H:%M:%S)   project=$PROJECT ==="

  echo
  echo "--- 1. required directories ---"
  for d in go2_agent apps web deploy; do
    [ -d "$d" ] && ok "$d/" || bad "$d/ missing"
  done
  if [ -e ".pylibs" ]; then
    note ".pylibs still present ($(du -sh .pylibs 2>/dev/null | cut -f1)) -- deprecated"
  else
    ok ".pylibs removed"
  fi

  echo
  echo "--- 2. venv ---"
  # A clean checkout has no venv until setup_env.sh runs. That is a setup step,
  # not a defect, so it is reported rather than failed -- unless there is no
  # interpreter at all, which IS a defect.
  [ -x "$PY" ] && ok "interpreter: $PY" || bad "no usable interpreter"
  if [ "$PY" = "$PROJECT/myenv/bin/python" ]; then
    ok "venv present"
  else
    note "no venv in this tree; run deploy/setup_env.sh to create one"
  fi
  # Read the requirement list from pyproject.toml instead of hardcoding it.
  # The hardcoded list used to contain ultralytics and torch, which the driver
  # has never needed -- so a correct environment failed the check, and the list
  # could drift from the manifest without anyone noticing.
  deps=$("$PY" -c "
import sys
try:
    import tomllib
    with open('pyproject.toml', 'rb') as fh:
        data = tomllib.load(fh)
    print(' '.join(data['project']['optional-dependencies']['driver']))
except Exception:
    pass
" 2>/dev/null)
  if [ -z "$deps" ]; then
    bad "could not read the driver extra from pyproject.toml"
  else
    for spec in $deps; do
      dist="${spec%%==*}"
      case "$dist" in
        python-dotenv) mod=dotenv ;;
        opencv-python) mod=cv2 ;;
        pillow)        mod=PIL ;;
        *)             mod=$(echo "$dist" | tr '-' '_') ;;
      esac
      "$PY" -c "import $mod" 2>/dev/null && ok "import $dist" || bad "import $dist"
    done
  fi

  echo
  echo "--- 3. our packages and calibration ---"
  rm -f /tmp/selftest_checks.json
  "$PY" "$HERE/selftest_checks.py" >/dev/null 2>&1
  if [ ! -f /tmp/selftest_checks.json ]; then
    bad "selftest_checks.py wrote no result file"
  else
    cat /tmp/selftest_checks.json | sed 's/^/         /'
    get() { "$PY" -c "
import json,sys
d=json.load(open('/tmp/selftest_checks.json'))
v=d.get('$1')
print('' if v is None else v)" 2>/dev/null; }
    # A floor, not an exact number. The old assertion was "== 29" and broke the
    # moment a legitimate action was added, which teaches you to ignore the
    # guardrail rather than to trust it.
    ac=$(get actions_count)
    if [ -n "$ac" ] && [ "$ac" -ge 29 ] 2>/dev/null; then
      ok "actions registered: $ac (floor 29)"
    else
      bad "actions: ${ac:-none} -- expected at least 29"
    fi
    [ "$(get distance_factor)" = "1.15" ] && ok "distance factor 1.15" || bad "distance factor: $(get distance_factor)"
    [ "$(get angle_factor)" = "1.16" ] && ok "angle factor 1.16" || bad "angle factor: $(get angle_factor)"
    [ "$(get seconds_for_1m_at_0.3)" = "3.8333" ] && ok "1 m @ 0.3 m/s = 3.8333 s (calibrated)" \
      || bad "seconds_for: $(get seconds_for_1m_at_0.3)"
    [ "$(get body_diagonal)" = "0.405" ] && ok "body diagonal 0.405 m" || bad "diagonal: $(get body_diagonal)"
    for k in go2_core_ok lidar_ok media_ok telemetry_ok vision_ok; do
      [ "$(get $k)" = "1" ] && ok "import ${k%_ok}" || bad "import ${k%_ok}"
    done
  fi

  echo
  echo "--- 4. compile our code ---"
  "$PY" -m compileall -q go2_agent apps >/dev/null 2>&1 \
    && ok "compileall clean" || bad "compileall errors"

  echo
  echo "--- 5. driver live ---"
  if curl -sS -m 8 "http://127.0.0.1:8800/health" >/dev/null 2>&1; then
    ok "driver /health"
    curl -sS -m 8 "http://127.0.0.1:8800/status" 2>/dev/null | "$PY" -c "
import json,sys
try:
    d=json.load(sys.stdin); t=d.get('telemetry') or {}
    print('         link        :', (d.get('link') or {}).get('state'))
    print('         battery     :', t.get('battery'), '%')
    print('         motor max   :', t.get('motor_temperature_max'), 'C')
    print('         unavailable :', list((d.get('unavailable') or {}).keys()))
except Exception as e:
    print('         status parse failed:', e)
" 2>/dev/null
    curl -sS -m 8 "http://127.0.0.1:8800/lidar/status" 2>/dev/null | "$PY" -c "
import json,sys
try:
    d=json.load(sys.stdin)
    print('         lidar       :', d.get('frames'), 'frames,', (d.get('decoder') or {}).get('failures'), 'failures')
except Exception as e:
    print('         lidar parse failed:', e)
" 2>/dev/null
  else
    bad "driver not reachable"
  fi

  echo
  echo "--- 6. Windows-side paths ---"
  for p in /mnt/c/Users/Student/go2_pylibs /mnt/c/Users/Student/go2_web \
           /mnt/c/Users/Student/go2_models/yolo11s.pt; do
    [ -e "$p" ] && ok "$(basename $p)" || bad "$p missing"
  done

  echo
  echo "=== RESULT: $pass ok, $fail fail ==="
} >> "$OUT" 2>&1

cat "$OUT"
exit $([ "$fail" -eq 0 ] && echo 0 || echo 1)
