#!/usr/bin/env bash
# setup_env.sh -- rebuild the WSL driver environment from pyproject.toml.
#
# The problem this solves: until now the environment WAS the deliverable. Several
# gigabytes of packages had accumulated in the venv, in a deprecated .pylibs
# directory, and in a copy on the Windows side, with no declaration of what was
# actually required. Someone cloning this repo had no way to reproduce it.
#
# Two details that matter on this machine, both learned the hard way:
#
#   * Installing directly into a venv on the WSL filesystem is slow but works;
#     installing into a path reached over \\wsl.localhost is far worse (measured:
#     importing from there took 26 s versus 3.9 s locally). So this installs into
#     a local temp directory first and then copies the result in.
#
#   * The mirror. pypi.org is reachable here but slow; the Tsinghua mirror is
#     used because it is what this machine has been reliable with.
#
# Usage:
#     wsl -e bash deploy/setup_env.sh              # install the driver extra
#     wsl -e bash deploy/setup_env.sh --check      # only report what is missing
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PROJECT=$(cd "$HERE/.." && pwd)
VENV="$PROJECT/myenv"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"
CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

echo "project : $PROJECT"
echo "venv    : $VENV"
echo "mode    : $([ "$CHECK_ONLY" = 1 ] && echo 'check only' || echo 'install')"
echo

# ---- 1. is there a venv at all? -------------------------------------------
if [ ! -x "$PY" ]; then
  if [ "$CHECK_ONLY" = 1 ]; then
    echo "MISSING: no venv at $VENV"
    exit 1
  fi
  echo "creating the venv ..."
  if ! python3 -m venv "$VENV"; then
    echo "FAILED to create the venv."
    echo "Install python3-venv first:  sudo apt install python3-venv"
    exit 1
  fi
  echo "  created"
fi
"$PY" --version | sed 's/^/python : /'

# ---- 2. read the driver extra out of the manifest -------------------------
REQ_FILE=/tmp/go2_driver_requirements.txt
if [ ! -f "$PROJECT/pyproject.toml" ]; then
  echo "FAILED: $PROJECT/pyproject.toml not found"
  exit 1
fi
"$PY" - "$PROJECT/pyproject.toml" "$REQ_FILE" <<'PYEOF'
import sys, tomllib
src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as fh:
    data = tomllib.load(fh)
pkgs = data["project"]["optional-dependencies"]["driver"]
open(dst, "w").write("\n".join(pkgs) + "\n")
print(f"driver extra declares {len(pkgs)} packages")
PYEOF

# ---- 3. what is missing? ---------------------------------------------------
echo
echo "checking which are already installed ..."
MISSING=""
while IFS= read -r spec; do
  [ -z "$spec" ] && continue
  name="${spec%%==*}"
  if "$PY" -c "import importlib.metadata as m; m.version('$name')" >/dev/null 2>&1; then
    ver=$("$PY" -c "import importlib.metadata as m; print(m.version('$name'))" 2>/dev/null)
    printf "  present  %-28s %s\n" "$name" "$ver"
  else
    printf "  MISSING  %-28s\n" "$name"
    MISSING="$MISSING $name"
  fi
done < "$REQ_FILE"

if [ -z "$MISSING" ]; then
  echo
  echo "All declared dependencies are present. Nothing to do."
  exit 0
fi

if [ "$CHECK_ONLY" = 1 ]; then
  echo
  echo "Missing:$MISSING"
  echo "Run without --check to install them."
  exit 1
fi

# ---- 4. install via a local staging directory ------------------------------
# Not `pip install` straight into the venv: on this setup, writing thousands of
# small files across the WSL boundary is the slow part, so the packages are
# fetched into a local temp dir first and copied in afterwards.
STAGE=/tmp/go2_pip_stage
echo
echo "staging into $STAGE (local disk, then copied into the venv) ..."
rm -rf "$STAGE"; mkdir -p "$STAGE"

if ! "$PIP" install --quiet --disable-pip-version-check \
        -i "$MIRROR" --target "$STAGE" -r "$REQ_FILE"; then
  echo "FAILED: pip could not fetch the dependencies."
  echo "If the mirror is unreachable, retry with -i https://pypi.org/simple"
  exit 1
fi
echo "  fetched"

SP="$VENV/lib/python$( "$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' )/site-packages"
echo "copying into $SP ..."
mkdir -p "$SP"
cp -r "$STAGE"/. "$SP"/ 2>/dev/null
echo "  copied"

# ---- 5. verify -------------------------------------------------------------
echo
echo "verifying ..."
fail=0
while IFS= read -r spec; do
  [ -z "$spec" ] && continue
  name="${spec%%==*}"
  if "$PY" -c "import importlib.metadata as m; m.version('$name')" >/dev/null 2>&1; then
    printf "  ok      %s\n" "$name"
  else
    printf "  FAILED  %s\n" "$name"
    fail=1
  fi
done < "$REQ_FILE"

echo
if [ "$fail" -eq 0 ]; then
  echo "Done. Next:"
  echo "  wsl -e bash deploy/go2_driver_start.sh"
  echo "  wsl -e bash deploy/selftest_wsl.sh"
else
  echo "Some packages still missing -- see above."
  exit 1
fi
