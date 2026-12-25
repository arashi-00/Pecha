#!/usr/bin/env bash
# Pecha one-command launcher (any glibc Linux distribution).
#
# First run creates .venv in this directory via setup-env.sh (finds a
# Python >= 3.11, installs system Qt libraries where possible, installs
# Pecha); later runs start instantly. Usage:
#
#   ./launch-pecha.sh                     # open Pecha
#   ./launch-pecha.sh /path/to/Project.pechaproj
#   ./launch-pecha.sh --splash-ms=0       # skip the splash wait
#
# Set PECHA_NO_INSTALL=1 to skip environment creation and use the system
# Python with PYTHONPATH=src instead.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PECHA_VENV_DIR:-$SCRIPT_DIR/.venv}"

if [ "${PECHA_NO_INSTALL:-0}" != "1" ]; then
    if [ ! -x "$VENV_DIR/bin/pecha" ]; then
        bash "$SCRIPT_DIR/setup-env.sh" || exit 1
    fi
    exec "$VENV_DIR/bin/pecha" "$@"
fi

# No-install fallback: run from source with the best available interpreter.
# Do NOT cd into src/: relative project arguments must resolve against the
# caller's working directory. Put src/ on PYTHONPATH instead.
PY=""
for cand in python3.14 python3.13 python3.12 python3.11 python3; do
    if command -v "$cand" >/dev/null 2>&1 \
       && "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        PY="$(command -v "$cand")"
        break
    fi
done
if [ -z "$PY" ]; then
    echo "launch-pecha.sh: no Python >= 3.11 found on PATH." >&2
    echo "  Install one (see docs/install.md) or run ./setup-env.sh." >&2
    exit 1
fi
exec env PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m pecha "$@"
