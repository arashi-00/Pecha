#!/usr/bin/env bash
# Pecha environment setup: find a suitable Python (>= 3.11), install system
# Qt runtime libraries where possible, create .venv (with fallbacks), install
# Pecha into it, and verify the result. Used by launch-pecha.sh and
# install-launcher.sh; safe to run standalone:
#
#   ./setup-env.sh
#
# Environment overrides:
#   PECHA_PYTHON=/path/to/python3.12   interpreter to use
#   PECHA_VENV_DIR=/some/dir           venv location (default: ./.venv)
#   PECHA_SKIP_SYSDEPS=1               skip system package installation

set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PECHA_VENV_DIR:-$ROOT_DIR/.venv}"

pecha_log() { echo "Pecha setup: $*"; }
pecha_warn() { echo "Pecha setup: warning: $*" >&2; }

pecha_python_ok() {
    "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null
}

pecha_find_python() {
    local cand
    # Prefer the distro-default python3 when it is new enough: system
    # packages (NumPy, Qt bindings in dist-packages) are built for it.
    # Versioned interpreters are fallbacks for distros whose default is old.
    for cand in "${PECHA_PYTHON:-}" python3 python3.13 python3.12 python3.11; do
        [ -n "$cand" ] || continue
        if command -v "$cand" >/dev/null 2>&1 && pecha_python_ok "$cand"; then
            command -v "$cand"
            return 0
        fi
    done
    return 1
}

pecha_has_system_qt() {
    "$1" -c 'import importlib.util, sys; sys.exit(0 if (importlib.util.find_spec("PySide6") or importlib.util.find_spec("PyQt6")) else 1)' 2>/dev/null
}

pecha_is_musl() {
    [ -f /etc/alpine-release ] && return 0
    ldd --version 2>&1 | grep -qi musl
}

# Best-effort installation of Python + Qt runtime libraries. Never fatal:
# on most desktop distros the libraries are already present.
pecha_sysdeps() {
    [ "${PECHA_SKIP_SYSDEPS:-0}" = "1" ] && return 0
    local runner=""
    if [ "$(id -u)" = "0" ]; then
        runner=""
    elif command -v sudo >/dev/null 2>&1; then
        if [ -t 0 ] || sudo -n true 2>/dev/null; then
            runner="sudo"
        else
            pecha_warn "skipping system packages (no sudo available non-interactively)."
            return 0
        fi
    else
        pecha_warn "skipping system packages (no sudo)."
        return 0
    fi

    if command -v apt-get >/dev/null 2>&1; then
        pecha_log "installing system dependencies with apt (best effort)..."
        $runner apt-get update -qq >/dev/null 2>&1 || true
        $runner apt-get install -y -qq python3 python3-venv python3-pip libgl1 libegl1 libxkbcommon0 libfontconfig1 libglib2.0-0 libdbus-1-3 >/dev/null 2>&1 || \
            pecha_warn "apt install partially failed; continuing (libraries may already be present)."
    elif command -v dnf >/dev/null 2>&1; then
        pecha_log "installing system dependencies with dnf (best effort)..."
        $runner dnf install -y -q python3 python3-pip libglvnd-glx libglvnd-egl libxkbcommon fontconfig glib2 dbus-libs >/dev/null 2>&1 || \
            pecha_warn "dnf install partially failed; continuing."
    elif command -v pacman >/dev/null 2>&1; then
        pecha_log "installing system dependencies with pacman (best effort)..."
        $runner pacman -Sy --noconfirm --needed python python-pip mesa libgl libxkbcommon fontconfig glib dbus >/dev/null 2>&1 || \
            pecha_warn "pacman install partially failed; continuing."
    elif command -v zypper >/dev/null 2>&1; then
        pecha_log "installing system dependencies with zypper (best effort)..."
        $runner zypper --non-interactive install -y python3 python3-pip libgl1 libEGL1 libxkbcommon0 fontconfig glib2 dbus-1 >/dev/null 2>&1 || \
            pecha_warn "zypper install partially failed; continuing."
    elif command -v apk >/dev/null 2>&1; then
        pecha_log "installing system dependencies with apk (best effort)..."
        $runner apk add --no-cache python3 py3-pip mesa libgl libegl libxkbcommon fontconfig glib dbus >/dev/null 2>&1 || \
            pecha_warn "apk install partially failed; continuing."
    else
        pecha_warn "no recognised package manager; skipping system dependencies."
    fi
}

pecha_venv_dir_safe() {
    # Refuse to rm -rf dangerous or non-venv directories (PECHA_VENV_DIR is
    # user-controlled): '/', $HOME, the repo itself, relative paths, and
    # existing non-empty directories that do not look like a venv.
    local dir="$1"
    case "$dir" in
        ""|"/"|"."|".."|"$HOME"|"$ROOT_DIR") return 1 ;;
        /*) ;;
        *) return 1 ;;
    esac
    if [ -e "$dir" ] && [ ! -e "$dir/pyvenv.cfg" ] && [ ! -x "$dir/bin/python" ]; then
        # Not a recognisable venv: only allow if completely empty.
        [ -d "$dir" ] && [ -z "$(ls -A "$dir" 2>/dev/null)" ] && return 0
        return 1
    fi
    return 0
}

pecha_create_venv() {
    # $1 = python, $2 = venv dir, $3 = "system" for --system-site-packages
    local py="$1" dir="$2" mode="${3:-}"
    local ssp=""
    [ "$mode" = "system" ] && ssp="--system-site-packages"

    if ! pecha_venv_dir_safe "$dir"; then
        pecha_warn "refusing to replace unsafe or non-venv directory: $dir"
        echo "Pecha setup: PECHA_VENV_DIR must be a new/empty path or an existing venv." >&2
        return 1
    fi

    rm -rf "$dir"
    if "$py" -m venv $ssp "$dir" 2>/dev/null && [ -x "$dir/bin/python" ]; then
        return 0
    fi
    pecha_warn "python -m venv failed (python3-venv/ensurepip missing?); trying virtualenv..."
    rm -rf "$dir"
    if command -v virtualenv >/dev/null 2>&1; then
        virtualenv $ssp -p "$py" "$dir" >/dev/null 2>&1 && [ -x "$dir/bin/python" ] && return 0
    elif "$py" -m virtualenv $ssp -p "$py" "$dir" >/dev/null 2>&1 && [ -x "$dir/bin/python" ]; then
        return 0
    fi
    pecha_warn "virtualenv unavailable; trying venv without pip + get-pip bootstrap..."
    rm -rf "$dir"
    if "$py" -m venv --without-pip $ssp "$dir" 2>/dev/null && [ -x "$dir/bin/python" ]; then
        if "$dir/bin/python" -c 'import urllib.request; exec(urllib.request.urlopen("https://bootstrap.pypa.io/get-pip.py").read())' >/dev/null 2>&1 && [ -x "$dir/bin/pip" ]; then
            return 0
        fi
    fi
    rm -rf "$dir"
    return 1
}

pecha_extras() {
    # $1 = "system" (distro Qt reused) or "" (pip Qt). ONNX Runtime ([ml]) and
    # OpenCV ([opencv], Haar face detection) ship by default in both modes;
    # PECHA_SKIP_ONNX=1 / PECHA_SKIP_OPENCV=1 opt out individually.
    local mode="${1:-}"
    local extras=()
    [ "$mode" != "system" ] && extras+=("qt")
    [ "${PECHA_SKIP_ONNX:-0}" != "1" ] && extras+=("ml")
    [ "${PECHA_SKIP_OPENCV:-0}" != "1" ] && extras+=("opencv")
    [ "${PECHA_SKIP_BIOMETRIC:-0}" != "1" ] && extras+=("biometric")
    ((${#extras[@]})) || return 0
    local IFS=,
    echo "[${extras[*]}]"
}

pecha_verify() {
    # Verify from outside the repo root, where no stray pecha module shadows
    # the installed package on sys.path.
    (cd /tmp && QT_QPA_PLATFORM=offscreen "$VENV_DIR/bin/python" -c \
        'import pecha; from pecha.presentation.qt import QT_API; print(f"Pecha {pecha.__version__} ({QT_API})")')
}

pecha_main() {
    local py
    if ! py="$(pecha_find_python)"; then
        echo "Pecha setup: no Python >= 3.11 found." >&2
        echo "  Install one first, e.g.:" >&2
        echo "    Debian/Ubuntu : sudo apt install python3 python3-venv python3-pip" >&2
        echo "    Fedora/RHEL   : sudo dnf install python3 python3-pip" >&2
        echo "    Arch          : sudo pacman -S python python-pip" >&2
        echo "    openSUSE      : sudo zypper install python3 python3-pip" >&2
        echo "    Alpine        : apk add python3 py3-pip" >&2
        echo "  ...or set PECHA_PYTHON=/path/to/python3.12" >&2
        return 1
    fi
    pecha_log "using Python: $py ($("$py" --version 2>&1))"

    if [ -x "$VENV_DIR/bin/pecha" ]; then
        # Repair/upgrade path: keep the existing venv, ensure extras present.
        local repair_mode=""
        pecha_has_system_qt "$VENV_DIR/bin/python" && repair_mode="system"
        local repair_extras
        repair_extras="$(pecha_extras "$repair_mode")"
        pecha_log "existing environment found; ensuring dependencies${repair_extras:+ ($repair_extras)} are installed..."
        "$VENV_DIR/bin/pip" install --quiet -e "$ROOT_DIR$repair_extras" || {
            echo "Pecha setup: pip install failed (network required)." >&2; return 1; }
        pecha_verify || { echo "Pecha setup: verification failed." >&2; return 1; }
        pecha_log "environment ready: $VENV_DIR/bin/pecha"
        return 0
    fi

    pecha_sysdeps || true

    local mode=""
    if pecha_has_system_qt "$py"; then
        pecha_log "system Qt binding (PySide6/PyQt6) found; reusing it."
        mode="system"
    elif pecha_is_musl; then
        echo "Pecha setup: musl system detected and no system Qt binding (PySide6/PyQt6) found." >&2
        echo "  PySide6/PyQt6 pip wheels are glibc-only. Try:  apk add py3-pyside6  (or py3-pyqt6)" >&2
        echo "  then re-run ./setup-env.sh." >&2
        return 1
    else
        pecha_log "no system Qt binding; PySide6 will be installed into the venv."
    fi
    if pecha_is_musl; then
        pecha_log "musl system: using the distro Qt binding via --system-site-packages."
        mode="system"
    fi
    local qt_extra
    qt_extra="$(pecha_extras "$mode")"

    if pecha_create_venv "$py" "$VENV_DIR" "$mode"; then
        pecha_log "created virtual environment at $VENV_DIR"
    else
        echo "Pecha setup: could not create a virtual environment." >&2
        echo "  Debian/Ubuntu: sudo apt install python3-venv python3-pip" >&2
        echo "  Fedora/RHEL:   sudo dnf install python3 python3-pip" >&2
        echo "  Arch:          sudo pacman -S python python-pip" >&2
        return 1
    fi

    pecha_log "installing Pecha (one time; downloads dependencies on first run)..."
    "$VENV_DIR/bin/pip" install --quiet --upgrade pip >/dev/null 2>&1 || pecha_warn "pip self-upgrade failed; continuing."
    if ! "$VENV_DIR/bin/pip" install --quiet -e "$ROOT_DIR$qt_extra"; then
        echo "Pecha setup: pip install failed (network required for first install)." >&2
        return 1
    fi

    if ! pecha_verify; then
        echo "Pecha setup: installation verification failed (Qt libraries missing?)." >&2
        echo "  Debian/Ubuntu: sudo apt install libgl1 libegl1 libxkbcommon0 libfontconfig1" >&2
        echo "  Fedora/RHEL:   sudo dnf install libglvnd-glx libglvnd-egl libxkbcommon fontconfig" >&2
        echo "  Arch:          sudo pacman -S mesa libgl libxkbcommon fontconfig" >&2
        return 1
    fi
    pecha_log "environment ready: $VENV_DIR/bin/pecha"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    pecha_main "$@"
fi
