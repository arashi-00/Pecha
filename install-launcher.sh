#!/usr/bin/env bash
# Install Pecha launchers so the app can be started like any other app:
#   * "Pecha" entry in the application grid / app launcher
#   * "Pecha" icon on the Desktop (double-click to open)
#   * `pecha` command in any terminal (via ~/.local/bin)
#
# Run once:  ./install-launcher.sh
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PECHA_VENV_DIR:-$SCRIPT_DIR/.venv}"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS_DIR="$DATA_HOME/applications"
ICON_DIR="$DATA_HOME/icons/hicolor/scalable/apps"
MIME_DIR="$DATA_HOME/mime/packages"
BIN_DIR="$HOME/.local/bin"

# Resolve the statutory Desktop directory (distros differ; GNOME stores it
# in user-dirs.dirs, and it may be a localised name such as ~/Bureau).
DESKTOP_DIR="${XDG_DESKTOP_DIR:-}"
if [ -z "$DESKTOP_DIR" ]; then
    USER_DIRS="${XDG_CONFIG_HOME:-$HOME/.config}/user-dirs.dirs"
    if [ -f "$USER_DIRS" ]; then
        DESKTOP_DIR="$(grep '^XDG_DESKTOP_DIR=' "$USER_DIRS" 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"')"
        case "$DESKTOP_DIR" in
            '$HOME'/*) DESKTOP_DIR="$HOME/${DESKTOP_DIR#\$HOME/}" ;;
            ""|/*) ;;
            *) DESKTOP_DIR="$HOME/$DESKTOP_DIR" ;;
        esac
    fi
fi
[ -n "$DESKTOP_DIR" ] || DESKTOP_DIR="$HOME/Desktop"

echo "Pecha: setting up environment (one time, may take a minute)..."
if [ ! -x "$VENV_DIR/bin/pecha" ]; then
    bash "$SCRIPT_DIR/setup-env.sh" || exit 1
fi

# Build the web-search sidecar binary when Go is available (best effort;
# the Web Search panel also auto-detects pecha-webengine/openserp on PATH).
if [ -f "$SCRIPT_DIR/openserp/go.mod" ] && command -v go >/dev/null 2>&1; then
    echo "Pecha: building web-search engine..."
    (cd "$SCRIPT_DIR/openserp" && go build -o openserp .) \
        || echo "Pecha: warning: web-search engine build failed (panel will report it missing)"
fi

mkdir -p "$APPS_DIR" "$ICON_DIR" "$MIME_DIR" "$BIN_DIR" "$DESKTOP_DIR"

install -Dm644 "$SCRIPT_DIR/src/pecha/presentation/resources/pecha.svg" "$ICON_DIR/pecha.svg"
install -Dm644 "$SCRIPT_DIR/packaging/pecha-mime.xml" "$MIME_DIR/pecha.xml"

# Desktop entry whose Exec points at the launcher by absolute path, so it
# works from the app grid and the Desktop without activating the venv.
# Installed under its reverse-DNS app ID name (org.pecha.Pecha.desktop) so
# Qt/xdg-desktop-portal registration matches the desktop file basename.
# Quote the path per the desktop-entry spec: an install path containing
# spaces (or $, `, ", \) must not split/corrupt the Exec line.
EXEC_PATH="$SCRIPT_DIR/launch-pecha.sh"
# 1) desktop-entry quoting: escape \ " ` $ then wrap in double quotes.
ESCAPED="$(printf '%s' "$EXEC_PATH" \
    | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/`/\\`/g' -e 's/\$/\\$/g')"
# 2) sed replacement quoting: escape the replacement metacharacters & and |.
REPL="$(printf '%s' "$ESCAPED" | sed -e 's/&/\\&/g' -e 's/|/\\|/g')"
sed "s|^Exec=.*|Exec=\"$REPL\" %f|" \
    "$SCRIPT_DIR/packaging/pecha.desktop" > "$APPS_DIR/org.pecha.Pecha.desktop"
# Migration: drop the pre-rename entry so the launcher does not show two
# identical "Pecha" icons.
rm -f "$APPS_DIR/pecha.desktop"
chmod +x "$SCRIPT_DIR/launch-pecha.sh"

# Desktop shortcut (double-click to launch).
cp "$APPS_DIR/org.pecha.Pecha.desktop" "$DESKTOP_DIR/Pecha.desktop"
chmod +x "$DESKTOP_DIR/Pecha.desktop"
if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_DIR/Pecha.desktop" metadata::trusted true 2>/dev/null || true
fi

# Terminal command.
ln -sf "$VENV_DIR/bin/pecha" "$BIN_DIR/pecha"

command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" 2>/dev/null || true
command -v update-mime-database >/dev/null 2>&1 && update-mime-database "$DATA_HOME/mime" 2>/dev/null || true

echo
echo "Pecha launcher installed."
echo "  Launch from: the app grid ('Pecha'), the Desktop icon, or the terminal:  pecha"
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "  Note: add $BIN_DIR to your PATH to use the 'pecha' command everywhere." ;;
esac
