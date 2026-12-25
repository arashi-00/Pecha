# Installing Pecha on Linux

Pecha runs on any mainstream glibc Linux distribution (Debian/Ubuntu and
derivatives, Fedora/RHEL, Arch, openSUSE, NixOS-style environments, …) on
**x86_64 or aarch64**, with Python ≥ 3.11. It needs a Qt 6 binding — either
the distro's packaged PySide6/PyQt6 or the pip wheel, whichever the installer
finds first.

## Easiest way (any distro, one command)

```bash
./install-launcher.sh   # one time: environment + app-grid entry + Desktop icon + `pecha` command
```

Afterwards launch Pecha like any other application: search **“Pecha”** (পেঁচা)
in your app launcher, double-click the **Pecha** icon on the Desktop, or type
`pecha` in a terminal. To launch without the desktop integration, use
`./launch-pecha.sh` (or the `./pecha` shim) in this directory — the first run
creates the isolated `.venv` environment automatically via `setup-env.sh`.

The splash screen stays visible for at least 3 seconds by default; click it
to dismiss early, or override with `PECHA_SPLASH_MS=0`, `pecha --splash-ms=0`,
or `pecha --no-splash-delay` for a faster start.

### What the installer does

1. Finds a Python ≥ 3.11 (preferring your distro's default `python3`, whose
   system packages match; falling back to `python3.13/12/11`).
2. Best-effort installs system dependencies with your package manager
   (apt/dnf/pacman/zypper/apk): Python venv support plus the Qt runtime
   libraries (`libEGL`/`libGL`, `libxkbcommon`, fontconfig, glib, dbus).
   This step needs `sudo` when run interactively and is skipped, with a
   warning, when sudo is unavailable — on most desktops the libraries are
   already present.
3. Creates `.venv` in this directory. If your distro Python already has
   PySide6/PyQt6, the venv reuses it (`--system-site-packages`) so the first
   install also works **offline**; otherwise PySide6 is pip-installed.
   Fallbacks handle a missing `python3-venv`/`ensurepip` (via `virtualenv`,
   then a `--without-pip` venv bootstrapped with `get-pip.py`). Using a venv
   also avoids PEP 668 “externally-managed environment” errors.
4. Verifies the install headlessly and prints the active Qt binding.
5. `install-launcher.sh` additionally installs the desktop entry (in your
   app launcher), a trusted Desktop shortcut (your statutory Desktop folder
   is detected via `user-dirs.dirs`, including localised names), the icon,
   the `.pechaproj` MIME type, and a `pecha` command in `~/.local/bin`.

## Manual installation

```bash
# Debian / Ubuntu / Kali / Mint / Pop!_OS …
sudo apt install python3 python3-venv python3-pip libgl1 libegl1 libxkbcommon0 libfontconfig1
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[qt,ml]'     # [ml] = ONNX Runtime; add [opencv] for the accelerator
pecha
```

```bash
# Fedora / RHEL / Rocky / Alma …
sudo dnf install python3 python3-pip libglvnd-glx libglvnd-egl libxkbcommon fontconfig glib2 dbus-libs
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[qt]'
pecha
```

```bash
# Arch / Manjaro / EndeavourOS …
sudo pacman -S python python-pip mesa libgl libxkbcommon fontconfig glib dbus
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[qt]'
pecha
```

```bash
# openSUSE Leap / Tumbleweed …
sudo zypper install python3 python3-pip libgl1 libEGL1 libxkbcommon0 fontconfig glib2 dbus-1
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[qt]'
pecha
```

If your distro already packages the Qt bindings (`apt install python3-pyqt6`,
`dnf install python3-PyQt6`, `pacman -S python-pyqt6`, …), create the venv
with `--system-site-packages` and install without the `[qt]` extra:
`pip install -e '.[ml]'` — no Qt download required, ONNX Runtime still included.

Extras: `.[ml]` (ONNX Runtime for ML/DL Studio models — included by
`setup-env.sh` in every mode), `.[opencv]` (headless OpenCV accelerator),
`.[tests]` (test suite). Set `PECHA_SKIP_ONNX=1` during setup to omit ONNX
Runtime on purpose.

Re-running `./setup-env.sh` on an existing installation **repairs** it: the
venv is kept, missing extras (including `[ml]`) are installed, and the install
is re-verified. In the app, the Studio also offers a one-click
**Install ONNX Runtime…** button when the runtime is missing.

### Running without installation

```bash
cd src
PYTHONPATH=. python3 -m pecha
```

Running `python3 -m pecha` from the repository root without installing does
not work (the `src/` layout is not on `sys.path` there); use the command
above, install the package, or run `./launch-pecha.sh`.

## Distribution notes

| Situation | Handling |
| --- | --- |
| Python < 3.11 is the default (e.g. Ubuntu 22.04) | Installer uses `python3.11`/`python3.12`/`python3.13` if installed; otherwise install one (`sudo apt install python3.11 python3.11-venv`) or set `PECHA_PYTHON=/path/to/python` |
| PEP 668 “externally-managed-environment” | Always install into the venv created by `setup-env.sh`; never `pip install` into the system Python |
| `python3-venv` / `ensurepip` missing | Installer falls back to `virtualenv`, then to a `--without-pip` venv + `get-pip.py` bootstrap |
| No network on first run | Works if your distro Python has PySide6/PyQt6 plus NumPy/Pillow/etc.; otherwise install those distro packages first, then run the installer |
| Alpine / musl libc | PySide6/PyQt6 pip wheels are glibc-only. The installer detects musl and requires a distro Qt binding (`apk add py3-pyside6` or `py3-pyqt6`), used via `--system-site-packages` |
| ARM (aarch64) | Supported — PySide6 publishes aarch64 wheels and distros package it; other architectures need a distro Qt binding |
| Headless / server / CI | Run with `QT_QPA_PLATFORM=offscreen pecha` (no display needed); use `xvfb-run` if you need a virtual X server |
| Wayland | Qt 6 selects the Wayland platform automatically; force X11 with `QT_QPA_PLATFORM=xcb` if needed |

## Desktop integration (manual)

```bash
install -Dm644 packaging/pecha.desktop "$HOME/.local/share/applications/org.pecha.Pecha.desktop"  # reverse-DNS app ID name
install -Dm644 packaging/pecha-mime.xml "$HOME/.local/share/mime/packages/pecha.xml"
install -Dm644 src/pecha/presentation/resources/pecha.svg \
  "$HOME/.local/share/icons/hicolor/scalable/apps/pecha.svg"
update-mime-database "$HOME/.local/share/mime"   # optional
update-desktop-database "$HOME/.local/share/applications"  # optional
```

System-wide installation uses `/usr/local/share` and `sudo`. Adjust `Exec=`
in `packaging/pecha.desktop` if the `pecha` executable is not on `PATH`
(the generated entry from `install-launcher.sh` already uses an absolute path).

## Environment variables

| Variable | Effect |
| --- | --- |
| `PECHA_PYTHON` | Interpreter for the installer to use (must be ≥ 3.11) |
| `PECHA_VENV_DIR` | Venv location (default `./.venv`) |
| `PECHA_NO_INSTALL=1` | `launch-pecha.sh` runs from source without creating a venv |
| `PECHA_SKIP_SYSDEPS=1` | Skip system package installation in `setup-env.sh` |
| `PECHA_SPLASH_MS` | Minimum splash display time in ms (`0` disables) |
| `PECHA_QT_API` | Force `PySide6` or `PyQt6` binding |
| `QT_QPA_PLATFORM` | Qt platform plugin (`offscreen`, `xcb`, `wayland`, …) |

## Runtime data

| Item | Location |
| --- | --- |
| Settings | `$XDG_CONFIG_HOME/OSINET/Pecha.conf` (default `~/.config/…`) |
| Logs | `$XDG_STATE_HOME/pecha/logs/` (default `~/.local/state/…`) |
| Crash notes | `$XDG_STATE_HOME/pecha/crash/` |
| Models (ML/DL Studio) | `$XDG_DATA_HOME/OSINET/Pecha/models/` |
| Projects | wherever the user chooses |

No network access is performed at runtime and no telemetry is collected.

## Troubleshooting

- **`libEGL.so.1: cannot open shared object`** — install the Mesa EGL/GL
  libraries for your distro (see the manual-install commands above), or run
  `QT_QPA_PLATFORM=offscreen` on headless machines.
- **Qt binding import errors after moving the checkout** — recreate the
  environment: `rm -rf .venv && ./setup-env.sh`.
- **Old Python warnings** — Pecha needs ≥ 3.11; the installer prints the
  exact command for your package manager when none is found.

## Uninstalling

Remove the venv (`.venv/` in this directory), the desktop files
(`~/.local/share/applications/org.pecha.Pecha.desktop`,
`~/.local/share/icons/hicolor/scalable/apps/pecha.svg`,
`~/.local/share/mime/packages/pecha.xml`, `~/Desktop/Pecha.desktop`), and
the terminal command (`~/.local/bin/pecha`). Projects are ordinary folders
and are not removed by uninstalling.
