#!/usr/bin/env bash
# One-shot installer for Linux / macOS.
#   ./setup.sh                 install everything and verify
#   ./setup.sh --skip-tests    skip the final self-test
#   ./setup.sh --cpu           install CPU-only PyTorch (much smaller download)
#   ./setup.sh --recreate      delete .venv and start clean
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-}"
VENV=".venv"
STAMP="$VENV/requirements.installed"
SKIP_TESTS=0; CPU=0; RECREATE=0
for a in "$@"; do
  case "$a" in
    --skip-tests) SKIP_TESTS=1 ;;
    --cpu) CPU=1 ;;
    --recreate) RECREATE=1 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "Unknown option: $a"; exit 1 ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# 1. Find a suitable Python (3.9 - 3.13)
step "Checking Python"
ok_py() { "$1" -c 'import sys; sys.exit(0 if (3,9)<=sys.version_info[:2]<=(3,13) else 1)' 2>/dev/null; }
if [ -z "$PYTHON" ]; then
  for c in python3.12 python3.11 python3.13 python3.10 python3 python; do
    if command -v "$c" >/dev/null && ok_py "$c"; then PYTHON="$c"; break; fi
  done
fi
if [ -z "$PYTHON" ]; then
  cat >&2 <<MSG
ERROR: Python 3.9-3.13 not found. Install it first:
  Debian/Ubuntu: sudo apt install python3 python3-venv python3-pip
  Fedora:        sudo dnf install python3 python3-pip
  Arch:          sudo pacman -S python python-pip
  macOS:         brew install python
MSG
  exit 1
fi
echo "Using $($PYTHON --version) ($(command -v "$PYTHON"))"
"$PYTHON" -c 'import venv, ensurepip' 2>/dev/null \
  || die "Python's venv module is missing. On Debian/Ubuntu run: sudo apt install python3-venv python3-pip"

# 2. Virtual environment
step "Preparing virtual environment"
[ "$RECREATE" = 1 ] && rm -rf "$VENV"
if [ -x "$VENV/bin/python" ] && ! "$VENV/bin/python" -c 'pass' 2>/dev/null; then
  echo "Existing .venv is broken; recreating."; rm -rf "$VENV"
fi
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
VPY="$VENV/bin/python"

# 3. Libraries
step "Installing libraries (several minutes on first run)"
"$VPY" -m pip install --upgrade pip -q
if [ "$CPU" = 1 ] && ! "$VPY" -c 'import torch' 2>/dev/null; then
  echo "Installing CPU-only PyTorch..."
  "$VPY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
"$VPY" -m pip install -r requirements.txt
cp requirements.txt "$STAMP"

# 4. Model weights (yolo11n.pt is downloaded by ultralytics if missing)
step "Checking model weights"
if [ ! -f yolo11n.pt ]; then
  echo "Downloading yolo11n.pt..."
  "$VPY" -c "from ultralytics import YOLO; YOLO('yolo11n.pt')" || die "Could not download yolo11n.pt (check your internet connection)"
else
  echo "yolo11n.pt present."
fi
[ -f potholes.pt ] || echo "Note: potholes.pt not found - the pothole page needs it (train with train_potholes.py)."

# 5. Optional runtime for YouTube
if ! command -v node >/dev/null && ! command -v deno >/dev/null; then
  echo "Note: YouTube download needs Node.js or Deno (sudo apt install nodejs / brew install node). Everything else works without it."
fi

# 6. Self-test
if [ "$SKIP_TESTS" = 0 ]; then
  step "Running self-test"
  "$VPY" -m pytest -q
fi

step "Setup complete"
echo "Start the dashboard:  ./run.sh        (opens http://localhost:8501)"
echo "Command line:         ./run.sh cli --source video.mp4"
