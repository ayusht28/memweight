#!/bin/sh
# Start MemWeight with demo data:  ./start.sh   (or ./start.sh --reset)
set -e
cd "$(dirname "$0")"

# Keep downloads, caches and temporary files inside this folder.
mkdir -p .cache/tmp
export TMPDIR="$PWD/.cache/tmp"
export PIP_CACHE_DIR="$PWD/.cache/pip"
export HF_HOME="$PWD/.cache/huggingface"
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HUB_DISABLE_TELEMETRY=1

if [ ! -x .venv/bin/python ]; then
    echo "First run: creating .venv and installing packages..."
    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python -m memweight "$@"
