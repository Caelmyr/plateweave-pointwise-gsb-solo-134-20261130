#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PORT="${PORT:-19938}" BIND_ADDRESS="${BIND_ADDRESS:-127.0.0.1}"
exec "${PLATEWEAVE_PYTHON:-python3}" app.py
