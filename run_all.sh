#!/usr/bin/env bash
# Reproduce every result and figure from scratch (about 30 seconds).
set -euo pipefail
cd "$(dirname "$0")"
"${PYTHON:-python3}" src/get_data.py
"${PYTHON:-python3}" src/clean.py
"${PYTHON:-python3}" src/model.py
"${PYTHON:-python3}" src/figures.py
