#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  uv venv
  uv pip install -q -r requirements.txt
fi
exec .venv/bin/python main.py

