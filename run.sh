#!/usr/bin/env bash
# One command: creates a virtualenv on first run, installs dependencies, starts the website.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install -r requirements.txt
else
  . .venv/bin/activate
fi
python -m web.server "$@"
