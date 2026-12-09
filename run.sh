#!/usr/bin/env bash
# Set up and start OncoScan on macOS / Linux: ./run.sh
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    echo "Creating virtual environment..."
    python3.10 -m venv .venv 2>/dev/null || python3 -m venv .venv
    echo "Installing requirements, this takes a few minutes the first time..."
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi

echo "Starting OncoScan at http://127.0.0.1:8000  (Ctrl+C to stop)"
.venv/bin/python manage.py runserver
