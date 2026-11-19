#!/bin/sh
# Start report.py with the Python of the active environment (conda activate ..., see requirements.txt).
# To use another Python, set MMAILS_PYTHON=/path/to/python.
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${MMAILS_PYTHON:-python3}"
"$PY" -E -s -c "import matplotlib" 2>/dev/null || {
    echo "The Python '$PY' does not have matplotlib, which report.py needs for the figures." >&2
    echo "Activate the environment that has it, or install it: pip install -r requirements.txt" >&2
    exit 1
}
exec "$PY" -E -s -B "$HERE/report.py" "$@"
