#!/bin/sh
# Start run.py with the Python of the active environment (conda activate ..., see requirements.txt).
# To use another Python, set MMAILS_PYTHON=/path/to/python.
# -E and -s make Python ignore PYTHON* settings and user packages; -B stops it writing .pyc files.
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${MMAILS_PYTHON:-python3}"
"$PY" -E -s -c "import numpy, numba, scipy, matplotlib" 2>/dev/null || {
    echo "The Python '$PY' does not have the libraries MMAILS needs (numpy, numba, scipy, matplotlib)." >&2
    echo "Activate the environment that has them, or install them: pip install -r requirements.txt" >&2
    exit 1
}
exec "$PY" -E -s -B "$HERE/run.py" "$@"
