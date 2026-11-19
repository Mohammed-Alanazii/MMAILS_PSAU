"""Concorde's Linkern (chained Lin-Kernighan), used as an outside program to build good start tours."""
import os
import signal
import subprocess
from pathlib import Path

import numpy as np

LINKERN = Path(__file__).resolve().parent.parent / "concorde" / "linkern"


def write_tsplib(p, path):
    """Write the cities as a TSPLIB file for Linkern."""
    rows = "".join(f"{c + 1} {p.x[c]:.10f} {p.y[c]:.10f}\n" for c in range(p.n))
    Path(path).write_text(f"NAME: {p.name}\nTYPE: TSP\nDIMENSION: {p.n}\nEDGE_WEIGHT_TYPE: {p.metric}\n"
                          f"NODE_COORD_SECTION\n{rows}EOF\n")


def read_tour(path, n):
    """Read Linkern's tour file ('n n', then one 'a b length' row per edge), turned to start at the depot."""
    rows = [r.split() for r in Path(path).read_text().splitlines()[1:] if r.strip()]
    tour = np.array([int(r[0]) for r in rows[:n]], np.int64)
    assert tour.size == n and np.array_equal(np.sort(tour), np.arange(n)), "Linkern wrote a bad tour"
    k = int(np.flatnonzero(tour == 0)[0])
    return np.concatenate((tour[k:], tour[:k])).astype(np.int32)


def run(p, work, name, seed, args, kill_at, clock):
    """Run Linkern on work/input.tsp. Returns the tour, or None if it fails or is still running at kill_at."""
    out = Path(work) / f"{name}.tour"
    cmd = [str(LINKERN), "-s", str(seed), *args, "-o", str(out), "-Q", str(Path(work) / "input.tsp")]
    proc = subprocess.Popen(cmd, cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        code = proc.wait(timeout=max(0.001, kill_at - clock()))
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return None
    return read_tour(out, p.n) if code == 0 and out.exists() else None
