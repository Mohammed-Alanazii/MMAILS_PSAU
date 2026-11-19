"""MMAILS: solve one TTP instance with one seed in a fixed time budget.

The budget B is 600 seconds by default, and reading the instance counts towards it.
A run has three steps:

1. Start tours (first 40 s). Linkern builds up to 8 tours, and each is packed greedily.
   In class B, tours 5-8 use fewer Linkern kicks, so they differ more from the others.
2. Exploration (until about 0.6 B). Short ILS chains search from the start tours, one after another:
     n < 10,000 cities: 12 chains over the (up to) 8 most different start tours;
     otherwise:         one chain per start tour, over the 4 most different ones.
   "Most different" is a greedy max-min choice: start from tour 0, then keep adding the tour whose
   closest chosen tour is the farthest away. Every chain after the first has its own seed.
3. Continuation. The chain with the best solution continues from it until the deadline.

The answer is the best solution completed before the deadline.
"""
import tempfile
import time
from pathlib import Path

import numpy as np

from . import linkern
from .chain import Chain
from .moves import knn
from .packing import greedy
from .problem import load_problem

START_SECONDS = 40.0      # time limit for building the start tours
START_TOURS = 8
SMALL = 10_000            # instances below this many cities run 12 chains


class Incumbent:
    """The best solution of the whole run, with its improvement history (seconds, objective, source)."""
    def __init__(self, origin, deadline):
        self.origin, self.deadline = origin, deadline
        self.state, self.objective, self.trajectory = None, -float("inf"), []

    def offer(self, s, done, source):
        if done > self.deadline or s.objective <= self.objective + 1e-9:
            return
        self.state, self.objective = s.clone(), s.objective
        self.trajectory.append((round(done - self.origin, 3), s.objective, source))


def start_tours(p, category, seed, ceiling, reserve, inc, work):
    """Linkern tours k = 0..7, each packed greedily: a list of (k, solution).

    No Linkern run starts, or keeps running, in the last `reserve` seconds before the ceiling,
    and a tour only counts if its packing is also ready by the ceiling."""
    clock = time.perf_counter
    linkern.write_tsplib(p, Path(work) / "input.tsp")
    pool = []
    for k in range(START_TOURS):
        if clock() >= ceiling - reserve:
            break
        args = ("-t", "100")
        if category == "B" and k >= 4:
            args += ("-R", str(max(10, int(p.n * 0.01))))
        tour = linkern.run(p, work, f"k{k}", (seed + 10007 * k) % 2**31, args, ceiling - reserve, clock)
        if tour is None:
            continue
        s, _ = greedy(p, tour)
        done = clock()
        if done <= ceiling:
            pool.append((k, s))
            inc.offer(s, done, f"start tour {k}")
    return pool


def edge_distance(a, b):
    """Share of cities whose next city differs between tours a and b (the closing edge included)."""
    x = np.empty(len(a), np.int32); y = np.empty(len(b), np.int32)
    x[a] = np.roll(a, -1); y[b] = np.roll(b, -1)
    return float(np.count_nonzero(x != y) / len(a))


def pick_starts(pool, limit):
    """Drop repeated tours, then choose up to `limit` tours: the first one, then greedy max-min (ties: lower k)."""
    unique = []
    for k, s in sorted(pool, key=lambda e: e[0]):
        if not any(np.array_equal(s.tour, u.tour) for _, u in unique):
            unique.append((k, s))
    picked = unique[:1]
    while unique and len(picked) < limit:
        chosen = {k for k, _ in picked}
        left = [e for e in unique if e[0] not in chosen]
        if not left:
            break
        picked.append(max(left, key=lambda e: (min(edge_distance(e[1].tour, q.tour) for _, q in picked), -e[0])))
    return picked


def solve(path, category, seed, budget=600.0):
    """Solve one instance. Returns the Incumbent (best solution, objective, trajectory)."""
    origin = time.perf_counter()
    deadline = origin + budget
    span = min(budget, START_SECONDS)
    p = load_problem(path)
    inc = Incumbent(origin, deadline)
    nn = knn(p, 20)
    small = p.n < SMALL

    # 1. start tours
    with tempfile.TemporaryDirectory(prefix="mmails_") as work:
        pool = start_tours(p, category, seed, origin + span, 8.0 if span > 10 else 0.02, inc, work)
    starts = pick_starts(pool, 8 if small else 4)
    g = time.perf_counter() - origin
    if not starts or g > span:
        raise RuntimeError("no start tour was ready in time")

    # 2. exploration: each chain gets t seconds; RECON may use 20 % of the time left after step 1
    t = (0.6 * budget - g) / (12 if small else 4)
    recon_total = 0.2 * (budget - g)
    chains = []
    for i in range(12 if small else len(starts)):
        k, x = starts[i % len(starts)]
        c = Chain(p, category, k, x, seed if i == 0 else (seed + 7919 * i) % 2**31, t, nn, inc)
        chains.append(c)
        c.explore()

    # 3. continuation: the best chain (ties go to the lower start tour k) runs until the deadline
    win = chains[0]
    for c in sorted(chains, key=lambda c: c.label):
        if c.best.objective > win.best.objective + 1e-9:
            win = c
    win.resume(recon_total - sum(c.recon.spent for c in chains if c is not win), until=deadline)
    return inc
