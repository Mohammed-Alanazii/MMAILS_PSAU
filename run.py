"""Run MMAILS on the whole benchmark, or on one instance.

  ./run.sh                          the benchmark: 60 instances x 10 seeds, 8 workers, 600 s per run
  ./run.sh --instance eil76_n75_bounded-strongly-corr_01                      one run (seed 1009), one worker
  ./run.sh --instance eil76_n75_bounded-strongly-corr_01 --seed 1013 --budget 60
  ./run.sh --instance eil76_n75_bounded-strongly-corr_01,u574_n5730_uncorr_10 --seed 1009,1013
  ./run.sh --seed 1009,1013 --workers 4 --out results/two_seeds

--instance takes names from instances/ or paths of TTP files (one, or a comma list).
Each run is saved as <out>/runs/<instance>__<seed>.json. A run whose file already exists (with the same
budget) is skipped, so a stopped benchmark continues where it left off when you start the same command again.
When all runs are done, report.py writes the tables and the best solution of each instance.
"""
import argparse
import json
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

# One numerical thread per worker. This must be set before numpy is loaded.
for key in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
SEEDS = (1009, 1013, 2003, 2011, 3001, 3011, 3019, 3023, 3037, 3041)


def warmup():
    """Compile all fast kernels on a 6-city instance, so the time budget of a run holds no compiling."""
    import numpy as np
    from mmails.chain import Chain
    from mmails.descent import Descent
    from mmails.moves import knn
    from mmails.packing import greedy
    from mmails.problem import load_problem
    from mmails.solution import Workspace
    from mmails.solver import Incumbent
    p = load_problem(HERE / "mmails" / "warmup.ttp")
    nn = knn(p, 20)
    s, _ = greedy(p, np.arange(p.n, dtype=np.int32))
    now = time.perf_counter
    for category in "AB":
        c = Chain(p, category, 0, s, 1009, 1.0, nn, Incumbent(now(), now() + 60.0))
        c.explore()
        Descent(p, nn, Workspace(p), True).descend(c.state, now() + 5.0, focus=(1, p.n - 1))


def start_worker(cache):
    os.environ["NUMBA_CACHE_DIR"] = str(Path(cache) / f"worker{os.getpid()}")
    warmup()


def run_one(task):
    """One run: solve, then save the result as JSON."""
    from mmails.problem import load_problem
    from mmails.solver import solve
    path, category, seed, budget, out = task
    name = Path(path).stem
    try:
        t0 = time.perf_counter()
        inc = solve(path, category, seed, budget)
        seconds = time.perf_counter() - t0
    except Exception as error:
        return dict(instance=name, seed=seed, error=repr(error))
    p, s = load_problem(path), inc.state
    try:
        file = str(Path(path).resolve().relative_to(HERE))   # inside this folder: keep the path relative
    except ValueError:
        file = str(Path(path).resolve())
    rec = dict(instance=name, file=file, cls=category, seed=seed, budget=budget, objective=inc.objective,
               seconds=round(seconds, 3), profit=s.total_profit, weight=s.total_weight, capacity=p.capacity,
               travel_time=s.travel_time, trajectory=inc.trajectory, tour=p.city_labels[s.tour].tolist(),
               items=p.item_labels[s.plan.astype(bool)].tolist())
    (Path(out) / "runs" / f"{name}__{seed}.json").write_text(json.dumps(rec))
    return dict(instance=name, seed=seed, objective=inc.objective, seconds=round(seconds, 1))


def done_before(out, name, seed, budget):
    f = out / "runs" / f"{name}__{seed}.json"
    return f.exists() and json.loads(f.read_text()).get("budget") == budget


def main():
    # numba's compile cache goes to a temporary folder, so nothing is written inside this folder.
    cache = tempfile.TemporaryDirectory(prefix="mmails_cache_")
    os.environ["NUMBA_CACHE_DIR"] = cache.name
    from mmails.problem import instance_class, read_header
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--instance", help="instance name(s) from instances/ or path(s), comma list; default: all 60")
    a.add_argument("--seed", "--seeds", dest="seeds",
                   help="one seed or a comma list; default: the 10 benchmark seeds, or 1009 with --instance")
    a.add_argument("--workers", type=int, default=8, help="runs at the same time (default 8)")
    a.add_argument("--budget", type=float, default=600.0, help="seconds per run, loading included (default 600)")
    a.add_argument("--out", help="output folder (default results, or results/single with --instance)")
    args = a.parse_args()

    if args.instance:
        paths = [Path(v) if Path(v).exists() else HERE / "instances" / f"{v.removesuffix('.ttp')}.ttp"
                 for v in args.instance.split(",")]
        seeds = [int(v) for v in args.seeds.split(",")] if args.seeds else [1009]
        out = Path(args.out or HERE / "results" / "single")
    else:
        # every instance in instances/, ordered by class (A, B, C) and then by number of cities
        paths = sorted((HERE / "instances").glob("*.ttp"),
                       key=lambda f: (instance_class(f), int(read_header(f)["DIMENSION"]), f.stem))
        seeds = [int(v) for v in args.seeds.split(",")] if args.seeds else list(SEEDS)
        out = Path(args.out or HERE / "results")
    (out / "runs").mkdir(parents=True, exist_ok=True)

    tasks = [(str(path), instance_class(path), seed, args.budget, str(out)) for seed in seeds for path in paths]
    todo = [t for t in tasks if not done_before(out, Path(t[0]).stem, t[2], args.budget)]
    workers = max(1, min(args.workers, len(todo)))
    print(f"{len(tasks)} runs, {len(tasks) - len(todo)} already done, {len(todo)} to go, "
          f"{workers} worker(s), {args.budget:g} s each. Output: {out}", flush=True)
    if todo:
        with mp.get_context("spawn").Pool(workers, start_worker, (cache.name,)) as pool:
            for i, r in enumerate(pool.imap_unordered(run_one, todo, chunksize=1), 1):
                if "error" in r:
                    print(f"[{i}/{len(todo)}] {r['instance']} seed {r['seed']}: FAILED {r['error']}", flush=True)
                else:
                    print(f"[{i}/{len(todo)}] {r['instance']} seed {r['seed']}: {r['objective']:.2f} "
                          f"({r['seconds']} s)", flush=True)
    cache.cleanup()
    import report
    report.make(out)


if __name__ == "__main__":
    main()
