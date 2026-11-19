# MMAILS for the Travelling Thief Problem

MMAILS solves the Travelling Thief Problem (TTP1). A thief visits every city once, starting and ending at
city 1, and fills a knapsack of limited capacity on the way. The heavier the knapsack, the slower the thief
travels, and the knapsack is rented by the hour. The goal is to maximise

    f = total profit of the packed items - renting ratio x travel time

This folder holds the code, the Linkern program and the 60 benchmark instances. MMAILS runs on Python 3.11
with four libraries (numpy, numba, scipy and matplotlib), listed with their exact versions in
`requirements.txt`.

## Requirements
- macOS on Apple Silicon (arm64). `concorde/linkern` is built for it.
- Python 3.11 with the libraries in `requirements.txt`, at the exact versions the benchmark was run with.
  For example, with conda:

  ```bash
  conda create -n mmails python=3.11
  conda activate mmails
  pip install -r requirements.txt
  ```

- `run.sh` and `report.sh` use the `python3` of the active environment. To use another Python, set
  `MMAILS_PYTHON=/path/to/python`.

## Quick start
Open a terminal in this folder, activate the Python environment (see Requirements) and run:

```bash
./run.sh                                                    # the whole benchmark (see below)
./run.sh --instance eil76_n75_bounded-strongly-corr_01     # one instance, seed 1009, one worker
```

| What you want | Command |
|---|---|
| The benchmark: 60 instances x 10 seeds, 8 workers, 600 s per run | `./run.sh` |
| One instance, one seed, one worker | `./run.sh --instance NAME --seed 1009` |
| A few instances or seeds | `./run.sh --instance NAME1,NAME2 --seed 1009,1013` |
| Your own TTP file | `./run.sh --instance path/to/file.ttp` |
| A shorter test run | add `--budget 60` |
| Other settings | `--workers 4`, `--out results/my_test` |
| Only the report, again | `./report.sh` (or `./report.sh results/single`) |

- The 10 benchmark seeds are 1009, 1013, 2003, 2011, 3001, 3011, 3019, 3023, 3037 and 3041.
- The full benchmark is 600 runs of 600 s each. On 8 workers it takes about 12.5 hours.
- If a benchmark is stopped, start the same command again: finished runs are kept and skipped.
- The class of an instance (A, B or C) is read from its `KNAPSACK DATA TYPE` line.
- Keep test budgets at 60 s or more. The start tours get the first 40 s of a run (minus an 8 s safety margin),
  and with less time Linkern cannot finish a tour of the largest instances (pla33810); such a run stops with
  "no start tour was ready in time".

## What you get
The output folder is `results` for the benchmark and `results/single` for `--instance` runs.

| File | Content |
|---|---|
| `runs/<instance>__<seed>.json` | One run: objective, profit, weight, travel time, the improvement history, the tour (city labels) and the packed items (item labels) |
| `results.csv` | One row per run: instance, class, seed, budget, objective, seconds, checked |
| `summary.csv` | One row per instance: number of runs, best, mean, median, worst, standard deviation, seed of the best run |
| `best/<instance>.txt` | The best solution of the instance: its numbers, its tour and its packed items |
| `best/<instance>.png` | A figure of the best solution: the route on the map with the packed cities, and the knapsack load along the route |

`report.py` makes the last four files at the end of every `./run.sh`. First it checks every run: it reads
the instance file again in plain Python, without the solver code, and recomputes the objective from the
saved tour and items. Only runs that pass the check are used.

## Time budget and fairness
- Each run has 600 seconds. The clock starts before the instance is read, so reading counts.
- Only solutions finished before the deadline count.
- Each worker uses one numerical thread.
- Before its first run, each worker compiles the fast kernels on a 6-city instance (`mmails/warmup.ttp`).
  This happens outside the time budget.
- The search stops on the clock, not after a fixed number of steps. So two runs with the same seed can end
  with slightly different results, depending on how busy the computer is.

## How the algorithm works
One run has three steps.

1. **Start tours** (the first 40 s). Linkern (chained Lin-Kernighan) builds up to 8 tours, and each tour
   is packed with a greedy rule. The rule ranks items by profit minus the extra rent of carrying them, per
   unit of weight. In class B, tours 5 to 8 use fewer Linkern kicks, so they differ more from the others.
2. **Exploration** (until about 60 % of the budget). Short ILS chains (iterated local search) search one
   after another.
   - Below 10,000 cities there are 12 chains; they take turns over the (up to) 8 most different start tours.
   - From 10,000 cities there is one chain for each of the (up to) 4 most different start tours.
   - Every chain after the first has its own seed.
3. **Continuation.** The chain with the best solution keeps searching from it until the deadline.

Inside a chain:
- **Local search:** sampled 2-opt moves on the tour, item flips on the packing, and (class B) repacking
  of 30-60 consecutive cities.
- **TTP descent:** when the local search stalls, and every 4 windows, a deeper search runs. It uses exact
  flips, 1-1 item swaps (class A), and Or-opt moves of 1-3 cities with a repack of their items.
- **RECON:** from time to time the whole knapsack is re-packed for the current tour.
- **Kick and repair:** a kick swaps two tour segments of the best solution, and the local search then
  repairs it. The kick size adapts to how hard the repairs are.

## Folder layout
| Path | Content |
|---|---|
| `run.sh`, `run.py` | The runner: benchmark or single runs, in parallel |
| `report.sh`, `report.py` | The independent check, the tables, and the best-solution texts and figures |
| `mmails/solver.py` | **Start here.** The three steps of a run: start tours, exploration, continuation |
| `mmails/chain.py` | One ILS chain: start phase, kick, repair, improve, kick-size adaptation |
| `mmails/moves.py` | The sampled moves: 2-opt, flips, segment repack, local repack after a kick |
| `mmails/descent.py` | The TTP descent: exact flips, 1-1 swaps, Or-opt, joint Or-opt with repacking |
| `mmails/packing.py` | The greedy packing and RECON |
| `mmails/solution.py` | A solution (tour + packing) with exact, fast move evaluation |
| `mmails/problem.py` | Reading a TTP instance file; distances |
| `mmails/linkern.py` | Calling Linkern to build tours |
| `instances/` | The 60 benchmark instances (20 A, 20 B, 20 C). The benchmark runs every `.ttp` file here, ordered by class and then by number of cities |
| `concorde/linkern` | Linkern, the chained Lin-Kernighan program of the Concorde TSP package (Applegate, Bixby, Chvátal and Cook). It links only macOS system libraries |
| `mmails/warmup.ttp` | The 6-city instance used to compile the kernels |
| `requirements.txt` | The Python libraries MMAILS needs, at the exact versions the benchmark was run with: numpy, numba, scipy and matplotlib (matplotlib only draws the figures) |

## The benchmark instances
There are 60 instances from the TTP library of Polyakovskiy et al. (2014), on 20 city sets from 76 to
33,810 cities:
- class A: bounded strongly correlated items, 1 item per city;
- class B: uncorrelated items with similar weights, 5 items per city;
- class C: uncorrelated items, 10 items per city.
