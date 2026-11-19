"""Check every saved run, then write the tables and the best solution of each instance.

  ./report.sh                      for results (the benchmark)
  ./report.sh results/single       for another output folder

It writes, inside the output folder:
  results.csv              one row per run: instance, class, seed, budget, objective, seconds, checked
  summary.csv              one row per instance: runs, best, mean, median, worst, standard deviation, best seed
  best/<instance>.txt      the best solution: its numbers, the tour and the packed items
  best/<instance>.png      a figure of the best solution: the route on the map, and the knapsack load along it

The check does not use the solver code: it reads the instance file again in plain Python and recomputes
each objective from the saved tour and items. A run passes if both values agree to 1e-6 (relative).
"""
import csv
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_instance(path):
    """A TTP file in plain Python: header, cities {label: (x, y)} and items {label: (profit, weight, city)}."""
    head, cities, items, rows = {}, {}, {}, None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        key = line.upper().replace("_", " ")
        if key.startswith("NODE COORD SECTION"):
            rows = "cities"
        elif key.startswith("ITEMS SECTION"):
            rows = "items"
        elif line and line.upper() != "EOF":
            if rows == "cities":
                k, x, y = line.split(); cities[int(k)] = (float(x), float(y))
            elif rows == "items":
                k, pr, w, c = line.split(); items[int(k)] = (int(pr), int(w), int(c))
            elif ":" in line:
                k, v = line.split(":", 1); head[" ".join(k.upper().replace("_", " ").split())] = v.strip()
    return dict(capacity=int(head["CAPACITY OF KNAPSACK"]), v_min=float(head["MIN SPEED"]),
                v_max=float(head["MAX SPEED"]), rent=float(head["RENTING RATIO"]),
                metric=head["EDGE WEIGHT TYPE"].upper(), cities=cities, items=items)


def distance(metric, a, b):
    dx, dy = a[0] - b[0], a[1] - b[1]
    if metric == "CEIL_2D":
        return math.ceil(math.hypot(dx, dy))
    if metric == "EUC_2D":
        return math.floor(math.hypot(dx, dy) + 0.5)
    r = math.sqrt((dx * dx + dy * dy) / 10.0)          # ATT
    return math.floor(r + 0.5) + (1 if math.floor(r + 0.5) < r else 0)


def evaluate(inst, tour, packed):
    """Recompute a solution from scratch. Stops with an error if the solution is not valid.
    Returns the objective, profit, weight, travel time, and the length and load of every edge."""
    cities, items, cap = inst["cities"], inst["items"], inst["capacity"]
    assert tour[0] == 1 and sorted(tour) == sorted(cities), "the tour is not a permutation that starts at city 1"
    assert len(set(packed)) == len(packed) and all(j in items for j in packed), "bad item list"
    picked = {}
    for j in packed:
        picked[items[j][2]] = picked.get(items[j][2], 0) + items[j][1]
    weight = sum(items[j][1] for j in packed)
    assert weight <= cap, "the knapsack capacity is exceeded"
    load, times, lengths, loads = 0, [], [], []
    v_min, v_max = inst["v_min"], inst["v_max"]
    for i, c in enumerate(tour):
        load += picked.get(c, 0)
        d = distance(inst["metric"], cities[c], cities[tour[(i + 1) % len(tour)]])
        times.append(d / (v_max - (v_max - v_min) * load / cap))
        lengths.append(d); loads.append(load)
    profit, travel = sum(items[j][0] for j in packed), math.fsum(times)
    return profit - inst["rent"] * travel, profit, weight, travel, lengths, loads


def write_txt(path, rec, check, count):
    f, profit, weight, travel, _, _ = check
    path.write_text(
        f"MMAILS: best solution found for this instance\n\n"
        f"instance      {rec['instance']}\n"
        f"class         {rec['cls']}\n"
        f"objective     {f!r}\n"
        f"seed          {rec['seed']} (the best of {count} run(s), {rec['budget']:g} s each)\n"
        f"profit        {profit}\n"
        f"weight        {weight} of capacity {rec['capacity']}\n"
        f"travel time   {travel!r}\n"
        f"checked       yes, recomputed from the instance file\n\n"
        f"TOUR ({len(rec['tour'])} cities, by city label, starting at the depot, city 1)\n"
        + " ".join(map(str, rec["tour"])) + "\n\n"
        f"PACKED ITEMS ({len(rec['items'])} items, by item label)\n"
        + " ".join(map(str, sorted(rec["items"]))) + "\n")


def start_of_route(cities, tour, reach):
    """The first stretch of the route, as points: from the depot until the route is `reach` away from it
    (in a straight line). Drawn as an arrow, it shows which way the thief leaves the depot."""
    depot = cities[tour[0]]
    pts = [depot]
    for c in tour[1:] + [tour[0]]:
        a, b = pts[-1], cities[c]
        if math.dist(b, depot) < reach:
            pts.append(b)
            continue
        lo, hi = 0.0, 1.0                       # where this road crosses the circle of radius reach
        for _ in range(50):
            mid = (lo + hi) / 2
            p = (a[0] + mid * (b[0] - a[0]), a[1] + mid * (b[1] - a[1]))
            lo, hi = (mid, hi) if math.dist(p, depot) < reach else (lo, mid)
        pts.append((a[0] + hi * (b[0] - a[0]), a[1] + hi * (b[1] - a[1])))
        break
    return pts


def write_figure(path, inst, rec, check, count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    from matplotlib.markers import MarkerStyle
    from matplotlib.path import Path as MPath
    from matplotlib.ticker import MultipleLocator, PercentFormatter
    from matplotlib.transforms import Affine2D
    f, _, _, _, lengths, loads = check
    cities, tour, n = inst["cities"], rec["tour"], len(rec["tour"])
    xs, ys = [p[0] for p in cities.values()], [p[1] for p in cities.values()]
    turn = max(ys) - min(ys) > 1.8 * (max(xs) - min(xs))   # a map much taller than wide is turned 90 degrees
    if turn:                                               # (a rotation: distances and the route are unchanged)
        cities = {c: (-y, x) for c, (x, y) in cities.items()}
    weight_in = {}
    for j in rec["items"]:
        c = inst["items"][j][2]
        weight_in[c] = weight_in.get(c, 0) + inst["items"][j][1]
    line = 1.0 if n < 1000 else 0.5 if n < 10_000 else 0.25
    dot = 30 if n < 300 else 10 if n < 3000 else 2

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    route = tour + [tour[0]]
    ax.plot([cities[c][0] for c in route], [cities[c][1] for c in route], color="0.6", lw=line, zorder=1)
    ax.scatter([cities[c][0] for c in cities], [cities[c][1] for c in cities], s=dot / 3, color="0.75", zorder=2,
               label="city")
    have = sorted(weight_in)
    sc = ax.scatter([cities[c][0] for c in have], [cities[c][1] for c in have], s=dot, c=[weight_in[c] for c in have],
                    cmap="viridis", marker="s", zorder=3, label="city with packed items")
    # the direction of travel: a black arrow along the first stretch of the route after the depot
    start = start_of_route(cities, tour, 0.045 * math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
    if len(start) > 4:                     # a winding start (large maps): one straight arrow to where it leads
        start = [start[0], start[-1]]
    ax.plot([p[0] for p in start], [p[1] for p in start], color="black", lw=1.5, solid_capstyle="round",
            solid_joinstyle="round", zorder=5, path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
    head = MPath([(1, 0), (-0.85, 0.75), (-0.4, 0), (-0.85, -0.75), (1, 0)],      # an arrowhead pointing right
                 [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY])
    (x0, y0), (x1, y1) = start[-2], start[-1]
    ax.scatter(x1, y1, s=80, marker=MarkerStyle(head, transform=Affine2D().rotate(math.atan2(y1 - y0, x1 - x0))),
               color="black", edgecolor="white", lw=0.6, zorder=6)
    ax.scatter(*cities[1], s=160, marker="*", color="red", edgecolor="white", lw=0.5, zorder=7,
               label="depot (city 1)")
    fig.colorbar(sc, ax=ax, shrink=0.8, label="packed weight in the city")
    ax.set_aspect("equal")
    ax.set_title("Route and packed cities")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="black", lw=1.5, marker=MarkerStyle(head), markersize=8))
    labels.append("direction of travel from the depot")
    legend = ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8,
                       frameon=False)                           # below the map, so it never covers it
    for h in legend.legend_handles[:2]:                         # city markers: same readable size on every map
        h.set_sizes([24])
    # the packed-city marker would take the colour of the first packed city, which changes from figure to
    # figure; use the middle of the colour scale instead (the colour bar shows what the colours mean)
    packed_marker = legend.legend_handles[1]
    packed_marker.set_array(None)                               # stop it taking its colour from the data
    packed_marker.set_color(plt.get_cmap("viridis")(0.5))
    ax.set_xticks([]); ax.set_yticks([])

    x = [0.0]
    for d in lengths:
        x.append(x[-1] + d)
    total = x[-1]
    x = [100.0 * v / total for v in x]                     # distance as a share of the whole tour
    y = [100.0 * w / inst["capacity"] for w in loads]
    bx.step(x, y + [y[-1]], where="post", color="tab:blue", lw=1.2)
    bx.fill_between(x, y + [y[-1]], step="post", alpha=0.2, color="tab:blue")
    bx.set_xlim(0, 100); bx.set_ylim(0, 105)
    bx.xaxis.set_major_locator(MultipleLocator(20))
    bx.xaxis.set_major_formatter(PercentFormatter(decimals=0))               # 0%, 20%, ... 100%
    bx.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    bx.set_xlabel(f"distance travelled from the depot (% of the whole tour = {total:,.0f})")
    bx.set_ylabel("knapsack load (% of capacity)")
    bx.set_title("Load along the route")
    bx.grid(alpha=0.3)

    fig.suptitle(f"{rec['instance']} (class {rec['cls']})\nbest objective {f:,.2f}  -  seed {rec['seed']}, "
                 f"best of {count} run(s)  -  {len(rec['items'])} items packed", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def instance_file(rec):
    p = Path(rec.get("file", Path("instances") / f"{rec['instance']}.ttp"))
    return p if p.is_absolute() else HERE / p


def make(out):
    """Check all runs in <out>/runs and write the tables, the best-solution texts and the figures."""
    out = Path(out)
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mmails_mpl_"))
    runs = {}
    for f in sorted((out / "runs").glob("*.json")):
        rec = json.loads(f.read_text())
        runs.setdefault(rec["instance"], []).append(rec)
    if not runs:
        print(f"no runs in {out / 'runs'}")
        return
    (out / "best").mkdir(exist_ok=True)
    rows, summary, failed = [], [], 0
    for name, recs in runs.items():
        inst = read_instance(instance_file(recs[0]))
        good = []
        for rec in sorted(recs, key=lambda r: r["seed"]):
            try:
                check = evaluate(inst, rec["tour"], rec["items"])
                ok = abs(check[0] - rec["objective"]) <= 1e-6 * max(1.0, abs(check[0]))
            except AssertionError as error:
                check, ok = None, False
                print(f"INVALID {name} seed {rec['seed']}: {error}")
            if ok:
                good.append((rec, check))
            else:
                failed += 1
                if check is not None:
                    print(f"MISMATCH {name} seed {rec['seed']}: saved {rec['objective']}, recomputed {check[0]}")
            rows.append({"instance": name, "class": rec["cls"], "seed": rec["seed"], "budget": rec["budget"],
                         "objective": rec["objective"], "seconds": rec["seconds"], "checked": "yes" if ok else "NO"})
        if not good:
            continue
        values = [rec["objective"] for rec, _ in good]
        best, check = max(good, key=lambda e: (e[0]["objective"], -e[0]["seed"]))
        summary.append({"instance": name, "class": best["cls"], "runs": len(values), "best": max(values),
                        "mean": statistics.fmean(values), "median": statistics.median(values), "worst": min(values),
                        "std": statistics.stdev(values) if len(values) > 1 else 0.0, "best_seed": best["seed"]})
        write_txt(out / "best" / f"{name}.txt", best, check, len(values))
        write_figure(out / "best" / f"{name}.png", inst, best, check, len(values))

    cities = {name: len(recs[0]["tour"]) for name, recs in runs.items()}
    rank = lambda r: (r["class"], cities[r["instance"]], r["instance"])   # class A, B, C, then by size
    for name, table in (("results.csv", sorted(rows, key=lambda r: (rank(r), r["seed"]))),
                        ("summary.csv", sorted(summary, key=rank))):
        if not table:
            continue
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    print(f"checked {len(rows)} runs of {len(runs)} instances: {len(rows) - failed} passed, {failed} failed")
    print(f"wrote {out / 'results.csv'}, {out / 'summary.csv'} and {len(summary)} best solutions in {out / 'best'}")


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else HERE / "results")
