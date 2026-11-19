"""Read a TTP instance file (the TTP1 format of Polyakovskiy et al., 2014).

Cities and items are sorted by their labels and numbered from 0. City 0 is the depot (label 1),
where the thief starts and ends.

Three distance rules are supported:
  CEIL_2D  Euclidean distance rounded up (used by the benchmark),
  EUC_2D   Euclidean distance rounded to the nearest integer,
  ATT      the TSPLIB pseudo-Euclidean distance.
"""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

METRICS = {"CEIL_2D": 0, "EUC_2D": 1, "ATT": 2}

# The three benchmark classes, by the knapsack type written in the instance header.
CLASSES = {"bounded strongly corr": "A", "uncorrelated, similar weights": "B", "uncorrelated": "C"}


@dataclass(frozen=True)
class Problem:
    name: str
    x: np.ndarray            # city coordinates
    y: np.ndarray
    city_labels: np.ndarray
    item_labels: np.ndarray
    item_city: np.ndarray    # the city where each item lies
    item_profit: np.ndarray
    item_weight: np.ndarray
    city_ptr: np.ndarray     # the items of city c are city_items[city_ptr[c]:city_ptr[c + 1]]
    city_items: np.ndarray
    capacity: int
    v_min: float
    v_max: float
    rent: float
    metric: str

    @property
    def n(self):
        return int(self.x.size)

    @property
    def m(self):
        return int(self.item_city.size)

    @property
    def metric_id(self):
        return METRICS[self.metric]

    def items_of(self, cities):
        """All items that lie in the given cities."""
        parts = [self.city_items[self.city_ptr[c]:self.city_ptr[c + 1]] for c in cities]
        parts = [q for q in parts if q.size]
        return np.concatenate(parts) if parts else np.empty(0, np.int32)


def read_header(path):
    """The header of an instance file (the lines before the city list), as {KEY: value}."""
    head = {}
    with open(path) as f:
        for line in f:
            key = " ".join(line.upper().replace("_", " ").split())
            if key.startswith("NODE COORD SECTION"):
                break
            if ":" in line:
                k, v = line.split(":", 1)
                head[" ".join(k.upper().replace("_", " ").split())] = v.strip()
    return head


def instance_class(path):
    """The benchmark class (A, B or C) of an instance file, read from its KNAPSACK DATA TYPE line."""
    return CLASSES[read_header(path)["KNAPSACK DATA TYPE"]]


def load_problem(path):
    """Read the header, the cities and the items of one instance file."""
    head, coords, items, rows = {}, [], [], None
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.upper() == "EOF":
            continue
        key = " ".join(line.upper().replace("_", " ").split())
        if key.startswith("NODE COORD SECTION"):
            rows = coords
        elif key.startswith("ITEMS SECTION"):
            rows = items
        elif rows is not None:
            rows.append(line.split())
        elif ":" in line:
            k, v = line.split(":", 1)
            head[" ".join(k.upper().replace("_", " ").split())] = v.strip()
    cities = sorted((int(a), float(b), float(c)) for a, b, c in coords)
    index = {label: i for i, (label, _, _) in enumerate(cities)}
    assert len(cities) == int(head["DIMENSION"]) and cities[0][0] == 1, "the depot must be city 1"
    its = sorted((int(a), int(p), int(w), index[int(c)]) for a, p, w, c in items)
    assert len(its) == int(head["NUMBER OF ITEMS"])
    item_city = np.array([r[3] for r in its], np.int32)
    ptr = np.zeros(len(cities) + 1, np.int64)
    np.cumsum(np.bincount(item_city, minlength=len(cities)), out=ptr[1:])
    return Problem(
        head.get("PROBLEM NAME", Path(path).stem),
        np.array([r[1] for r in cities]), np.array([r[2] for r in cities]),
        np.array([r[0] for r in cities], np.int64), np.array([r[0] for r in its], np.int64),
        item_city, np.array([r[1] for r in its], np.int64), np.array([r[2] for r in its], np.int64),
        ptr, np.argsort(item_city, kind="stable").astype(np.int32),
        int(head["CAPACITY OF KNAPSACK"]), float(head["MIN SPEED"]), float(head["MAX SPEED"]),
        float(head["RENTING RATIO"]), head["EDGE WEIGHT TYPE"].upper())


@njit(cache=True, nogil=True)
def dist(metric, x1, y1, x2, y2):
    """Distance between two points under the instance's distance rule."""
    if metric == 0:
        return math.ceil(math.hypot(x1 - x2, y1 - y2))
    if metric == 1:
        v = math.hypot(x1 - x2, y1 - y2)
        return math.floor(v) if v >= 4503599627370496.0 else math.floor(v + 0.5)
    v = math.sqrt(((x1 - x2) ** 2 + (y1 - y2) ** 2) / 10.0)
    r = math.floor(v + 0.5)
    return r + 1 if r < v else r
