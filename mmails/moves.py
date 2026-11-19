"""The sampled local-search moves of one ILS cycle. Each batch applies at most one move: its best improving one.

2-opt:          2048 random (city, one of its 20 nearest neighbours) pairs; short reversals are checked
                first, within a work budget.
Flip:           2048 random items, checked in the order they were drawn, within the same work budget.
Segment repack: (class B only) a greedy repack of the items in 30-60 consecutive cities.
Local repack:   after a kick, a greedy repack of the items in the cities that were moved.
"""
import numpy as np
from scipy.spatial import cKDTree

from .solution import commit_flip, commit_two_opt, evaluate_flip, evaluate_two_opt, rebuild_route

EDGE_WORK = 1_500_000   # most tour edges one batch may walk through


def knn(p, k):
    """The k nearest neighbours of every city (by Euclidean distance)."""
    pts = np.column_stack((p.x, p.y))
    return cKDTree(pts).query(pts, k=min(k, p.n - 1) + 1)[1][:, 1:].astype(np.int32)


def draw_two_opt(rng, p, nn, samples=2048):
    first = rng.integers(0, p.n, size=samples)
    return first, nn[first, rng.integers(0, nn.shape[1], size=samples)]


def two_opt_batch(p, s, ws, first, second, eps):
    fp, sp = s.city_pos[first], s.city_pos[second]
    valid = np.abs(sp - fp) > 1
    left = np.where(sp > fp + 1, fp + 1, sp + 1)[valid]
    right = np.where(sp > fp + 1, sp, fp)[valid]
    lengths = right - left + 1
    spent, best = 0, None
    for i in np.argsort(lengths, kind="stable"):
        spent += int(lengths[i])
        if spent > EDGE_WORK:
            break
        prop = evaluate_two_opt(p, s, int(left[i]), int(right[i]), ws)
        if prop is not None and prop[0] > eps and (best is None or prop[0] > best[0]):
            best = prop
    if best is not None:
        prop = evaluate_two_opt(p, s, best[2], best[3], ws)   # fill the workspace again for the winner
        if prop is not None:
            commit_two_opt(s, prop, ws)


def flip_batch(p, s, ws, items, eps):
    spent, best = 0, None
    for item in items:
        item = int(item)
        spent += p.n - int(s.city_pos[p.item_city[item]])
        if spent > EDGE_WORK:
            break
        prop = evaluate_flip(p, s, item, ws)
        if prop is not None and prop[0] > eps and (best is None or prop[0] > best[0]):
            best = (*prop, item)
    if best is not None:
        item = best[-1]
        prop = evaluate_flip(p, s, item, ws)
        if prop is not None:
            commit_flip(p, s, item, prop, ws)


def _repack_bits(p, s, items, lam):
    """Greedy bits for `items` in the free capacity: (old bits, new bits, removed weight, packed weight)."""
    old = s.plan[items].copy()
    removed = int(np.sum(p.item_weight[items] * old, dtype=np.int64))
    free = p.capacity - s.total_weight + removed
    weights = p.item_weight[items].astype(np.float64)
    remaining = np.cumsum(s.edge_distance[::-1])[::-1][s.city_pos[p.item_city[items]]]
    nu = (p.v_max - p.v_min) / p.capacity
    cost = p.rent * remaining * (1.0 / (p.v_max - nu * weights) - 1.0 / p.v_max)
    score = (p.item_profit[items] - lam * cost) / weights
    new = np.zeros(items.size, np.int8)
    packed = 0
    for o in np.argsort(-score, kind="stable"):
        o = int(o)
        if score[o] <= 0:
            break
        w = int(p.item_weight[items[o]])
        if packed + w <= free:
            new[o] = 1
            packed += w
    return old, new, removed, packed


def _move_city_weights(p, s, items, change, sign):
    for o in np.flatnonzero(change):
        j = int(items[o]); c = int(p.item_city[j]); d = sign * int(change[o])
        s.city_weight[c] += int(p.item_weight[j]) * d
        s.city_profit[c] += int(p.item_profit[j]) * d


def segment_repack(p, s, lam, rng, eps, lo=30, hi=60):
    top = min(hi, p.n - 1)
    span = int(rng.integers(min(lo, top), top + 1))
    left = int(rng.integers(1, p.n - span - 1)) if p.n > span + 2 else 1
    items = p.items_of(s.tour[left:min(left + span, p.n - 1)])
    if not items.size:
        return
    old, new, removed, packed = _repack_bits(p, s, items, lam)
    if np.array_equal(new, old):
        return
    change = new.astype(np.int16) - old.astype(np.int16)
    dprofit = int(np.sum(p.item_profit[items] * change, dtype=np.int64))
    t0 = s.travel_time
    _move_city_weights(p, s, items, change, 1)
    rebuild_route(p, s)
    if dprofit - p.rent * (s.travel_time - t0) > eps:
        s.plan[items] = new
        s.total_weight = s.total_weight - removed + packed
        s.total_profit += dprofit
    else:
        _move_city_weights(p, s, items, change, -1)
        rebuild_route(p, s)


def local_repack(p, s, a, c, lam, eps):
    """After a kick: repack the items of tour[a:c] and keep the result only if it gains."""
    kicked = s.clone()
    items = p.items_of(s.tour[a:c])
    if not items.size:
        return
    old, new, removed, packed = _repack_bits(p, s, items, lam)
    change = new.astype(np.int16) - old.astype(np.int16)
    if np.flatnonzero(change).size:
        s.plan[items] = new
        dprofit = int(np.sum(p.item_profit[items] * change, dtype=np.int64))
        _move_city_weights(p, s, items, change, 1)
        s.total_weight = s.total_weight - removed + packed
        s.total_profit += dprofit
        rebuild_route(p, s)
    if not s.objective - kicked.objective > eps:
        s.restore(kicked)
