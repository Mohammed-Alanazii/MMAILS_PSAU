"""TTP descent: a deeper local search that a chain runs when its sampled moves stall, and every 4 windows.

One round tries, in this order:
  1. exact flips: every item whose estimated gain is positive, best estimate first;
  2. 1-1 swaps (class A only): unpack one item and pack another in its place;
  3. Or-opt: move a segment of 1-3 cities next to one of its 20 nearest neighbours, in either direction,
     then repack the items of the moved cities;
  4. joint Or-opt (only if nothing else improved, and n <= 5000): take the best tour-only move of each
     segment, even a losing one, and keep it if repacking the moved items turns it into a gain.
Rounds repeat until one finds nothing. Estimates are used only to sort and filter; every applied gain is exact.
"""
import time

import numpy as np
from numba import njit

from .problem import dist
from .solution import commit_flip, evaluate_flip, rebuild_route, speed

SWAP_PER_ITEM = 16
SWAP_PAIR_CAP = 400_000
OROPT_MAX_LEN = 3
OROPT_KERNEL_WORK = 2_000_000   # tour positions walked per kernel call
STEP_SECONDS = 2e-8             # a safe estimate of the time to walk one position
JOINT_TOP = 2000
JOINT_MAX_N = 5000


@njit(cache=True, nogil=True)
def suffix_gradient(edge_distance, cum, capacity, v_min, v_max):
    """How much the travel time grows per unit of weight carried from edge e to the end of the tour."""
    n = edge_distance.size
    nu = (v_max - v_min) / capacity
    out = np.empty(n + 1)
    out[n] = 0.0
    for e in range(n - 1, -1, -1):
        v = v_max - nu * cum[e]
        out[e] = out[e + 1] + edge_distance[e] * nu / (v * v)
    return out


@njit(cache=True, nogil=True)
def swap_delta_time(edge_distance, edge_time, cum, pi, wi, pj, wj, capacity, v_min, v_max):
    n = edge_distance.size
    lo = pi if pi < pj else pj
    dt = 0.0
    for e in range(lo, n):
        load = cum[e]
        if e >= pi:
            load -= wi
        if e >= pj:
            load += wj
        if load > capacity or load < 0:
            return np.inf
        dt += edge_distance[e] / speed(load, capacity, v_min, v_max) - edge_time[e]
    return dt


@njit(cache=True, nogil=True)
def swap_candidates(packed_sorted, a_packed, w_packed, unpacked, a_unpacked, w_unpacked, free, per_item, cap):
    est = np.empty(cap)
    ii = np.empty(cap, dtype=np.int64)
    jj = np.empty(cap, dtype=np.int64)
    count = 0
    for t in range(unpacked.size):
        aj = a_unpacked[t]
        need = w_unpacked[t] - free
        taken = 0
        for s in range(packed_sorted.size):
            if a_packed[s] >= aj or count >= cap or taken >= per_item:
                break
            if w_packed[s] >= need:
                est[count] = aj - a_packed[s]
                ii[count] = packed_sorted[s]
                jj[count] = unpacked[t]
                count += 1
                taken += 1
        if count >= cap:
            break
    return est[:count], ii[:count], jj[:count]


@njit(cache=True, nogil=True)
def oropt_delta(tour, cw, cum, edge_time, x, y, metric, capacity, v_min, v_max, a, b, j, rev):
    """Exact travel-time change of moving tour[a..b] to just after position j."""
    n = tour.size
    new = 0.0
    old = 0.0
    if j > b:
        load = cum[a - 1]
        prev = tour[a - 1]
        for p in range(b + 1, j + 1):
            city = tour[p]
            new += dist(metric, x[prev], y[prev], x[city], y[city]) / speed(load, capacity, v_min, v_max)
            load += cw[city]
            prev = city
        for q in range(b - a + 1):
            city = tour[b - q] if rev else tour[a + q]
            new += dist(metric, x[prev], y[prev], x[city], y[city]) / speed(load, capacity, v_min, v_max)
            load += cw[city]
            prev = city
        nxt = tour[(j + 1) % n]
        new += dist(metric, x[prev], y[prev], x[nxt], y[nxt]) / speed(load, capacity, v_min, v_max)
        for e in range(a - 1, j + 1):
            old += edge_time[e]
    else:
        load = cum[j]
        prev = tour[j]
        for q in range(b - a + 1):
            city = tour[b - q] if rev else tour[a + q]
            new += dist(metric, x[prev], y[prev], x[city], y[city]) / speed(load, capacity, v_min, v_max)
            load += cw[city]
            prev = city
        for p in range(j + 1, a):
            city = tour[p]
            new += dist(metric, x[prev], y[prev], x[city], y[city]) / speed(load, capacity, v_min, v_max)
            load += cw[city]
            prev = city
        nxt = tour[(b + 1) % n]
        new += dist(metric, x[prev], y[prev], x[nxt], y[nxt]) / speed(load, capacity, v_min, v_max)
        for e in range(j, b + 1):
            old += edge_time[e]
    return new - old


@njit(cache=True, nogil=True)
def oropt_first(tour, pos, cw, cum, edge_time, x, y, metric, knn, capacity, v_min, v_max, rent, max_len, threshold,
                positions, start, max_work):
    """The best move at the first position (from positions[start:]) that has an improving move.

    A segment can go next to a near neighbour of either of its ends, in both directions. The scan stops
    after max_work walked positions. Returns (found, a, length, j, rev, gain, next index, evaluations).
    """
    n = tour.size
    evals = 0
    work = 0
    t = start
    while t < positions.size:
        a = positions[t]
        t += 1
        best_gain = threshold
        best_len = 0
        best_j = -1
        best_rev = 0
        for length in range(1, max_len + 1):
            b = a + length - 1
            if b > n - 1:
                break
            for end_side in range(2):
                end_city = tour[a] if end_side == 0 else tour[b]
                for k in range(knn.shape[1]):
                    pc = pos[knn[end_city, k]]
                    if a <= pc <= b:
                        continue
                    for side in range(2):
                        if side == 0:
                            j = pc
                            rev = 0 if end_side == 0 else 1
                        else:
                            j = pc - 1
                            rev = 0 if end_side == 1 else 1
                        if j < 0 or (a - 1 <= j <= b):
                            continue
                        if length == 1:
                            rev = 0
                        gain = -rent * oropt_delta(tour, cw, cum, edge_time, x, y, metric, capacity, v_min, v_max,
                                                   a, b, j, rev == 1)
                        evals += 1
                        work += (j - a + 2) if j > b else (b - j + 2)
                        if gain > best_gain:
                            best_gain = gain
                            best_len = length
                            best_j = j
                            best_rev = rev
        if best_j >= 0:
            return True, a, best_len, best_j, best_rev, best_gain, t, evals
        if work >= max_work:
            break
    return False, 0, 0, 0, 0, 0.0, t, evals


@njit(cache=True, nogil=True)
def oropt_best_per_segment(tour, pos, cw, cum, edge_time, x, y, metric, knn, capacity, v_min, v_max, rent, max_len,
                           positions, max_work):
    """The best tour-only move (it may lose) of every segment (a, length); stops after max_work positions."""
    n = tour.size
    gains = np.empty(positions.size * max_len)
    found = np.empty((positions.size * max_len, 4), dtype=np.int64)
    count = 0
    work = 0
    scanned = 0
    for t in range(positions.size):
        if work >= max_work:
            break
        a = positions[t]
        scanned += 1
        for length in range(1, max_len + 1):
            b = a + length - 1
            if b > n - 1:
                break
            best_gain = -np.inf
            best_j = -1
            best_rev = 0
            for end_side in range(2):
                end_city = tour[a] if end_side == 0 else tour[b]
                for k in range(knn.shape[1]):
                    pc = pos[knn[end_city, k]]
                    if a <= pc <= b:
                        continue
                    for side in range(2):
                        if side == 0:
                            j = pc
                            rev = 0 if end_side == 0 else 1
                        else:
                            j = pc - 1
                            rev = 0 if end_side == 1 else 1
                        if j < 0 or (a - 1 <= j <= b):
                            continue
                        if length == 1:
                            rev = 0
                        gain = -rent * oropt_delta(tour, cw, cum, edge_time, x, y, metric, capacity, v_min, v_max,
                                                   a, b, j, rev == 1)
                        work += (j - a + 2) if j > b else (b - j + 2)
                        if gain > best_gain:
                            best_gain = gain
                            best_j = j
                            best_rev = rev
            if best_j >= 0:
                gains[count] = best_gain
                found[count, 0] = a
                found[count, 1] = length
                found[count, 2] = best_j
                found[count, 3] = best_rev
                count += 1
    return gains[:count], found[:count], scanned


class Descent:
    """First-improvement descent. Its scan positions carry over from one call to the next."""
    def __init__(self, p, nn, ws, use_swap):
        self.p, self.knn, self.ws, self.use_swap = p, nn, ws, use_swap
        self.cursor = self.joint_cursor = 1
        self.trial = None

    @staticmethod
    def threshold(s):
        return 1e-9 * max(1.0, abs(s.objective))

    def flips(self, s, deadline):
        """Try every flip whose estimated gain is positive, best estimate first. Returns the number applied."""
        p = self.p
        grad = suffix_gradient(s.edge_distance, s.cumulative_weight, p.capacity, p.v_min, p.v_max)
        lin = p.rent * p.item_weight * grad[s.city_pos[p.item_city]]
        packed = s.plan == 1
        est = np.where(packed, -p.item_profit + lin, p.item_profit - lin)
        idx = np.flatnonzero((est > 0) & (packed | (p.item_weight <= p.capacity - s.total_weight)))
        idx = idx[np.argsort(-est[idx], kind="stable")]
        commits = 0
        th = self.threshold(s)
        for item in idx:
            if time.perf_counter() >= deadline:
                break
            prop = evaluate_flip(p, s, int(item), self.ws)
            if prop is not None and prop[0] > th:
                commit_flip(p, s, int(item), prop, self.ws)
                commits += 1
        return commits

    def flip_items(self, s, items, deadline):
        """Greedy exact flips of the given items only, until none of them improves."""
        th = self.threshold(s)
        changed = True
        while changed and time.perf_counter() < deadline:
            changed = False
            for item in items:
                prop = evaluate_flip(self.p, s, int(item), self.ws)
                if prop is not None and prop[0] > th:
                    commit_flip(self.p, s, int(item), prop, self.ws)
                    changed = True

    def swaps(self, s, deadline):
        """1-1 swaps: unpack item i and pack item j instead. Returns the number applied."""
        p = self.p
        packed = np.flatnonzero(s.plan == 1)
        unpacked = np.flatnonzero(s.plan == 0)
        if not packed.size or not unpacked.size:
            return 0
        grad = suffix_gradient(s.edge_distance, s.cumulative_weight, p.capacity, p.v_min, p.v_max)
        a = p.item_profit - p.rent * p.item_weight * grad[s.city_pos[p.item_city]]
        order = packed[np.argsort(a[packed], kind="stable")]
        unpacked = unpacked[a[unpacked] > a[order[0]]]
        unpacked = unpacked[np.argsort(-a[unpacked], kind="stable")]
        est, ii, jj = swap_candidates(order, a[order].astype(np.float64), p.item_weight[order].astype(np.int64),
                                      unpacked, a[unpacked].astype(np.float64), p.item_weight[unpacked].astype(np.int64),
                                      int(p.capacity - s.total_weight), SWAP_PER_ITEM, SWAP_PAIR_CAP)
        commits = 0
        th = self.threshold(s)
        for t in np.argsort(-est, kind="stable"):
            if time.perf_counter() >= deadline:
                break
            i, j = int(ii[t]), int(jj[t])
            if s.plan[i] != 1 or s.plan[j] != 0:
                continue
            wi, wj = int(p.item_weight[i]), int(p.item_weight[j])
            if s.total_weight - wi + wj > p.capacity:
                continue
            ci, cj = int(p.item_city[i]), int(p.item_city[j])
            dt = swap_delta_time(s.edge_distance, s.edge_time, s.cumulative_weight, int(s.city_pos[ci]), wi,
                                 int(s.city_pos[cj]), wj, p.capacity, p.v_min, p.v_max)
            if float(p.item_profit[j] - p.item_profit[i] - p.rent * dt) > th:
                s.plan[i] = 0; s.plan[j] = 1
                s.city_weight[ci] -= wi; s.city_profit[ci] -= int(p.item_profit[i])
                s.city_weight[cj] += wj; s.city_profit[cj] += int(p.item_profit[j])
                s.total_weight += wj - wi
                s.total_profit += int(p.item_profit[j] - p.item_profit[i])
                rebuild_route(p, s)
                commits += 1
        return commits

    def apply_oropt(self, s, a, length, j, rev):
        """Move tour[a..a+length-1] to just after position j; returns the moved cities."""
        t = s.tour
        b = a + length - 1
        seg = t[a:b + 1][::-1] if rev else t[a:b + 1]
        if j > b:
            new = np.concatenate((t[:a], t[b + 1:j + 1], seg, t[j + 1:]))
        else:
            new = np.concatenate((t[:j + 1], seg, t[j + 1:a], t[b + 1:]))
        moved = t[a:b + 1].copy()
        s.tour[:] = new
        rebuild_route(self.p, s)
        return moved

    def oropt(self, s, positions, deadline):
        p = self.p
        commits = index = 0
        while index < positions.size and time.perf_counter() < deadline:
            work = min(OROPT_KERNEL_WORK, max(100_000, int((deadline - time.perf_counter()) / STEP_SECONDS)))
            found, a, length, j, rev, _, index, _ = oropt_first(
                s.tour, s.city_pos, s.city_weight, s.cumulative_weight, s.edge_time, p.x, p.y, p.metric_id, self.knn,
                p.capacity, p.v_min, p.v_max, p.rent, OROPT_MAX_LEN, self.threshold(s), positions, index, work)
            if not found:
                continue
            moved = self.apply_oropt(s, int(a), int(length), int(j), bool(rev))
            commits += 1
            items = p.items_of(moved)
            if items.size:
                self.flip_items(s, items, deadline)
        return commits, index

    def joint(self, s, deadline, focus=None):
        """Or-opt moves whose tour loss is won back by repacking, tried one by one on a scratch copy."""
        p = self.p
        if p.n > JOINT_MAX_N:
            return False
        budget = int(max(0.0, deadline - time.perf_counter()) * 0.5 / STEP_SECONDS)   # half the time for the scan
        if budget < 100_000:
            return False
        positions, head = self.positions(focus, self.joint_cursor)
        gains, found, scanned = oropt_best_per_segment(
            s.tour, s.city_pos, s.city_weight, s.cumulative_weight, s.edge_time, p.x, p.y, p.metric_id, self.knn,
            p.capacity, p.v_min, p.v_max, p.rent, OROPT_MAX_LEN, positions, budget)
        self.joint_cursor = self.advanced(self.joint_cursor, head, scanned)
        if self.trial is None:
            self.trial = s.clone()
        th = self.threshold(s)
        for t in np.argsort(-gains, kind="stable")[:JOINT_TOP]:
            if time.perf_counter() >= deadline:
                break
            a, length, j, rev = (int(v) for v in found[t])
            items = p.items_of(s.tour[a:a + length])
            if not items.size:
                continue
            self.trial.restore(s)
            self.apply_oropt(self.trial, a, length, j, bool(rev))
            self.flip_items(self.trial, items, deadline)
            if self.trial.objective > s.objective + th:
                s.restore(self.trial)
                return True
        return False

    def positions(self, focus, cursor=None):
        """Positions to scan: the focus window first (around the last kick), then one full lap from the cursor."""
        cursor = self.cursor if cursor is None else cursor
        n = self.p.n
        parts = []
        if focus is not None:
            lo, hi = max(1, focus[0]), min(n - 1, focus[1])
            if hi >= lo:
                parts.append(np.arange(lo, hi + 1, dtype=np.int64))
        head = sum(q.size for q in parts)
        parts.append((np.arange(n - 1, dtype=np.int64) + (cursor - 1)) % (n - 1) + 1)
        return np.concatenate(parts), head

    def advanced(self, cursor, head, index):
        return int((cursor - 1 + max(0, index - head)) % (self.p.n - 1) + 1)

    def descend(self, s, deadline, focus=None, max_rounds=50):
        """Repeat rounds of moves until a round finds nothing or time runs out. Returns the total gain."""
        before = s.objective
        first_focus = focus
        for _ in range(max_rounds):
            if time.perf_counter() >= deadline:
                break
            improved = self.flips(s, deadline) > 0
            if self.use_swap and time.perf_counter() < deadline:
                improved |= self.swaps(s, deadline) > 0
            if time.perf_counter() < deadline:
                positions, head = self.positions(focus)
                commits, index = self.oropt(s, positions, deadline)
                self.cursor = self.advanced(self.cursor, head, index)
                improved |= commits > 0
            focus = None
            if not improved and time.perf_counter() < deadline:
                improved = self.joint(s, deadline, first_focus)
                first_focus = None
            if not improved:
                break
        return s.objective - before
