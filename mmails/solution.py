"""One TTP solution: a tour and a packing plan, plus the route arrays that make move checks exact and fast.

Objective:  f = total profit - rent * travel time.
Speed:      v(W) = v_max - (v_max - v_min) * W / capacity, where W is the weight carried on an edge.

Picking up weight slows down every later edge, so a change at tour position i changes the time of all
edges after i. The checks below therefore cost O(n), not O(1), but they are exact. Their sums use
Kahan compensation, so the updated travel time stays equal to a full recomputation.
"""
import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from .problem import dist


@dataclass
class Solution:
    tour: np.ndarray               # city order; tour[0] is the depot
    plan: np.ndarray               # 1 if the item is packed, else 0
    rent: float
    total_weight: int
    total_profit: int
    travel_time: float
    city_pos: np.ndarray           # position of each city in the tour
    city_weight: np.ndarray        # packed weight and profit in each city
    city_profit: np.ndarray
    edge_distance: np.ndarray      # edge i goes from tour[i] to tour[i + 1]
    cumulative_weight: np.ndarray  # weight carried on edge i
    edge_time: np.ndarray

    @property
    def objective(self):
        return float(self.total_profit - self.rent * self.travel_time)

    def clone(self):
        return Solution(self.tour.copy(), self.plan.copy(), self.rent, self.total_weight, self.total_profit,
                        self.travel_time, self.city_pos.copy(), self.city_weight.copy(), self.city_profit.copy(),
                        self.edge_distance.copy(), self.cumulative_weight.copy(), self.edge_time.copy())

    def restore(self, s):
        """Copy solution s into this solution's own arrays (no new memory)."""
        self.tour[:] = s.tour; self.plan[:] = s.plan
        self.total_weight, self.total_profit, self.travel_time = s.total_weight, s.total_profit, s.travel_time
        self.city_pos[:] = s.city_pos; self.city_weight[:] = s.city_weight; self.city_profit[:] = s.city_profit
        self.edge_distance[:] = s.edge_distance; self.cumulative_weight[:] = s.cumulative_weight
        self.edge_time[:] = s.edge_time


class Workspace:
    """Scratch arrays for a move under test. They are copied into the solution only if the move is applied."""
    def __init__(self, problem):
        self.distance = np.empty(problem.n); self.load = np.empty(problem.n, np.int64); self.time = np.empty(problem.n)


def reverse(tour):
    """The same tour driven the other way round, still starting at the depot."""
    return np.r_[tour[0], tour[1:][::-1]].astype(np.int32)


@njit(cache=True, nogil=True)
def speed(load, capacity, v_min, v_max):
    if load == 0:
        return v_max
    if load == capacity:
        return v_min
    return v_min + (v_max - v_min) * ((capacity - load) / capacity)


@njit(cache=True, nogil=True)
def _rebuild(x, y, tour, city_weight, capacity, v_min, v_max, metric, city_pos, edge_distance, cumulative_weight, edge_time):
    load = 0
    total = 0.0
    for e in range(tour.size):
        c = tour[e]
        city_pos[c] = e
        load += city_weight[c]
        cumulative_weight[e] = load
        nxt = tour[(e + 1) % tour.size]
        d = dist(metric, x[c], y[c], x[nxt], y[nxt])
        edge_distance[e] = d
        t = d / speed(load, capacity, v_min, v_max)
        edge_time[e] = t
        total += t
    return total


@njit(cache=True, nogil=True)
def _flip_delta(edge_distance, edge_time, cumulative_weight, start, delta_weight, capacity, v_min, v_max,
                scratch_load, scratch_time):
    """Travel-time change when the weight carried from edge `start` onwards changes by delta_weight."""
    delta = 0.0
    comp = 0.0
    for e in range(start, edge_distance.size):
        load = cumulative_weight[e] + delta_weight
        if load < 0 or load > capacity:
            return 0.0, 1
        t = edge_distance[e] / speed(load, capacity, v_min, v_max)
        if not math.isfinite(t):
            return 0.0, 2
        scratch_load[e] = load
        scratch_time[e] = t
        adj = (t - edge_time[e]) - comp
        upd = delta + adj
        comp = upd - delta - adj
        delta = upd
    return delta, 0


@njit(cache=True, nogil=True)
def _two_opt_delta(x, y, tour, city_weight, edge_distance, edge_time, cumulative_weight, left, right, capacity,
                   v_min, v_max, metric, scratch_distance, scratch_load, scratch_time):
    """Travel-time change of reversing tour[left..right]."""
    start = left - 1
    load = 0 if start == 0 else cumulative_weight[start - 1]
    delta = 0.0
    comp = 0.0
    n = tour.size
    for e in range(start, right + 1):
        if e == start:
            c, nxt = tour[start], tour[right]
            d = dist(metric, x[c], y[c], x[nxt], y[nxt])
        elif e < right:
            old = left + right - e
            c, d = tour[old], edge_distance[old - 1]
        else:
            c, nxt = tour[left], tour[(right + 1) % n]
            d = dist(metric, x[c], y[c], x[nxt], y[nxt])
        w = city_weight[c]
        if w < 0 or w > capacity - load:
            return 0.0, 1
        load += w
        t = d / speed(load, capacity, v_min, v_max)
        if not math.isfinite(t):
            return 0.0, 2
        scratch_distance[e] = d
        scratch_load[e] = load
        scratch_time[e] = t
        adj = (t - edge_time[e]) - comp
        upd = delta + adj
        comp = upd - delta - adj
        delta = upd
    if load != cumulative_weight[right]:
        return 0.0, 3
    return delta, 0


def build_solution(p, tour, plan):
    """A full solution from a tour and a plan; checks that the plan fits in the knapsack."""
    tour = np.ascontiguousarray(tour, np.int32); plan = np.ascontiguousarray(plan, np.int8)
    sel = np.flatnonzero(plan)
    cw = np.zeros(p.n, np.int64); cp = np.zeros(p.n, np.int64)
    np.add.at(cw, p.item_city[sel], p.item_weight[sel]); np.add.at(cp, p.item_city[sel], p.item_profit[sel])
    weight = int(np.sum(p.item_weight[sel], dtype=np.int64))
    assert weight <= p.capacity, "the packing plan is over the knapsack capacity"
    s = Solution(tour, plan, p.rent, weight, int(np.sum(p.item_profit[sel], dtype=np.int64)), 0.0,
                 np.empty(p.n, np.int32), cw, cp, np.empty(p.n), np.empty(p.n, np.int64), np.empty(p.n))
    rebuild_route(p, s)
    return s


def rebuild_route(p, s):
    """Recompute positions, loads and edge times from the tour and the packed weight of each city."""
    s.travel_time = float(_rebuild(p.x, p.y, s.tour, s.city_weight, p.capacity, p.v_min, p.v_max, p.metric_id,
                                   s.city_pos, s.edge_distance, s.cumulative_weight, s.edge_time))


def evaluate_flip(p, s, item, ws):
    """Exact gain of packing or unpacking one item, or None if the result would not fit."""
    bit = 1 - int(s.plan[item])
    sign = 1 if bit else -1
    dw = sign * int(p.item_weight[item]); dp = sign * int(p.item_profit[item])
    if not 0 <= s.total_weight + dw <= p.capacity:
        return None
    start = int(s.city_pos[p.item_city[item]])
    dt, status = _flip_delta(s.edge_distance, s.edge_time, s.cumulative_weight, start, dw, p.capacity, p.v_min,
                             p.v_max, ws.load, ws.time)
    if status:
        return None
    return dp - p.rent * float(dt), bit, dw, dp, float(dt), start


def commit_flip(p, s, item, prop, ws):
    """Apply a flip that evaluate_flip has just checked."""
    _, bit, dw, dp, dt, start = prop
    c = int(p.item_city[item])
    s.plan[item] = bit
    s.city_weight[c] += dw; s.city_profit[c] += dp
    s.cumulative_weight[start:] = ws.load[start:]; s.edge_time[start:] = ws.time[start:]
    s.total_weight += dw; s.total_profit += dp; s.travel_time += dt


def evaluate_two_opt(p, s, left, right, ws):
    """Exact gain of reversing tour[left..right], or None if it is not possible."""
    dt, status = _two_opt_delta(p.x, p.y, s.tour, s.city_weight, s.edge_distance, s.edge_time, s.cumulative_weight,
                                left, right, p.capacity, p.v_min, p.v_max, p.metric_id, ws.distance, ws.load, ws.time)
    if status:
        return None
    return -p.rent * float(dt), float(dt), left, right


def commit_two_opt(s, prop, ws):
    """Apply a reversal that evaluate_two_opt has just checked."""
    _, dt, left, right = prop
    s.tour[left:right + 1] = s.tour[left:right + 1][::-1]
    for q in range(left, right + 1):
        s.city_pos[s.tour[q]] = q
    a = left - 1
    s.edge_distance[a:right + 1] = ws.distance[a:right + 1]
    s.cumulative_weight[a:right + 1] = ws.load[a:right + 1]
    s.edge_time[a:right + 1] = ws.time[a:right + 1]
    s.travel_time += dt
