"""Packing for a fixed tour: a route-aware greedy, and RECON (packing reconstruction inside a chain).

The greedy ranks items by (p_j - lambda * c_j) / w_j, where c_j is the extra rent paid if item j were
carried alone from its city to the end of the tour. It packs items in that order while the score is
positive and the item still fits. Several lambda values are tried and the best plan is kept.
"""
import time

import numpy as np

from .solution import build_solution, reverse

LAMBDAS31 = np.logspace(-1, 2, 31)   # 31 lambda values from 0.1 to 100, used by RECON
EPS = 1e-9                           # smallest gain that counts as an improvement


def solo_cost(p, tour):
    """Extra rent of carrying each item alone to the end of the tour (infinite for items that never pay off)."""
    empty = build_solution(p, tour, np.zeros(p.m, np.int8))
    remaining = np.cumsum(empty.edge_distance[::-1])[::-1][empty.city_pos[p.item_city]]
    weights = p.item_weight.astype(np.float64)
    ok = (p.item_profit > 0) & (p.item_weight <= p.capacity)
    nu = (p.v_max - p.v_min) / p.capacity
    cost = np.full(p.m, np.inf)
    cost[ok] = p.rent * remaining[ok] * (1.0 / (p.v_max - nu * weights[ok]) - 1.0 / p.v_max)
    return weights, cost


def greedy_plan(p, score):
    """Pack items from the highest score down, while the score is positive and the item fits."""
    plan = np.zeros(p.m, np.int8)
    weight = 0
    for j in np.argsort(-score, kind="stable"):
        j = int(j)
        if score[j] <= 0:
            break
        w = int(p.item_weight[j])
        if weight + w <= p.capacity:
            plan[j] = 1
            weight += w
    return plan


def greedy(p, tour, lambdas=(1.0, 2.0, 4.0)):
    """The best greedy packing of a tour over the lambda values: (solution, lambda)."""
    tour = np.ascontiguousarray(tour, np.int32)
    weights, cost = solo_cost(p, tour)
    best = lam = None
    for value in lambdas:
        s = build_solution(p, tour, greedy_plan(p, (p.item_profit - value * cost) / weights))
        if best is None or s.objective > best.objective:
            best, lam = s, float(value)
    return best, lam


def _reserve(longest):
    return max(0.005, 2.0 * longest)


class Recon:
    """Packing reconstruction inside a chain, limited to a time allowance (20 % of the chain's time).

    It packs the current tour greedily with all 31 lambda values, then does the same on the reversed tour,
    then tries the reversed tour with the current plan. Any candidate better than the best so far is used
    at once. A piece of work starts only if twice its longest measured duration still fits. A call that is
    cut short does not mark the tour as done, so it can be tried again later.
    """
    def __init__(self, p, allowance):
        self.p, self.allowance, self.spent = p, float(allowance), 0.0
        self.next_trigger = 60.0
        self.done_key = None
        self.lam_max = self.build_max = self.book_max = 0.0

    def left(self):
        return self.allowance - self.spent

    def may_run(self):
        return self.left() > 0.0

    def maybe(self, chain, phase_deadline=None):
        """Run if the tour changed since the last complete run and time allows. True if it improved."""
        if chain.state.tour.tobytes() == self.done_key or self.left() < _reserve(self.lam_max):
            return False
        return self._run(chain, phase_deadline)

    def on_cycle_end(self, chain):
        """Called after every cycle: runs once after each full minute of chain time."""
        elapsed = chain.elapsed()
        if elapsed < self.next_trigger:
            return
        self.next_trigger = 60.0 * (int(elapsed // 60.0) + 1)
        if self.may_run() and chain.has_time():
            self.maybe(chain, chain.phase_deadline)

    def _run(self, chain, phase_deadline):
        p, clock = self.p, time.perf_counter
        start = clock()
        deadline = min(chain.deadline, start + 20.0, start + max(0.0, self.left()))
        if phase_deadline is not None:
            deadline = min(deadline, phase_deadline)
        tour0, plan0 = chain.state.tour.copy(), chain.state.plan.copy()
        best, improved, stopped = chain.state.objective, False, False

        def offer(cand):
            nonlocal best, improved
            done = clock()
            if done > deadline:
                return False
            if cand.objective > best + EPS:
                chain.publish(cand, done)
                best, improved = cand.objective, True
            return True

        for tour in (tour0, reverse(tour0)):
            weights, cost = solo_cost(p, tour)
            for value in LAMBDAS31:
                if clock() + _reserve(self.lam_max) + _reserve(self.book_max) > deadline:
                    stopped = True
                    break
                t0 = clock()
                cand = self._pack(tour, (p.item_profit - float(value) * cost) / weights, deadline)
                self.lam_max = max(self.lam_max, clock() - t0)
                if cand is None:
                    stopped = True
                    break
                b0 = clock()
                ok = offer(cand)
                self.book_max = max(self.book_max, clock() - b0)
                if not ok:
                    stopped = True
                    break
            if stopped:
                break
        if not stopped:
            if clock() + _reserve(self.build_max) + _reserve(self.book_max) > deadline:
                stopped = True
            else:
                t0 = clock()
                cand = build_solution(p, reverse(tour0), plan0)
                self.build_max = max(self.build_max, clock() - t0)
                b0 = clock()
                stopped = not offer(cand)
                self.book_max = max(self.book_max, clock() - b0)
        if not stopped:
            self.done_key = tour0.tobytes()
        self.spent += clock() - start
        return improved

    def _pack(self, tour, score, deadline):
        """One greedy packing; gives up (returns None) if it cannot finish before the deadline."""
        p, clock = self.p, time.perf_counter
        if clock() >= deadline:
            return None
        order = np.argsort(-score, kind="stable")
        build = _reserve(self.build_max)
        if clock() + build >= deadline:
            return None
        plan = np.zeros(p.m, np.int8)
        weight = 0
        for i, j in enumerate(order):
            if i % 4096 == 0 and clock() >= deadline:
                return None
            j = int(j)
            if score[j] <= 0:
                break
            w = int(p.item_weight[j])
            if weight + w <= p.capacity:
                plan[j] = 1
                weight += w
        if clock() + build >= deadline:
            return None
        return build_solution(p, tour, plan)
