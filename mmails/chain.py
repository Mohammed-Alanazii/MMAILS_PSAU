"""One ILS chain: improve the start solution, then repeat kick -> repair -> improve until the chain's deadline.

Building blocks:
  cycle      one 2-opt batch, one flip batch, a segment repack (class B), a best-so-far update, the RECON timer;
  window     32 cycles, plus a TTP descent every 4 windows. A window is "weak" if it gains less than
             1e-4 * max(|f|, profit);
  weak stop  after 2 weak windows in a row: try the TTP descent, else RECON; if neither helps, the phase ends.

The kick (perturbation) always starts from the chain's best solution. The size of the kick window adapts:
it halves after a failed repair and doubles after two easy repairs that found nothing new.
"""
import time

import numpy as np

from .descent import Descent
from .moves import draw_two_opt, flip_batch, local_repack, segment_repack, two_opt_batch
from .packing import EPS, Recon, greedy
from .solution import Workspace, rebuild_route

WINDOW_CYCLES = 32
WEAK_WINDOWS = 2
PRODUCTIVITY = 1e-4
DESCENT_SHARE = 0.5           # the descent may use at most half of the chain's time so far
DESCENT_PERIOD = 4            # windows between two regular descents


class Chain:
    def __init__(self, p, category, label, start, seed, assigned, nn, incumbent):
        self.p, self.category, self.label, self.nn, self.inc = p, category, label, nn, incumbent
        self.started = time.perf_counter()
        self.deadline = min(incumbent.deadline, self.started + assigned)
        self.phase_deadline = None
        self.state = start.clone()      # the working solution
        self.best = start.clone()       # the best solution of this chain
        self.best_updates = 0
        _, self.lam0 = greedy(p, self.state.tour)
        self.floor = min(p.n - 1, 16)   # smallest kick window
        self.cut_window = min(p.n - 1, max(self.floor, int(p.n * 0.125)))
        self.easy_streak = 0
        self.rng = np.random.default_rng(seed)
        self.ws = Workspace(p)
        self.recon = Recon(p, 0.2 * assigned)
        self.descent = None
        self.descent_seconds, self.descent_calls, self.focus, self.since_descent = 0.0, 0, None, 0
        self.saved_active = 0.0
        incumbent.offer(self.best, self.started, f"chain {label}")

    def has_time(self):
        return time.perf_counter() < self.deadline

    def elapsed(self):
        return time.perf_counter() - self.started

    def threshold(self, objective, profit):
        return PRODUCTIVITY * max(abs(objective), abs(profit), 1.0)

    # best solution so far 
    def consider_best(self):
        done = time.perf_counter()
        if not self.has_time() or self.state.objective <= self.best.objective + EPS:
            return False
        self.best = self.state.clone()
        self.best_updates += 1
        self.inc.offer(self.best, done, f"chain {self.label}")
        return True

    def publish(self, cand, done):
        """A RECON candidate finished at time `done`: it becomes the working solution, and the best if better."""
        self.state.restore(cand)
        if cand.objective > self.best.objective + EPS:
            self.best = cand.clone()
            self.best_updates += 1
            self.inc.offer(self.best, done, f"chain {self.label}")

    # local search
    def cycle(self):
        p, s, rng = self.p, self.state, self.rng
        first, second = draw_two_opt(rng, p, self.nn)
        items = rng.integers(0, p.m, size=2048)
        two_opt_batch(p, s, self.ws, first, second, EPS)
        flip_batch(p, s, self.ws, items, EPS)
        if self.category == "B":
            segment_repack(p, s, self.lam0, rng, EPS)
        self.consider_best()
        self.recon.on_cycle_end(self)

    def window(self, phase_deadline):
        before = self.state.objective
        cycles = 0
        while cycles < WINDOW_CYCLES and time.perf_counter() < phase_deadline:
            self.cycle()
            cycles += 1
        if cycles:
            self.since_descent += 1
            if self.since_descent >= DESCENT_PERIOD:
                self.descend(phase_deadline)
        return cycles, self.state.objective - before

    def descend(self, phase_deadline):
        """TTP descent, at most min(2, max(0.05, 2e-4 n)) seconds per call and half of the chain's time."""
        if not self.has_time():
            return False
        now = time.perf_counter()
        if self.descent_calls and self.descent_seconds > DESCENT_SHARE * max(0.0, now - self.started):
            return False
        if self.descent is None:
            self.descent = Descent(self.p, self.nn, self.ws, self.category == "A")
        deadline = min(self.deadline, now + min(2.0, max(0.05, 2e-4 * self.p.n)))
        if phase_deadline is not None:
            deadline = min(deadline, phase_deadline)
        gain = self.descent.descend(self.state, deadline, focus=self.focus)
        self.focus = None
        self.since_descent = 0
        self.descent_calls += 1
        self.descent_seconds += time.perf_counter() - now
        if gain > EPS:
            self.consider_best()
            return True
        return False

    def weak_stop(self, phase_deadline):
        if self.descend(phase_deadline):
            return True
        if not self.recon.may_run() or not self.has_time():
            return False
        return self.recon.maybe(self, phase_deadline)

    # phases 
    def start_phase(self):
        """Improve the start solution until two weak windows, using at most half of the chain's time."""
        self.phase_deadline = end = min(self.started + (self.deadline - self.started) * 0.5, self.deadline)
        weak = 0
        while time.perf_counter() < end:
            ref, ref_profit = self.state.objective, self.state.total_profit
            cycles, gain = self.window(end)
            if not cycles:
                return
            if gain >= self.threshold(ref, ref_profit):
                weak = 0
            else:
                weak += 1
                if weak >= WEAK_WINDOWS:
                    if self.weak_stop(end):
                        weak = 0
                        continue
                    return

    def perturb(self):
        """The kick: swap two neighbouring tour segments of the chain's best (3 cuts inside the kick window),
        then repack the items of the moved cities."""
        p, rng = self.p, self.rng
        n = p.n
        w = min(n - 1, max(3, self.cut_window))
        if w < n - 2:
            start = int(rng.integers(1, n - 2))
            a, b, c = sorted(start + int(v) for v in rng.choice(min(w, n - start), 3, replace=False))
        else:
            a, b, c = sorted(map(int, rng.choice(np.arange(1, n), 3, replace=False)))
        parent = self.best
        s = self.state
        s.restore(parent)
        t = s.tour
        t[:] = np.concatenate((t[:a], t[b:c], t[a:b], t[c:]))
        rebuild_route(p, s)
        local_repack(p, s, a, c, self.lam0, EPS)
        self.focus = (a - 20, c + 20)
        return parent.objective, parent.total_profit, max(0.0, parent.objective - s.objective), self.best_updates

    def repair(self, parent_obj, parent_profit, damage):
        """Local search until the kicked solution is (almost) back at its parent's value, or two weak windows."""
        self.phase_deadline = self.deadline
        cycles0 = 0
        floor = parent_obj - 1e-4 * max(abs(parent_obj), abs(parent_profit), 1.0)
        weak = 0
        recovered = self.state.objective >= floor
        while not recovered and self.has_time():
            ref, ref_profit = self.state.objective, self.state.total_profit
            cycles, gain = self.window(self.deadline)
            cycles0 += cycles
            if not cycles:
                break
            weak = 0 if gain >= self.threshold(ref, ref_profit) else weak + 1
            recovered = self.state.objective >= floor
            if weak >= WEAK_WINDOWS:
                if self.weak_stop(None):
                    recovered = self.state.objective >= floor
                    if not recovered:
                        weak = 0
                        continue
                break
        residual = max(0.0, parent_obj - self.state.objective)
        repaired = 1.0 if damage <= EPS else max(0.0, min(1.0, 1.0 - residual / damage))
        if recovered:
            return "easy" if cycles0 <= WINDOW_CYCLES else "hard"
        if self.has_time() and repaired >= 0.95 and residual <= 0.01 * max(abs(parent_obj), 1.0):
            return "accepted"
        return "failed" if self.has_time() else "incomplete"

    def adapt(self, outcome, updates_before):
        """Halve the kick window after a failed repair; double it after two easy repairs with no new best."""
        if outcome == "failed":
            self.cut_window = max(self.floor, int(self.cut_window * 0.5))
            self.easy_streak = 0
        elif outcome == "easy" and self.best_updates <= updates_before:
            self.easy_streak += 1
            if self.easy_streak >= 2:
                self.cut_window = min(self.p.n - 3, max(3, int(self.cut_window * 2.0)))
                self.easy_streak = 0
        else:
            self.easy_streak = 0

    def improve(self):
        self.phase_deadline = self.deadline
        weak = 0
        while self.has_time():
            ref, ref_profit = self.state.objective, self.state.total_profit
            cycles, gain = self.window(self.deadline)
            if not cycles:
                return
            if gain >= self.threshold(ref, ref_profit):
                weak = 0
            else:
                weak += 1
                if weak >= WEAK_WINDOWS:
                    if self.weak_stop(None):
                        weak = 0
                        continue
                    return

    def outer_loop(self):
        while self.has_time():
            parent_obj, parent_profit, damage, updates = self.perturb()
            outcome = self.repair(parent_obj, parent_profit, damage)
            self.adapt(outcome, updates)
            if outcome in ("easy", "hard", "accepted"):
                self.improve()
            elif outcome == "incomplete":
                break

    # life cycle
    def explore(self):
        """RECON on the start, the start phase, then ILS until the chain's deadline."""
        self.recon.maybe(self)
        self.start_phase()
        self.outer_loop()
        self.phase_deadline = None
        self.saved_active = time.perf_counter() - self.started

    def resume(self, allowance, until):
        """Continue this chain from its best solution until `until`.
        It keeps its random generator, kick window and RECON timer."""
        now = time.perf_counter()
        self.started = now - self.saved_active
        self.deadline = min(self.inc.deadline, until)
        self.phase_deadline = None
        self.recon.allowance = max(self.recon.spent, allowance)
        self.state.restore(self.best)
        self.outer_loop()
