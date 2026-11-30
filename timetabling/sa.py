"""Simulated annealing and its hill-climbing ablation (same moves, accept only if dE <= 0)."""

import math
import random
import statistics
import time

from .instance import P
from .score import Timetable

FALLBACK_T0 = 2.0
T0_SAMPLES = 300


def _propose(tt, rng):
    """Apply a random move (relocate one meeting) or swap; return an undo function."""
    inst = tt.inst
    if rng.random() < 0.5 or inst.L < 2:
        m = rng.randrange(inst.L)
        r0, p0 = tt.room[m], tt.period[m]
        tt.move(m, rng.randrange(inst.R), rng.randrange(P))
        return lambda: tt.move(m, r0, p0)
    m1, m2 = rng.sample(range(inst.L), 2)
    tt.swap(m1, m2)
    return lambda: tt.swap(m1, m2)


def initial_temperature(tt, rng, accept_rate):
    """T0 from worsening moves that leave H unchanged, so that exp(-median/T0) = accept_rate."""
    deltas = []
    for _ in range(T0_SAMPLES):
        h0, e0 = tt.H, tt.E
        undo = _propose(tt, rng)
        if tt.H == h0 and tt.E > e0:
            deltas.append(tt.E - e0)
        undo()
    if not deltas:
        return FALLBACK_T0, T0_SAMPLES
    return -statistics.median(deltas) / math.log(accept_rate), T0_SAMPLES


def run_sa(inst, init_room, init_period, budget, seed, accept_rate=0.5, final_ratio=0.01, hill_climb=False):
    start = time.process_time()
    rng = random.Random(seed)
    tt = Timetable(inst, init_room, init_period)
    evals = 0
    t0 = 0.0
    if not hill_climb:
        t0, evals = initial_temperature(tt, rng, accept_rate)

    best_e, best_h, best_s = tt.E, tt.H, tt.S
    best = tt.copy_assignment()
    first_feasible = 0.0 if tt.H == 0 else None
    trace = [(0.0, best_h, best_s)]
    accepted = {"hard": 0, "soft": 0}
    worsening = {"hard": 0, "soft": 0}

    while True:
        elapsed = time.process_time() - start
        if elapsed >= budget:
            break
        frac = elapsed / budget
        temp = t0 * final_ratio ** frac
        for _ in range(200):
            h0, e0 = tt.H, tt.E
            undo = _propose(tt, rng)
            evals += 1
            de = tt.E - e0
            if de <= 0:
                ok = True
            elif hill_climb:
                ok = False
            else:
                kind = "hard" if tt.H != h0 else "soft"
                worsening[kind] += 1
                ok = rng.random() < math.exp(-de / temp)
                accepted[kind] += ok
            if not ok:
                undo()
            elif tt.E < best_e:
                best_e, best_h, best_s = tt.E, tt.H, tt.S
                best = tt.copy_assignment()
                now = time.process_time() - start
                trace.append((now, best_h, best_s))
                if best_h == 0 and first_feasible is None:
                    first_feasible = now

    return {"room": best[0], "period": best[1], "H": best_h, "S": best_s, "E": best_e,
            "evals": evals, "first_feasible_time": first_feasible, "trace": trace, "T0": t0,
            "accept_rate_hard": accepted["hard"] / worsening["hard"] if worsening["hard"] else None,
            "accept_rate_soft": accepted["soft"] / worsening["soft"] if worsening["soft"] else None}


def run_hc(inst, init_room, init_period, budget, seed):
    return run_sa(inst, init_room, init_period, budget, seed, hill_climb=True)
