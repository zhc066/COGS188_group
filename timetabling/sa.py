"""Simulated annealing, its hill-climbing ablation (same moves, accept only if dE <= 0), and a
two-stage variant that anneals while the timetable has hard violations and descends once it is feasible."""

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


def initial_temperature(tt, rng, accept_rate, observe, deadline, keep_feasible=False):
    """T0 from worsening moves that leave H unchanged, so that exp(-median/T0) = accept_rate.

    Every sampled timetable is passed to observe() before the move is undone, so a better
    timetable seen while calibrating still counts as found within the budget. With keep_feasible,
    the first sampled timetable without hard violations is kept instead of undone and sampling stops."""
    deltas = []
    samples = 0
    for _ in range(T0_SAMPLES):
        if time.process_time() >= deadline:
            break
        h0, e0 = tt.H, tt.E
        undo = _propose(tt, rng)
        energy = tt.E
        now = time.process_time()
        if now > deadline:
            undo()
            break
        samples += 1
        observe(now)
        if keep_feasible and tt.H == 0:
            # Hand-off for the two-stage search: the caller descends from here and never uses a temperature.
            return 0.0, samples
        if tt.H == h0 and energy > e0:
            deltas.append(energy - e0)
        undo()
    if not deltas:
        return FALLBACK_T0, samples
    return -statistics.median(deltas) / math.log(accept_rate), samples


def run_sa(inst, init_room, init_period, budget, seed, accept_rate=0.5, final_ratio=0.01, hill_climb=False,
           descend_when_feasible=False):
    """Local search from a given timetable for `budget` seconds of process CPU time.

    The two flags select the acceptance rule for a worsening move (dE > 0):
    - neither flag: simulated annealing, accept with probability exp(-dE / T);
    - hill_climb: never accept (run_hc);
    - descend_when_feasible: anneal while the current timetable has hard violations and never accept once
      it has none (run_sa_hc).
    Moves with dE <= 0 are always accepted. Returns the best timetable seen, the number of candidates
    scored within the budget, the time of the first feasible timetable, and the trace of improvements."""
    start = time.process_time()
    rng = random.Random(seed)
    tt = Timetable(inst, init_room, init_period)
    best = {"E": tt.E, "H": tt.H, "S": tt.S, "assign": tt.copy_assignment(),
            "first_feasible": 0.0 if tt.H == 0 else None}
    trace = [(0.0, tt.H, tt.S)]

    def observe(now):
        """Keep the current timetable if it is the best so far and was reached within the budget."""
        if tt.E < best["E"]:
            now -= start
            best.update(E=tt.E, H=tt.H, S=tt.S, assign=tt.copy_assignment())
            trace.append((now, tt.H, tt.S))
            if tt.H == 0 and best["first_feasible"] is None:
                best["first_feasible"] = now

    evals = 0
    t0 = 0.0
    if not hill_climb and not (descend_when_feasible and tt.H == 0):
        t0, evals = initial_temperature(tt, rng, accept_rate, observe, start + budget,
                                        keep_feasible=descend_when_feasible)

    accepted = {"hard": 0, "soft": 0}
    worsening = {"hard": 0, "soft": 0}
    while True:
        elapsed = time.process_time() - start
        if elapsed >= budget:
            break
        temp = t0 * final_ratio ** (elapsed / budget)
        h0, e0 = tt.H, tt.E
        undo = _propose(tt, rng)
        de = tt.E - e0
        now = time.process_time()
        if now > start + budget:
            break
        evals += 1
        if de <= 0:
            ok = True
        elif hill_climb or (descend_when_feasible and h0 == 0):
            ok = False  # also keeps temp out of the division below when calibration handed off with T0 = 0
        else:
            kind = "hard" if tt.H != h0 else "soft"
            worsening[kind] += 1
            ok = rng.random() < math.exp(-de / temp)
            accepted[kind] += ok
        if ok:
            observe(now)
        else:
            undo()

    room, period = best["assign"]
    return {"room": room, "period": period, "H": best["H"], "S": best["S"], "E": best["E"],
            "evals": evals, "first_feasible_time": best["first_feasible"], "trace": trace, "T0": t0,
            "accept_rate_hard": accepted["hard"] / worsening["hard"] if worsening["hard"] else None,
            "accept_rate_soft": accepted["soft"] / worsening["soft"] if worsening["soft"] else None}


def run_hc(inst, init_room, init_period, budget, seed):
    return run_sa(inst, init_room, init_period, budget, seed, hill_climb=True)


def run_sa_hc(inst, init_room, init_period, budget, seed, accept_rate=0.5, final_ratio=0.01):
    """Two-stage search: simulated annealing while the current timetable has hard violations,
    hill climbing (accept only if dE <= 0) from the first feasible timetable onward.

    A feasible start is hill climbing from the first move. Because M outweighs any preference
    change, descent never re-enters infeasibility, so the switch happens at most once."""
    return run_sa(inst, init_room, init_period, budget, seed, accept_rate=accept_rate,
                  final_ratio=final_ratio, descend_when_feasible=True)
