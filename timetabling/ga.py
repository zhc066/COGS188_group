"""Genetic search with course-level crossover and bounded conflict repair."""

import random
import time
from operator import attrgetter

from .instance import P
from .score import Timetable


def _offspring(inst, parents, rng, tournament, mutation_rate):
    """Cross two tournament winners by course, then mutate individual meetings."""
    a, b = (min(rng.choices(parents, k=tournament), key=attrgetter("E")) for _ in range(2))
    room, period = a.copy_assignment()
    for meetings in inst.course_meeting_ids:
        if rng.getrandbits(1):
            for m in meetings:
                room[m], period[m] = b.room[m], b.period[m]
    for m in range(inst.L):
        if rng.random() < mutation_rate:
            room[m], period[m] = rng.randrange(inst.R), rng.randrange(P)
    return room, period


def _repair(tt, rng, steps, deadline, score):
    """Try 20 placements per conflicted meeting, keeping the best seen in each step."""
    for _ in range(steps):
        if tt.H == 0 or time.process_time() >= deadline:
            break
        m = rng.choice(tt.meetings_in_violation())
        original = tt.room[m], tt.period[m]
        best, best_e = original, tt.E
        for _ in range(20):
            if time.process_time() >= deadline:
                break
            r, p = rng.randrange(tt.inst.R), rng.randrange(P)
            tt.move(m, r, p)
            e = score(tt)
            tt.move(m, *original)
            if e < best_e:
                best, best_e = (r, p), e
        if best != original:
            tt.move(m, *best)


def run_ga(inst, init_room, init_period, budget, seed, pop_size=30, mutation_strength=3,
           repair_steps=None, tournament=3, elite=2):
    """Search for a lower-energy timetable within a CPU-time budget in seconds."""
    start = time.process_time()
    deadline = start + budget
    if pop_size < 1 or tournament < 1 or elite < 0:
        raise ValueError("pop_size and tournament must be positive and elite nonnegative")
    if repair_steps is None:
        repair_steps = max(5, inst.L // 10)
    rng = random.Random(seed)
    mutation_rate = min(1.0, mutation_strength / max(1, inst.L))
    initial = Timetable(inst, init_room, init_period)
    best_room, best_period = initial.room, initial.period
    best_e = initial.E
    trace = [(0.0, initial.H, initial.S)]
    evals = 0

    def score(tt):
        """Count a new individual or repair trial and snapshot any improvement."""
        nonlocal evals, best_e, best_room, best_period
        e = tt.E
        now = time.process_time()
        if now > deadline:
            return float("inf")
        evals += 1
        if e < best_e:
            best_e = e
            best_room, best_period = tt.copy_assignment()
            trace.append((now - start, tt.H, tt.S))
        return e

    parents = []
    population = [initial]
    while time.process_time() < deadline:
        if len(population) == pop_size:
            if elite >= pop_size:
                break
            parents = population
            population = sorted(parents, key=attrgetter("E"))[:elite]
        if parents:
            room, period = _offspring(inst, parents, rng, tournament, mutation_rate)
        else:
            room = [rng.randrange(inst.R) for _ in range(inst.L)]
            period = [rng.randrange(P) for _ in range(inst.L)]
        if time.process_time() >= deadline:
            break
        child = Timetable(inst, room, period)
        score(child)
        _repair(child, rng, repair_steps, deadline, score)
        population.append(child)

    _, h, s = trace[-1]
    first_feasible = next((t for t, h, _ in trace if h == 0), None)
    return {"room": best_room, "period": best_period, "H": h, "S": s, "E": best_e,
            "evals": evals, "first_feasible_time": first_feasible, "trace": trace}
