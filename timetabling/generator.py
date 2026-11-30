"""Synthetic instance generator with distributions calibrated on public UCSD data (see data/README.md).

Calibration targets (Fall 2025 schedule file and the Classroom Attributes report):
- 68% of lectures meet two days per week, 32% three days (lectures meeting 2-3 days only)
- lecture size: median 50, 90th percentile 196 (lognormal fit, clipped to [10, 400])
- room capacity: median 50, 90th percentile 245, maximum 500 (lognormal fit, clipped to [20, 500])
"""

import math
import random

from .instance import Instance, P, DAYS, PERIODS_PER_DAY, day_of

P_TWO_MEETINGS = 789 / (789 + 377)
Z90 = 1.2815515655446004
ENROLL_MU, ENROLL_SIGMA = math.log(50), (math.log(196) - math.log(50)) / Z90
ROOM_MU, ROOM_SIGMA = math.log(50), (math.log(245) - math.log(50)) / Z90
COURSES_PER_INSTRUCTOR = 2.5
COHORT_SIZE = (5, 7)              # courses required by one cohort
COURSES_PER_COHORT_SLOT = 4       # roughly one cohort per four courses
AVAILABILITY_FRACTION = 0.45      # share of the 30 periods each instructor can teach
HIDDEN_RESTARTS = 60
ROOM_RESAMPLES = 200


def _lognormal(rng, mu, sigma, lo, hi):
    return int(min(hi, max(lo, round(rng.lognormvariate(mu, sigma)))))


def _sample_rooms(rng, n_rooms, enrollments):
    """Room inventory; resampled until every course fits at least one room."""
    biggest = max(enrollments)
    for attempt in range(1, ROOM_RESAMPLES + 1):
        caps = [_lognormal(rng, ROOM_MU, ROOM_SIGMA, 20, 500) for _ in range(n_rooms)]
        if max(caps) >= biggest:
            return sorted(caps, reverse=True), attempt
    return None, ROOM_RESAMPLES


def _hidden_timetable(rng, n_courses, meetings, instructor, enrollment, cohorts, caps):
    """Randomized greedy placement with restarts satisfying room, instructor, cohort, capacity, distinct-day."""
    cohort_sets = [set(cs) for cs in cohorts]
    order = sorted(range(n_courses), key=lambda c: (-meetings[c], -enrollment[c], rng.random()))
    for _ in range(HIDDEN_RESTARTS):
        room_busy = set()
        inst_busy = set()
        cohort_busy = set()
        placement = {}
        ok = True
        for c in order:
            used_days = set()
            fitting = [r for r, cap in enumerate(caps) if cap >= enrollment[c]]
            for j in range(meetings[c]):
                options = []
                for p in range(P):
                    if day_of(p) in used_days or (instructor[c], p) in inst_busy:
                        continue
                    if any((k, p) in cohort_busy for k in cohort_sets[c]):
                        continue
                    for r in fitting:
                        if (r, p) not in room_busy:
                            options.append((r, p))
                if not options:
                    ok = False
                    break
                r, p = rng.choice(options)
                room_busy.add((r, p))
                inst_busy.add((instructor[c], p))
                for k in cohort_sets[c]:
                    cohort_busy.add((k, p))
                used_days.add(day_of(p))
                placement[(c, j)] = (r, p)
            if not ok:
                break
        if ok:
            return placement
        rng.shuffle(order)
        order.sort(key=lambda c: -meetings[c])
    return None


def generate(n_courses, target_u, seed, max_attempts=50):
    """Return (instance, hidden placement, rejections). Raises if no feasible instance is found."""
    rng = random.Random(seed)
    rejections = 0
    for _ in range(max_attempts):
        meetings = [2 if rng.random() < P_TWO_MEETINGS else 3 for _ in range(n_courses)]
        L = sum(meetings)
        n_rooms = max(1, round(L / (target_u * P)))
        enrollment = [_lognormal(rng, ENROLL_MU, ENROLL_SIGMA, 10, 400) for _ in range(n_courses)]
        caps, _ = _sample_rooms(rng, n_rooms, enrollment)
        if caps is None:
            rejections += 1
            continue

        n_inst = max(1, round(n_courses / COURSES_PER_INSTRUCTOR))
        instructor = [c % n_inst for c in range(n_courses)]
        rng.shuffle(instructor)

        n_cohorts = max(2, round(n_courses / COURSES_PER_COHORT_SLOT))
        cohorts = [[] for _ in range(n_courses)]
        for k in range(n_cohorts):
            for c in rng.sample(range(n_courses), rng.randint(*COHORT_SIZE)):
                cohorts[c].append(k)
        for c in range(n_courses):
            if not cohorts[c]:
                cohorts[c].append(rng.randrange(n_cohorts))

        hidden = _hidden_timetable(rng, n_courses, meetings, instructor, enrollment, cohorts, caps)
        if hidden is None:
            rejections += 1
            continue

        n_avail = round(AVAILABILITY_FRACTION * P)
        available = []
        for i in range(n_inst):
            must = {p for (c, _), (_, p) in hidden.items() if instructor[c] == i}
            extra = [p for p in range(P) if p not in must]
            rng.shuffle(extra)
            chosen = must | set(extra[:max(0, n_avail - len(must))])
            available.append([p in chosen for p in range(P)])

        inst = Instance(instance_id=f"n{n_courses}_u{target_u}_s{seed}", seed=seed, n_courses=n_courses,
                        target_u=target_u, course_meetings=meetings, course_instructor=instructor,
                        course_enrollment=enrollment, course_cohorts=cohorts, room_capacity=caps,
                        instructor_available=available, n_instructors=n_inst, n_cohorts=n_cohorts)
        room = [None] * inst.L
        period = [None] * inst.L
        for c in range(n_courses):
            for j, m in enumerate(inst.course_meeting_ids[c]):
                room[m], period[m] = hidden[(c, j)]
        return inst, (room, period), rejections
    raise RuntimeError(f"no feasible instance for n={n_courses}, u={target_u}, seed={seed}")
