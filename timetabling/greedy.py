"""Greedy construction with dynamic minimum-remaining-values ordering."""

from .instance import P, day_of
from .score import Timetable


def _period_ok(tt, c, i, p):
    inst = tt.inst
    if not inst.instructor_available[i][p] or tt.inst_occ[i][p] or tt.course_day[c][day_of(p)]:
        return False
    return not any(tt.cohort_occ[k][p] for k in inst.course_cohorts[c])


def _free_rooms(tt, p, enrollment):
    return [r for r in range(tt.inst.R) if not tt.room_occ[r][p] and tt.inst.room_capacity[r] >= enrollment]


def _pick_room(tt, c, rooms):
    """Reuse a room the course already uses; otherwise the smallest room that fits (best fit)."""
    used = tt.course_room[c]
    for r in rooms:
        if r in used:
            return r
    return min(rooms, key=lambda r: tt.inst.room_capacity[r])


def greedy(inst):
    tt = Timetable(inst)
    mc = inst.meeting_course
    degree = []
    for m in range(inst.L):
        c = mc[m]
        i = inst.course_instructor[c]
        degree.append(sum(1 for m2 in range(inst.L) if m2 != m and (
            inst.course_instructor[mc[m2]] == i or inst.course_conflict[c][mc[m2]])))
    unplaced = set(range(inst.L))
    violations_added = 0

    while unplaced:
        best = None
        for m in unplaced:
            c = mc[m]
            i = inst.course_instructor[c]
            e = inst.course_enrollment[c]
            count = sum(len(_free_rooms(tt, p, e)) for p in range(P) if _period_ok(tt, c, i, p))
            key = (count, -degree[m], m)
            if best is None or key < best[0]:
                best = (key, m)
        m = best[1]
        c = mc[m]
        i = inst.course_instructor[c]
        e = inst.course_enrollment[c]

        choice = None
        for p in range(P):
            if not _period_ok(tt, c, i, p):
                continue
            rooms = _free_rooms(tt, p, e)
            if not rooms:
                continue
            r = _pick_room(tt, c, rooms)
            s0 = tt.S
            tt.add(m, r, p)
            ds = tt.S - s0
            tt.remove(m)
            if choice is None or ds < choice[0]:
                choice = (ds, r, p)

        if choice is None:
            # no violation-free placement: take the placement with the smallest added E
            for p in range(P):
                for r in range(inst.R):
                    e0 = tt.E
                    tt.add(m, r, p)
                    de = tt.E - e0
                    tt.remove(m)
                    if choice is None or de < choice[0]:
                        choice = (de, r, p)
            violations_added += 1

        tt.add(m, choice[1], choice[2])
        unplaced.discard(m)
    return tt, violations_added
