"""Objective E = M*H + S: an independent full validator and an incrementally updated timetable state."""

from .instance import P, DAYS, PERIODS_PER_DAY, day_of


def _idle(row):
    occupied = [s for s, n in enumerate(row) if n > 0]
    if not occupied:
        return 0
    return occupied[-1] - occupied[0] + 1 - len(occupied)


def evaluate(inst, room, period):
    """Score a complete timetable from scratch. Used to validate every reported result."""
    L = inst.L
    mc = inst.meeting_course
    by_period = [[] for _ in range(P)]
    for m in range(L):
        by_period[period[m]].append(m)

    h_room = h_inst = h_cohort = 0
    for members in by_period:
        for a in range(len(members)):
            ma = members[a]
            ca = mc[ma]
            for b in range(a + 1, len(members)):
                mb = members[b]
                cb = mc[mb]
                h_room += room[ma] == room[mb]
                h_inst += inst.course_instructor[ca] == inst.course_instructor[cb]
                h_cohort += inst.course_conflict[ca][cb]

    h_avail = sum(not inst.instructor_available[inst.course_instructor[mc[m]]][period[m]] for m in range(L))
    h_cap = sum(inst.course_enrollment[mc[m]] > inst.room_capacity[room[m]] for m in range(L))
    h_day = 0
    for ms in inst.course_meeting_ids:
        days = [day_of(period[m]) for m in ms]
        h_day += sum(days[a] == days[b] for a in range(len(days)) for b in range(a + 1, len(days)))

    g = 0
    for k in range(inst.K):
        occ = [0] * P
        for c in inst.cohort_courses[k]:
            for m in inst.course_meeting_ids[c]:
                occ[period[m]] += 1
        for d in range(DAYS):
            g += _idle(occ[d * PERIODS_PER_DAY:(d + 1) * PERIODS_PER_DAY])
    u = sum(period[m] in inst.undesirable_set for m in range(L))
    c_extra = sum(len({room[m] for m in ms}) - 1 for ms in inst.course_meeting_ids)

    h = h_room + h_inst + h_cohort + h_avail + h_cap + h_day
    s = g + u + c_extra
    return {"H": h, "S": s, "E": (inst.s_bound + 1) * h + s,
            "H_room": h_room, "H_inst": h_inst, "H_cohort": h_cohort,
            "H_avail": h_avail, "H_cap": h_cap, "H_day": h_day,
            "G": g, "U": u, "C": c_extra}


class Timetable:
    """Timetable with counters that update H and S in O(meetings per period) per change."""

    def __init__(self, inst, room=None, period=None):
        self.inst = inst
        self.M = inst.s_bound + 1
        L, R, N = inst.L, inst.R, inst.N
        self.room = [None] * L
        self.period = [None] * L
        self.room_occ = [[0] * P for _ in range(R)]
        self.inst_occ = [[0] * P for _ in range(inst.n_instructors)]
        self.members = [set() for _ in range(P)]
        self.course_day = [[0] * DAYS for _ in range(N)]
        self.cohort_occ = [[0] * P for _ in range(inst.K)]
        self.course_room = [dict() for _ in range(N)]
        self.H = 0
        self.S = 0
        self.distinct_rooms = 0
        self.placed = 0
        if room is not None:
            for m in range(L):
                self.add(m, room[m], period[m])

    @property
    def E(self):
        return self.M * self.H + self.S

    def _cohort_idle_change(self, c, d, p, step):
        delta = 0
        lo = d * PERIODS_PER_DAY
        for k in self.inst.course_cohorts[c]:
            row = self.cohort_occ[k]
            before = _idle(row[lo:lo + PERIODS_PER_DAY])
            row[p] += step
            delta += _idle(row[lo:lo + PERIODS_PER_DAY]) - before
        return delta

    def add(self, m, r, p):
        inst = self.inst
        c = inst.meeting_course[m]
        i = inst.course_instructor[c]
        d = day_of(p)
        h = self.room_occ[r][p] + self.inst_occ[i][p]
        conflict = inst.course_conflict[c]
        mc = inst.meeting_course
        h += sum(1 for m2 in self.members[p] if conflict[mc[m2]])
        h += not inst.instructor_available[i][p]
        h += inst.course_enrollment[c] > inst.room_capacity[r]
        h += self.course_day[c][d]
        self.room_occ[r][p] += 1
        self.inst_occ[i][p] += 1
        self.members[p].add(m)
        self.course_day[c][d] += 1
        s = self._cohort_idle_change(c, d, p, 1)
        s += p in inst.undesirable_set
        cr = self.course_room[c]
        if r not in cr:
            cr[r] = 0
            self.distinct_rooms += 1
            if len(cr) > 1:
                s += 1
        cr[r] += 1
        self.H += h
        self.S += s
        self.room[m] = r
        self.period[m] = p
        self.placed += 1

    def remove(self, m):
        inst = self.inst
        r, p = self.room[m], self.period[m]
        c = inst.meeting_course[m]
        i = inst.course_instructor[c]
        d = day_of(p)
        self.room_occ[r][p] -= 1
        self.inst_occ[i][p] -= 1
        self.members[p].discard(m)
        self.course_day[c][d] -= 1
        h = self.room_occ[r][p] + self.inst_occ[i][p]
        conflict = inst.course_conflict[c]
        mc = inst.meeting_course
        h += sum(1 for m2 in self.members[p] if conflict[mc[m2]])
        h += not inst.instructor_available[i][p]
        h += inst.course_enrollment[c] > inst.room_capacity[r]
        h += self.course_day[c][d]
        s = -self._cohort_idle_change(c, d, p, -1)
        s += p in inst.undesirable_set
        cr = self.course_room[c]
        cr[r] -= 1
        if cr[r] == 0:
            del cr[r]
            self.distinct_rooms -= 1
            if len(cr) >= 1:
                s += 1
        self.H -= h
        self.S -= s
        self.room[m] = None
        self.period[m] = None
        self.placed -= 1

    def move(self, m, r, p):
        self.remove(m)
        self.add(m, r, p)

    def swap(self, m1, m2):
        if m1 == m2:
            return
        r1, p1 = self.room[m1], self.period[m1]
        r2, p2 = self.room[m2], self.period[m2]
        self.remove(m1)
        self.remove(m2)
        self.add(m1, r2, p2)
        self.add(m2, r1, p1)

    def meetings_in_violation(self):
        """Meetings involved in at least one hard violation (used by repair)."""
        inst = self.inst
        mc = inst.meeting_course
        bad = []
        for m in range(inst.L):
            r, p = self.room[m], self.period[m]
            c = mc[m]
            i = inst.course_instructor[c]
            if (self.room_occ[r][p] > 1 or self.inst_occ[i][p] > 1
                    or not inst.instructor_available[i][p]
                    or inst.course_enrollment[c] > inst.room_capacity[r]
                    or self.course_day[c][day_of(p)] > 1
                    or any(m2 != m and inst.course_conflict[c][mc[m2]] for m2 in self.members[p])):
                bad.append(m)
        return bad

    def copy_assignment(self):
        return list(self.room), list(self.period)
