"""Problem instance: courses, instructors, cohorts, rooms, and the 5 x 6 weekly grid."""

import json
from dataclasses import dataclass, field, asdict

DAYS = 5
PERIODS_PER_DAY = 6
P = DAYS * PERIODS_PER_DAY
UNDESIRABLE_SLOTS = (0, PERIODS_PER_DAY - 1)  # first and last period of every day


def day_of(period):
    return period // PERIODS_PER_DAY


def slot_of(period):
    return period % PERIODS_PER_DAY


@dataclass
class Instance:
    instance_id: str
    seed: int
    n_courses: int
    target_u: float
    course_meetings: list       # meetings per week for each course
    course_instructor: list     # instructor index for each course
    course_enrollment: list     # students per course
    course_cohorts: list        # list of cohort indices for each course
    room_capacity: list         # capacity of each room
    instructor_available: list  # instructor x period booleans
    n_instructors: int
    n_cohorts: int
    undesirable: list = field(default_factory=lambda: [
        p for p in range(P) if slot_of(p) in UNDESIRABLE_SLOTS])

    def __post_init__(self):
        self.meeting_course = [c for c, k in enumerate(self.course_meetings) for _ in range(k)]
        self.L = len(self.meeting_course)
        self.R = len(self.room_capacity)
        self.N = self.n_courses
        self.K = self.n_cohorts
        self.undesirable_set = frozenset(self.undesirable)
        cohort_sets = [set(cs) for cs in self.course_cohorts]
        # courses conflict when they share at least one cohort (a course always conflicts with itself)
        self.course_conflict = [[c == d or bool(cohort_sets[c] & cohort_sets[d])
                                 for d in range(self.N)] for c in range(self.N)]
        self.cohort_courses = [[c for c in range(self.N) if k in cohort_sets[c]] for k in range(self.K)]
        self.course_meeting_ids = [[] for _ in range(self.N)]
        for m, c in enumerate(self.meeting_course):
            self.course_meeting_ids[c].append(m)

    @property
    def utilization(self):
        return self.L / (self.R * P)

    @property
    def s_bound(self):
        """Upper bound on S: 4 idle periods per cohort-day, L undesirable meetings, L - N extra rooms."""
        return 4 * DAYS * self.K + self.L + (self.L - self.N)

    def to_dict(self):
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(**d)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))
