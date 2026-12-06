"""Recompute the schedule-based calibration figures: python scripts/calibrate.py [path/to/FA25.tsv]

Reads the Fall 2025 schedule file of the UCSD Historical Enrollment Data archive (MIT license) at the
pinned commit cited in the report, or a local copy given as the first argument, and applies the cleaning
rules in data/README.md:

1. keep the lecture ("LE") meetings of each section row;
2. group section rows by course and first listed lecture meeting, so that sections A01, A02, ... that
   share one lecture count once;
3. sum the seat limits of the sections in a group to estimate the lecture's size;
4. count the weekdays in the first listed lecture meeting.

The printed figures are the ones the report and timetabling/generator.py use. The Classroom Attributes
Report is a live page without versions, so its figures (141 rooms, median 50, 90th percentile 245,
maximum 500 seats, as accessed in November 2026) cannot be recomputed from a pinned copy.
"""

import io
import re
import sys
import urllib.request

import pandas as pd

URL = ("https://raw.githubusercontent.com/UCSD-Historical-Enrollment-Data/UCSDHistEnrollData/"
       "67d369e2d767358c33e9c38970af2e4dea447f14/data/schedules/FA25.tsv")
WEEKDAY = re.compile(r"M|Tu|W|Th|F|Sa|Su")
EXPECTED = {"section rows": 6502, "lecture groups": 1519, "two-day lectures": 789, "three-day lectures": 377,
            "median seat limit": 50, "90th percentile seat limit": 196, "99th percentile seat limit": 384,
            "totals of at least 9999": 8, "lectures listing Staff": 126, "lectures with several LE meetings": 44,
            "two-day lectures, all LE meetings": 777, "three-day lectures, all LE meetings": 408}


def weekdays(meeting):
    """Weekday codes of one meeting such as 'LE,TuTh,11:00 - 12:20,PETER 110'."""
    return WEEKDAY.findall(meeting.split(",")[1])


def calibrate(source):
    rows = pd.read_csv(source, sep="\t", dtype=str, keep_default_na=False)
    rows["lectures"] = rows["meetings"].map(lambda m: [x for x in m.split("|") if x.split(",")[0] == "LE"])
    with_lecture = rows[rows["lectures"].map(len) > 0].copy()
    with_lecture["first_lecture"] = with_lecture["lectures"].map(lambda meetings: meetings[0])
    groups = with_lecture.groupby(["subj_course_id", "first_lecture"])
    seats = groups["total_seats"].apply(lambda s: s.astype(int).sum())
    first_days = pd.Series([len(weekdays(first)) for _, first in groups.groups])
    all_days = groups["lectures"].first().map(lambda meetings: len({d for m in meetings for d in weekdays(m)}))
    return {"section rows": len(rows), "lecture groups": groups.ngroups,
            "two-day lectures": int((first_days == 2).sum()), "three-day lectures": int((first_days == 3).sum()),
            "median seat limit": int(seats.median()), "90th percentile seat limit": int(seats.quantile(0.9)),
            "99th percentile seat limit": int(seats.quantile(0.99, interpolation="lower")),
            "totals of at least 9999": int((seats >= 9999).sum()),
            "lectures listing Staff": int((groups["instructor"].first() == "Staff").sum()),
            "lectures with several LE meetings": int((groups["lectures"].first().map(len) > 1).sum()),
            "two-day lectures, all LE meetings": int((all_days == 2).sum()),
            "three-day lectures, all LE meetings": int((all_days == 3).sum())}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        source = sys.argv[1]
    else:
        with urllib.request.urlopen(URL) as response:
            source = io.StringIO(response.read().decode("utf-8"))
    figures = calibrate(source)
    for name, value in figures.items():
        print(f"{name}: {value:,}")
    two, three = figures["two-day lectures"], figures["three-day lectures"]
    print(f"share of two-day lectures among two- and three-day lectures: {two / (two + three):.3f}")
    assert figures == EXPECTED, "the schedule file no longer gives the figures quoted in the report"
    print("all figures match the report")
