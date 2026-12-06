# Data sources and preparation

The generator uses public UCSD records to set three distributions. The Fall 2025 schedule supplies meeting frequency and a proxy for class size. The classroom inventory supplies room capacity. The solvers receive synthetic instances drawn from those distributions.

## Sources

| Source | Records | Available fields |
|---|---|---|
| [UCSD Historical Enrollment Data](https://github.com/UCSD-Historical-Enrollment-Data/UCSDHistEnrollData) (community-maintained, MIT license) | Enrollment snapshots per section and collection time; per-term schedule files in `data/schedules/*.tsv` (e.g., `FA25.tsv`) | Snapshots: `subj_course_id`, `sec_code`, `sec_id`, `enrolled_ct` / `enrolled`, `total`. Schedules: `subj_course_id`, `sec_code`, `sec_id`, `instructor`, `total_seats`, `meetings` (each meeting is `<code>,<days>,<time>,<room>`, e.g., `LE,TuTh,11:00 - 12:20,PETER 110`) |
| [UCSD Classroom Attributes Report](https://facilities.ucsd.edu/NA/ClassroomAttributes/Default.htm?view=ClassroomAttributes) (Facilities Information System; Excel export available) | One record per classroom (161 in the export), of which 141 are Registrar-controlled | Building, room, registrar code, capacity, room type, used / Registrar-controlled indicators |

## What went into the experiments

`python scripts/calibrate.py` downloads the Fall 2025 schedule file at the commit cited in the report, applies the steps below, and recomputes every schedule figure in this section.

The Fall 2025 schedule (`FA25.tsv`) contains 6,502 section rows. Sections such as `COGS 100 A01`, `A02`, and `A03` can repeat the same lecture meeting. Grouping section rows by course and their first listed `LE` meeting gives 1,519 lecture groups. Of these, 789 list two weekdays in that first meeting and 377 list three (77% combined). The generator uses their ratio (68% to 32%) to sample two or three meetings per course. Forty-four lectures list more than one `LE` meeting; counting every listed weekday instead gives 777 and 408 (66% to 34%), so the ratio describes first-listed lecture patterns. Discussions (`DI`), finals (`FI`), one-day lectures, TBA meetings, and four-or-more-day patterns do not set that ratio.

For class size, the final experiment used the sum of section seat limits for each lecture. The median was 50 seats, the 90th percentile was 196, and the 99th percentile was 384 (lower order statistic; 397 with linear interpolation). Eight totals were at least `9999`, and 126 lectures listed `Staff`. The proposal planned to exclude anomalous limits and lectures larger than the largest room. The fit kept them: without the eight totals of at least `9999`, the median stays at 50 and the 90th percentile falls from 196 to 192. Seat limits describe registration policy. Actual enrollment and physical room capacity are separate measurements. The generator fits a lognormal distribution to the median and 90th percentile and limits synthetic enrollments to 10–400 students.

The classroom inventory accessed in November 2026 listed 141 Registrar-controlled rooms, including 97 classrooms, 39 lecture halls, four assembly rooms, and one class laboratory. The median capacity was 50 seats, the 90th percentile was 245, and the largest room seated 500. We used the median and 90th percentile to set the room-capacity distribution and bounded sampled capacities at 20–500 seats. The report is a live page without versions, so these figures cannot be recomputed from a pinned copy; on December 6, 2026 the page listed 139 Registrar-controlled rooms with a capacity (median 50, 90th percentile 246, maximum 500). The inventory and schedule can represent different dates. Each room in a synthetic instance is available in every period.

## Feasibility and sampling

The generator draws rooms before constructing its hidden timetable. If the largest course cannot fit anywhere, it draws another inventory. If it cannot build a feasible instance after its placement attempts, it rejects the attempt. The saved instance summary records rejected generation attempts, meetings per cohort, and the mean number of rooms that fit a course. It does not record individual room-inventory redraws, which the proposal planned to report. The hidden timetable certifies that the accepted instance is feasible. Solvers receive a separately constructed greedy start.

## Enrollment-snapshot plan in the proposal

The proposal described an alternative using actual enrolled counts. To reproduce that plan, choose a quarter and departments with documented coverage. Spring 2022 lacks the needed enrollment fields. Choose one common reference date near the start of instruction and take the latest snapshot at or before that date for each section. Report its age, missing coverage, and source terms. Multiple snapshots of the same section are repeated observations.

Sum the enrolled counts of sections sharing a lecture. Check missing and zero enrollments, anomalous limits, and enrollments above the limit. The `available` field measures open seats. The `total` and `total_seats` fields give registration limits. Treat unknown instructors listed as `Staff` separately and resolve team-taught records before estimating instructor loads. For a new classroom export, normalize room identifiers, deduplicate active teaching rooms, remove zero capacities, and document lectures larger than the largest room. Compare the source and generated distributions to see which classes or rooms the feasibility checks favor.

## Synthetic components

The generator assigns one instructor per 2.5 courses. The proposal planned to estimate instructor teaching load from the schedule; that was not done.

A cohort represents students who need the same courses. Two courses that share a cohort cannot meet at the same time. Each synthetic cohort initially draws five to seven courses. A course left out of all draws joins a randomly selected cohort. Both splits use the same generation rules.

For each instructor, the generator reserves the periods used by the hidden timetable and adds randomly selected periods to reach its availability target. The public schedule only gives observed teaching times. The first and last periods of each synthetic day carry an undesirable-time penalty for every cohort and instructor.

## Time grid

The model uses 30 ordered, equal abstract periods (5 days × 6). UCSD's [standard teaching times](https://blink.ucsd.edu/instructors/courses/schedule-of-classes/times.html) include 50-minute MWF and 80-minute TuTh meetings. In the model, both occupy one period. Each course meets on two or three distinct days, and idle gaps are measured in periods. Accommodating variable meeting lengths would require a different grid.
