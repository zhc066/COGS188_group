# Prototype runs behind the follow-up experiment

These are the exploratory runs that led to the two-stage search. They are kept so the path to the
follow-up experiment is visible. They are not part of the reported method comparisons. The report cites their
repair counts to illustrate variation across machines and sessions and to
describe an exploratory comparison of conflict repair followed by hill
climbing with hill climbing alone.

Both ran on the 135 held-out test instances, one CPU second per run, three seeds, on the macOS machine
used for the follow-up, with all methods rerun in the same session.

| File | What was tried | Repaired runs of the 144 infeasible starts |
|---|---|---|
| `min_conflicts_then_hc.py`, `min_conflicts_then_hc_runs.csv` | Repair with a min-conflicts rule over 30 sampled placements, then hill climb (`HYB`) | `HYB` 57, hill climbing 98, annealing 126, genetic algorithm 125 |
| `sa_then_hc_first_version.py`, `sa_then_hc_first_version_runs.csv` | Anneal until feasible, then hill climb (`TWO`), in a first version that undid a feasible timetable found while calibrating the temperature | `TWO` 112, hill climbing 92, annealing 108, genetic algorithm 116 |

The first idea repaired fewer runs than hill climbing and was dropped. The second led to `run_sa_hc` in
`timetabling/sa.py`, which keeps a feasible timetable found during calibration. Because these trials used
the held-out instances, the reported follow-up uses 135 other instances (`data/instances/confirm/`).

A first attempt at the follow-up on those confirmation instances, with budgets of 0.25, 1, and 4 CPU
seconds and the first version of the two-stage search, was stopped before it wrote any results. The
reported follow-up then used the corrected search and the one- and five-second budgets.

The scripts find the repository from their own location and are kept for reference only. Each takes an
output path and a comma-separated list of budgets, for example
`python results/prototypes/sa_then_hc_first_version.py /tmp/runs.csv 1`.
