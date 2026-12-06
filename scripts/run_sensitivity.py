"""Post hoc sensitivity run for the follow-up: python scripts/run_sensitivity.py

The annealing setting was selected for feasibility and rarely improves penalties. This reruns the 135
follow-up instances with a cooler annealing setting from the same tuning grid (target acceptance 0.2,
temperature ratio 0.01), for plain annealing ("SA-cool") and for the two-stage search ("SA-HC-cool"),
and repeats the selected annealing setting ("SA-repeat") as a same-session control. Budgets, seeds,
workers, and job shuffling match scripts/run_extension.py. About 30 minutes with four workers.
Writes results/sensitivity_runs.csv and results/sensitivity_assignments.jsonl.gz.
"""

import gzip
import json
import os
import random
import sys
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from timetabling import extension as X  # noqa: E402
from timetabling.experiment import SEEDS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
INSTANCES = os.path.join(ROOT, "data", "instances")
RESULTS = os.path.join(ROOT, "results")
COOLER = {"accept_rate": 0.2, "final_ratio": 0.01}


def one(job):
    label, method, rest = job[0], job[1], job[2:]
    row, saved = X._run_one((INSTANCES, rest[0], method, rest[1], rest[2], rest[3]))
    row["method"] = saved["method"] = label
    return row, saved


if __name__ == "__main__":
    with open(os.path.join(RESULTS, "selected_params.json")) as f:
        selected = json.load(f)["SA"]
    instances = pd.read_csv(os.path.join(RESULTS, "extension_instances.csv"))["instance"]
    variants = [("SA-cool", "SA", COOLER), ("SA-HC-cool", "SA-HC", COOLER), ("SA-repeat", "SA", selected)]
    jobs = [(label, method, i, s, params, b) for b in X.BUDGETS for label, method, params in variants
            for i in instances for s in SEEDS]
    random.Random(X.JOB_ORDER_SEED).shuffle(jobs)
    with Pool(X.WORKERS) as pool:
        done = pool.map(one, jobs, chunksize=1)
    rows = pd.DataFrame([r for r, _ in done]).sort_values(["budget", "method", "instance", "seed"])
    rows.to_csv(os.path.join(RESULTS, "sensitivity_runs.csv"), index=False)
    with gzip.open(os.path.join(RESULTS, "sensitivity_assignments.jsonl.gz"), "wt") as f:
        for _, a in sorted(done, key=lambda d: (d[1]["budget"], d[1]["method"], d[1]["instance"], d[1]["seed"])):
            f.write(json.dumps(a, separators=(",", ":")) + "\n")
    print(len(rows), "runs written to results/sensitivity_runs.csv")
