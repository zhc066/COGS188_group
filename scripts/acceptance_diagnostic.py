"""Acceptance rates of the selected annealing setting: python scripts/acceptance_diagnostic.py

The held-out runs did not record how often each kind of worsening move was accepted. This reruns the
frozen annealing setting on the 27 development instances (three seeds, one CPU second each) and saves the
rates that run_sa reports: moves that increase the hard-violation count H, and moves that leave H unchanged.
About half a minute with four workers. Writes results/acceptance_diagnostic.csv.
"""

import json
import os
import platform
import random
import sys
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from timetabling.experiment import BUDGET, SEEDS, _load  # noqa: E402
from timetabling.sa import run_sa  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
INSTANCES = os.path.join(ROOT, "data", "instances")
RESULTS = os.path.join(ROOT, "results")


def one(job):
    instance_id, seed, params = job
    inst, room, period = _load(INSTANCES, "dev", instance_id)
    res = run_sa(inst, room, period, BUDGET, seed, **params)
    return {"instance": instance_id, "seed": seed, "budget": BUDGET, "H": res["H"], "S": res["S"],
            "evals": res["evals"], "T0": res["T0"], "accept_rate_hard": res["accept_rate_hard"],
            "accept_rate_soft": res["accept_rate_soft"], "python": platform.python_version(),
            "platform": platform.platform()}


if __name__ == "__main__":
    with open(os.path.join(RESULTS, "selected_params.json")) as f:
        params = json.load(f)["SA"]
    dev = pd.read_csv(os.path.join(RESULTS, "instances.csv")).query("split == 'dev'")["instance"]
    jobs = [(i, s, params) for i in dev for s in SEEDS]
    random.Random(188).shuffle(jobs)
    with Pool(4) as pool:
        rows = pd.DataFrame(pool.map(one, jobs, chunksize=1)).sort_values(["instance", "seed"])
    rows.to_csv(os.path.join(RESULTS, "acceptance_diagnostic.csv"), index=False)
    print(len(rows), "runs; moves that raise H accepted in", int((rows["accept_rate_hard"].fillna(0) > 0).sum()),
          "runs; median acceptance of H-neutral worsening moves", round(rows["accept_rate_soft"].median(), 4))
