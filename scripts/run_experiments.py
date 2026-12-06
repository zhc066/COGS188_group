"""Run the main experiment: python scripts/run_experiments.py [--stage instances|tune|test|all]

Generates the development and test instances, tunes on the development instances, and runs the held-out
comparison. A rerun overwrites the archived instances and results and will not reproduce them exactly,
because the search budget is CPU time (see README.md, Reproduce)."""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from timetabling import experiment as X  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
INSTANCES = os.path.join(ROOT, "data", "instances")
RESULTS = os.path.join(ROOT, "results")


def stage_instances():
    df = X.build_instances(INSTANCES)
    df.to_csv(os.path.join(RESULTS, "instances.csv"), index=False)
    print(df.groupby(["split", "n_courses", "u_target"])[["greedy_H", "rejections"]]
          .agg({"greedy_H": lambda h: (h == 0).mean(), "rejections": "sum"}))


def stage_tune(methods=None):
    inst = pd.read_csv(os.path.join(RESULTS, "instances.csv"))
    dev = inst[inst["split"] == "dev"]["instance"]
    path = os.path.join(RESULTS, "selected_params.json")
    chosen = json.load(open(path)) if os.path.exists(path) else {}
    for method, grid in X.GRIDS.items():
        if methods and method not in methods:
            continue
        jobs = [(INSTANCES, "dev", i, method, s, p, X.BUDGET) for p in grid for i in dev for s in X.SEEDS]
        tuning = X.run_jobs(jobs)
        tuning.drop(columns="trace").to_csv(os.path.join(RESULTS, f"tuning_{method}.csv"), index=False)
        chosen[method] = json.loads(X.select_config(tuning))
        print(method, "selected", chosen[method])
    with open(os.path.join(RESULTS, "selected_params.json"), "w") as f:
        json.dump(chosen, f, indent=1)


def stage_test():
    inst = pd.read_csv(os.path.join(RESULTS, "instances.csv"))
    test = inst[inst["split"] == "test"]["instance"]
    with open(os.path.join(RESULTS, "selected_params.json")) as f:
        chosen = json.load(f)
    params = {"SA": chosen["SA"], "HC": {}, "GA": chosen["GA"]}
    jobs = [(INSTANCES, "test", i, m, s, params[m], X.BUDGET) for m in ("SA", "HC", "GA") for i in test for s in X.SEEDS]
    X.run_jobs(jobs).to_csv(os.path.join(RESULTS, "runs.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["instances", "tune", "test", "all"])
    ap.add_argument("--methods", nargs="*", help="tuning only: subset of SA GA")
    args = ap.parse_args()
    stage = args.stage
    os.makedirs(RESULTS, exist_ok=True)
    for name, fn in (("instances", stage_instances), ("tune", lambda: stage_tune(args.methods)), ("test", stage_test)):
        if stage in (name, "all"):
            fn()
