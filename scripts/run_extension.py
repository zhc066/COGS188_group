"""Follow-up experiment on fresh instances: python scripts/run_extension.py [--stage instances|run|all]

Adds the two-stage search (anneal until feasible, then hill climb) and a five-second budget, with every
method rerun on one machine. Uses the settings frozen in results/selected_params.json; nothing is tuned.
About 45 minutes with four workers.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from timetabling import extension as X  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
INSTANCES = os.path.join(ROOT, "data", "instances")
RESULTS = os.path.join(ROOT, "results")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["instances", "run", "all"])
    stage = ap.parse_args().stage
    if stage in ("instances", "all"):
        df = X.build_instances(INSTANCES)
        df.to_csv(os.path.join(RESULTS, "extension_instances.csv"), index=False)
        print(len(df), "confirmation instances; greedy feasible on", int((df["greedy_H"] == 0).sum()))
    if stage in ("run", "all"):
        with open(os.path.join(RESULTS, "selected_params.json")) as f:
            selected = json.load(f)
        runs = X.run(INSTANCES, RESULTS, selected)
        print(len(runs), "runs written to results/extension_runs.csv")
