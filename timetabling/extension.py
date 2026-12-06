"""Follow-up experiment: the two-stage search (anneal until feasible, then hill climb) and a longer budget.

Run after the main held-out analysis, on instances disjoint from the development and test sets. Settings
are the ones frozen in results/selected_params.json; the two-stage search reuses the annealing setting.

Analysis plan, fixed before the runs:
- Primary: run-level feasibility of SA-HC minus HC at the one-second budget, with a 95% bootstrap
  interval that resamples instances within each size x utilization cell.
- Secondary: the same difference against SA and GA; preference penalty S/L on instances whose greedy
  start was infeasible and that every search method made feasible in all runs; all of it again at five
  seconds, reported descriptively.
- On greedy-feasible starts SA-HC is hill climbing by construction, so its penalties there are not evidence.
"""

import gzip
import itertools
import json
import os
import platform
import random
import sys
import time
from multiprocessing import Pool

import pandas as pd

from .experiment import SEEDS, SIZES, UTILIZATIONS, N_TEST, descriptors
from .generator import generate
from .greedy import greedy
from .instance import Instance
from .score import evaluate

SPLIT = "confirm"
SEED_BASE = 3_000_000           # development instances use 1_000_000, test instances 2_000_000
BUDGETS = (1.0, 5.0)            # CPU seconds of search after the shared greedy start
METHODS = ("HC", "SA", "GA", "SA-HC")
WORKERS = 4
JOB_ORDER_SEED = 188


def build_instances(root):
    """Generate the confirmation instances, their hidden timetables, and greedy starts."""
    rows = []
    os.makedirs(os.path.join(root, SPLIT), exist_ok=True)
    os.makedirs(os.path.join(root, "hidden"), exist_ok=True)
    for n, u in itertools.product(SIZES, UTILIZATIONS):
        for j in range(N_TEST):
            seed = SEED_BASE + n * 1000 + int(round(u * 10)) * 100 + j
            inst, hidden, rejections = generate(n, u, seed)
            inst.instance_id = f"{SPLIT}_n{n}_u{u}_{j}"
            inst.save(os.path.join(root, SPLIT, inst.instance_id + ".json"))
            with open(os.path.join(root, "hidden", inst.instance_id + ".json"), "w") as f:
                json.dump({"room": hidden[0], "period": hidden[1]}, f)
            t = time.process_time()
            tt, _ = greedy(inst)
            greedy_time = time.process_time() - t
            ev = evaluate(inst, tt.room, tt.period)
            with open(os.path.join(root, SPLIT, inst.instance_id + ".greedy.json"), "w") as f:
                json.dump({"room": tt.room, "period": tt.period}, f)
            rows.append({"instance": inst.instance_id, "split": SPLIT, "n_courses": n, "u_target": u,
                         "seed": seed, "rejections": rejections, "greedy_time": greedy_time,
                         "greedy_H": ev["H"], "greedy_S": ev["S"], **descriptors(inst)})
    return pd.DataFrame(rows)


def _run_one(job):
    root, instance_id, method, seed, params, budget = job
    inst = Instance.load(os.path.join(root, SPLIT, instance_id + ".json"))
    with open(os.path.join(root, SPLIT, instance_id + ".greedy.json")) as f:
        start = json.load(f)
    room0, period0 = start["room"], start["period"]
    if method == "GA":
        from .ga import run_ga
        res = run_ga(inst, room0, period0, budget, seed, **params)
    else:
        from .sa import run_hc, run_sa, run_sa_hc
        if method == "HC":
            res = run_hc(inst, room0, period0, budget, seed)
        else:
            res = (run_sa if method == "SA" else run_sa_hc)(inst, room0, period0, budget, seed, **params)
    ev = evaluate(inst, res["room"], res["period"])
    assert (ev["H"], ev["S"]) == (res["H"], res["S"]), (instance_id, method)
    row = {"instance": instance_id, "method": method, "seed": seed, "budget": budget,
           "params": json.dumps(params, sort_keys=True), "evals": res["evals"],
           "first_feasible_time": res["first_feasible_time"], "L": inst.L,
           **{k: ev[k] for k in ("H", "S", "G", "U", "C")}, "trace": json.dumps(res["trace"])}
    return row, {"instance": instance_id, "method": method, "seed": seed, "budget": budget,
                 "room": res["room"], "period": res["period"]}


def run(root, results, selected):
    """Run every method on every confirmation instance at each budget, in shuffled order."""
    instances = pd.read_csv(os.path.join(results, "extension_instances.csv"))["instance"]
    params = {"HC": {}, "SA": selected["SA"], "GA": selected["GA"], "SA-HC": selected["SA"]}
    jobs = [(root, i, m, s, params[m], b) for b in BUDGETS for m in METHODS for i in instances for s in SEEDS]
    random.Random(JOB_ORDER_SEED).shuffle(jobs)
    with Pool(WORKERS) as pool:
        done = pool.map(_run_one, jobs, chunksize=1)
    rows = pd.DataFrame([r for r, _ in done]).sort_values(["budget", "method", "instance", "seed"])
    rows.to_csv(os.path.join(results, "extension_runs.csv"), index=False)
    with gzip.open(os.path.join(results, "extension_assignments.jsonl.gz"), "wt") as f:
        for _, a in sorted(done, key=lambda d: (d[1]["budget"], d[1]["method"], d[1]["instance"], d[1]["seed"])):
            f.write(json.dumps(a, separators=(",", ":")) + "\n")
    with open(os.path.join(results, "extension_meta.json"), "w") as f:
        json.dump({"python": sys.version.split()[0], "implementation": platform.python_implementation(),
                   "platform": platform.platform(), "machine": platform.machine(),
                   "workers": WORKERS, "budgets": list(BUDGETS), "methods": list(METHODS),
                   "seed_base": SEED_BASE, "job_order_seed": JOB_ORDER_SEED, "params": params}, f, indent=1)
    return rows
