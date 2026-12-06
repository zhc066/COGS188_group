"""Experiment pipeline: instance generation, greedy starts, tuning on development, held-out runs."""

import itertools
import json
import os
import time
from multiprocessing import Pool

import pandas as pd

from .generator import generate
from .greedy import greedy
from .instance import Instance, P
from .score import evaluate

SIZES = (20, 40, 60)
UTILIZATIONS = (0.4, 0.6, 0.8)
N_DEV = 3                   # instances per size x utilization cell
N_TEST = 15
SEEDS = (0, 1, 2)
BUDGET = 1.0                # CPU seconds of search after the shared greedy start
DEV_SEED_BASE = 1_000_000
TEST_SEED_BASE = 2_000_000
GRIDS = {
    "SA": [dict(accept_rate=a, final_ratio=f) for a, f in itertools.product((0.2, 0.5, 0.8), (0.001, 0.01, 0.1))],
    "GA": [dict(pop_size=p, mutation_strength=m) for p, m in itertools.product((10, 30, 60), (1, 3, 6))],
}
WORKERS = max(1, (os.cpu_count() or 2) - 1)


def descriptors(inst):
    pairs = conflicts = 0
    for c in range(inst.N):
        for d in range(c + 1, inst.N):
            pairs += 1
            conflicts += inst.course_conflict[c][d] or inst.course_instructor[c] == inst.course_instructor[d]
    return {
        "L": inst.L, "R": inst.R, "K": inst.K, "u_realized": inst.utilization,
        "conflict_density": conflicts / pairs if pairs else 0.0,
        "mean_availability": sum(map(sum, inst.instructor_available)) / (inst.n_instructors * P),
        "meetings_per_cohort": sum(sum(inst.course_meetings[c] for c in cs) for cs in inst.cohort_courses) / inst.K,
        "rooms_fitting_course": sum(sum(cap >= e for cap in inst.room_capacity) for e in inst.course_enrollment) / inst.N,
    }


def build_instances(root):
    """Generate development and test instances, hidden timetables, and greedy starts."""
    rows = []
    for split, base, count in (("dev", DEV_SEED_BASE, N_DEV), ("test", TEST_SEED_BASE, N_TEST)):
        for n, u in itertools.product(SIZES, UTILIZATIONS):
            for j in range(count):
                seed = base + n * 1000 + int(round(u * 10)) * 100 + j
                inst, hidden, rejections = generate(n, u, seed)
                inst.instance_id = f"{split}_n{n}_u{u}_{j}"
                os.makedirs(os.path.join(root, split), exist_ok=True)
                os.makedirs(os.path.join(root, "hidden"), exist_ok=True)
                inst.save(os.path.join(root, split, inst.instance_id + ".json"))
                with open(os.path.join(root, "hidden", inst.instance_id + ".json"), "w") as f:
                    json.dump({"room": hidden[0], "period": hidden[1]}, f)
                t = time.process_time()
                tt, _ = greedy(inst)
                greedy_time = time.process_time() - t
                ev = evaluate(inst, tt.room, tt.period)
                with open(os.path.join(root, split, inst.instance_id + ".greedy.json"), "w") as f:
                    json.dump({"room": tt.room, "period": tt.period}, f)
                rows.append({"instance": inst.instance_id, "split": split, "n_courses": n, "u_target": u,
                             "seed": seed, "rejections": rejections, "greedy_time": greedy_time,
                             "greedy_H": ev["H"], "greedy_S": ev["S"], **descriptors(inst)})
    return pd.DataFrame(rows)


def _load(root, split, instance_id):
    inst = Instance.load(os.path.join(root, split, instance_id + ".json"))
    with open(os.path.join(root, split, instance_id + ".greedy.json")) as f:
        start = json.load(f)
    return inst, start["room"], start["period"]


def _run_one(job):
    root, split, instance_id, method, seed, params, budget = job
    inst, room0, period0 = _load(root, split, instance_id)
    if method in ("SA", "HC"):
        from .sa import run_sa, run_hc
        res = run_hc(inst, room0, period0, budget, seed) if method == "HC" else \
            run_sa(inst, room0, period0, budget, seed, **params)
    else:
        from .ga import run_ga
        res = run_ga(inst, room0, period0, budget, seed, **params)
    ev = evaluate(inst, res["room"], res["period"])
    assert (ev["H"], ev["S"]) == (res["H"], res["S"]), (instance_id, method)
    return {"instance": instance_id, "method": method, "seed": seed, "budget": budget,
            "params": json.dumps(params, sort_keys=True), "evals": res["evals"],
            "first_feasible_time": res["first_feasible_time"], "L": inst.L,
            **{k: ev[k] for k in ("H", "S", "G", "U", "C")},
            "trace": json.dumps(res["trace"])}


def run_jobs(jobs):
    with Pool(WORKERS) as pool:
        return pd.DataFrame(pool.map(_run_one, jobs, chunksize=1))


def select_config(tuning):
    """Highest mean feasibility; ties by mean S/L on instances where every tied configuration is feasible
    (at least 2 of 3 seeds); remaining ties by the predeclared grid order."""
    t = tuning.assign(feasible=tuning["H"] == 0, SL=tuning["S"] / tuning["L"])
    order = {p: i for i, p in enumerate(t["params"].drop_duplicates())}
    feas = t.groupby("params")["feasible"].mean()
    top = feas[feas == feas.max()].index.tolist()
    per_inst = t.groupby(["params", "instance"])["feasible"].sum().unstack()
    common = per_inst.columns[(per_inst.loc[top] >= 2).all(axis=0)]
    if len(top) > 1 and len(common):
        sub = t[t["params"].isin(top) & t["instance"].isin(common) & t["feasible"]]
        score = sub.groupby(["params", "instance"])["SL"].median().groupby("params").mean()
        best = score.min()
        top = [p for p in top if abs(score.get(p, float("inf")) - best) < 1e-12]
    return min(top, key=order.get)
