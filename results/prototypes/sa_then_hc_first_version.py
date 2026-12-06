"""Scratch prototype 2: anneal while infeasible, hill-climb once feasible (two-stage), vs HC / SA / GA."""
import json, math, os, random, sys, time
from multiprocessing import Pool

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, REPO)
from timetabling.instance import Instance
from timetabling.score import Timetable, evaluate
from timetabling.sa import run_sa, run_hc, _propose, initial_temperature
from timetabling.ga import run_ga

PARAMS = json.load(open(os.path.join(REPO, "results", "selected_params.json")))


def run_two_stage(inst, init_room, init_period, budget, seed, accept_rate, final_ratio):
    """Simulated annealing while the current timetable has hard violations; pure descent once it is feasible."""
    start = time.process_time()
    deadline = start + budget
    rng = random.Random(seed)
    tt = Timetable(inst, init_room, init_period)
    best = {"E": tt.E, "H": tt.H, "S": tt.S, "assign": tt.copy_assignment(),
            "first": 0.0 if tt.H == 0 else None}
    trace = [(0.0, tt.H, tt.S)]

    def observe(now):
        if tt.E < best["E"]:
            now -= start
            best.update(E=tt.E, H=tt.H, S=tt.S, assign=tt.copy_assignment())
            trace.append((now, tt.H, tt.S))
            if tt.H == 0 and best["first"] is None:
                best["first"] = now

    evals, t0 = 0, 0.0
    if tt.H > 0:
        t0, evals = initial_temperature(tt, rng, accept_rate, observe, deadline)
    while True:
        elapsed = time.process_time() - start
        if elapsed >= budget:
            break
        h0, e0 = tt.H, tt.E
        undo = _propose(tt, rng)
        de = tt.E - e0
        now = time.process_time()
        if now > deadline:
            break
        evals += 1
        if de <= 0:
            ok = True
        elif h0 == 0:
            ok = False                      # stage 2: feasible, accept only non-worsening moves
        else:
            ok = rng.random() < math.exp(-de / (t0 * final_ratio ** (elapsed / budget)))
        if ok:
            observe(now)
        else:
            undo()
    room, period = best["assign"]
    return {"room": room, "period": period, "H": best["H"], "S": best["S"], "E": best["E"],
            "evals": evals, "first_feasible_time": best["first"], "trace": trace}


def one(job):
    instance_id, method, seed, budget = job
    inst = Instance.load(os.path.join(REPO, "data", "instances", "test", instance_id + ".json"))
    start = json.load(open(os.path.join(REPO, "data", "instances", "test", instance_id + ".greedy.json")))
    r0, p0 = start["room"], start["period"]
    if method == "HC":
        res = run_hc(inst, r0, p0, budget, seed)
    elif method == "SA":
        res = run_sa(inst, r0, p0, budget, seed, **PARAMS["SA"])
    elif method == "GA":
        res = run_ga(inst, r0, p0, budget, seed, **PARAMS["GA"])
    else:
        res = run_two_stage(inst, r0, p0, budget, seed, **PARAMS["SA"])
    ev = evaluate(inst, res["room"], res["period"])
    assert (ev["H"], ev["S"]) == (res["H"], res["S"]), (instance_id, method)
    return {"instance": instance_id, "method": method, "seed": seed, "budget": budget, "H": ev["H"], "S": ev["S"],
            "L": inst.L, "evals": res["evals"], "first_feasible_time": res["first_feasible_time"]}


if __name__ == "__main__":
    import pandas as pd
    budgets = [float(b) for b in sys.argv[2].split(",")]
    inst = pd.read_csv(os.path.join(REPO, "results", "instances.csv"))
    test = inst[inst["split"] == "test"]["instance"].tolist()
    jobs = [(i, m, s, b) for b in budgets for m in ("HC", "SA", "GA", "TWO") for i in test for s in (0, 1, 2)]
    random.Random(0).shuffle(jobs)
    with Pool(6) as pool:
        out = pd.DataFrame(pool.map(one, jobs, chunksize=4))
    out.to_csv(sys.argv[1], index=False)
    print("done", len(out))
