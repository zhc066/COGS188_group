"""Scratch prototype: two-stage 'repair, then hill climb' search, compared with HC / SA / GA on one machine."""
import json, os, random, sys, time
from multiprocessing import Pool

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, REPO)
from timetabling.instance import Instance, P
from timetabling.score import Timetable, evaluate
from timetabling.sa import run_sa, run_hc, _propose
from timetabling.ga import run_ga

REPAIR_CANDIDATES = 30


def run_hybrid(inst, init_room, init_period, budget, seed):
    start = time.process_time()
    deadline = start + budget
    rng = random.Random(seed)
    tt = Timetable(inst, init_room, init_period)
    best = {"E": tt.E, "H": tt.H, "S": tt.S, "assign": tt.copy_assignment(),
            "first": 0.0 if tt.H == 0 else None}
    trace = [(0.0, tt.H, tt.S)]
    evals = 0

    def record(now):
        if tt.E < best["E"]:
            best.update(E=tt.E, H=tt.H, S=tt.S, assign=tt.copy_assignment())
            trace.append((now - start, tt.H, tt.S))
            if tt.H == 0 and best["first"] is None:
                best["first"] = now - start

    done = False
    while not done:
        if time.process_time() > deadline:
            break
        if tt.H > 0:
            # stage 1: conflict-directed repair (min-conflicts over sampled placements, sideways allowed)
            m = rng.choice(tt.meetings_in_violation())
            home = (tt.room[m], tt.period[m])
            target, target_e = home, tt.E
            for _ in range(REPAIR_CANDIDATES):
                r, p = rng.randrange(inst.R), rng.randrange(P)
                tt.move(m, r, p)
                now = time.process_time()
                if now > deadline:
                    tt.move(m, *home)
                    done = True
                    break
                evals += 1
                record(now)
                if tt.E < target_e or (tt.E == target_e and rng.random() < 0.5):
                    target, target_e = (r, p), tt.E
                tt.move(m, *home)
            if not done and target != home:
                tt.move(m, *target)
        else:
            # stage 2: hill climbing on preferences (never re-enters infeasibility because M dominates)
            e0 = tt.E
            undo = _propose(tt, rng)
            now = time.process_time()
            if now > deadline:
                break
            evals += 1
            if tt.E <= e0:
                record(now)
            else:
                undo()
    room, period = best["assign"]
    return {"room": room, "period": period, "H": best["H"], "S": best["S"], "E": best["E"],
            "evals": evals, "first_feasible_time": best["first"], "trace": trace}


PARAMS = json.load(open(os.path.join(REPO, "results", "selected_params.json")))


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
        res = run_hybrid(inst, r0, p0, budget, seed)
    ev = evaluate(inst, res["room"], res["period"])
    assert (ev["H"], ev["S"]) == (res["H"], res["S"]), (instance_id, method)
    return {"instance": instance_id, "method": method, "seed": seed, "budget": budget, "H": ev["H"], "S": ev["S"],
            "L": inst.L, "evals": res["evals"], "first_feasible_time": res["first_feasible_time"]}


if __name__ == "__main__":
    import pandas as pd
    budgets = [float(b) for b in sys.argv[2].split(",")]
    inst = pd.read_csv(os.path.join(REPO, "results", "instances.csv"))
    test = inst[inst["split"] == "test"]["instance"].tolist()
    jobs = [(i, m, s, b) for b in budgets for m in ("HC", "SA", "GA", "HYB") for i in test for s in (0, 1, 2)]
    random.Random(0).shuffle(jobs)
    with Pool(6) as pool:
        out = pd.DataFrame(pool.map(one, jobs, chunksize=4))
    out.to_csv(sys.argv[1], index=False)
    print("done", len(out))
