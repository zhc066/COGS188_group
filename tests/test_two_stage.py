import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

from timetabling import sa
from timetabling.instance import Instance, P
from timetabling.score import Timetable, evaluate

ROOT = Path(__file__).resolve().parents[1] / "data" / "instances" / "test"


class TickingClock:
    """Deterministic stand-in for time.process_time: every call advances by a fixed step."""

    def __init__(self, step):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


def load(name):
    inst = Instance.load(ROOT / f"{name}.json")
    start = json.loads((ROOT / f"{name}.greedy.json").read_text())
    return inst, start["room"], start["period"]


class TwoStageTests(unittest.TestCase):
    def test_calibration_keeps_first_feasible_timetable(self):
        inst = Instance("handoff", 0, 1, 0.4, [1], [0], [1], [[]], [2],
                        [[False] + [True] * (P - 1)], 1, 0)

        def propose(tt, rng):
            tt.move(0, 0, 1)
            return lambda: tt.move(0, 0, 0)

        for keep, final_h, samples in ((True, 0, 1), (False, 1, sa.T0_SAMPLES)):
            with self.subTest(keep_feasible=keep):
                tt = Timetable(inst, [0], [0])
                with patch.object(sa, "_propose", propose):
                    _, used = sa.initial_temperature(tt, random.Random(0), 0.8, lambda now: None,
                                                     float("inf"), keep_feasible=keep)
                self.assertEqual((tt.H, used), (final_h, samples))

    def test_feasible_start_is_hill_climbing(self):
        inst, room, period = load("test_n20_u0.4_0")
        self.assertEqual(evaluate(inst, room, period)["H"], 0)
        results = []
        for run in (sa.run_hc, sa.run_sa_hc):
            with patch.object(sa.time, "process_time", TickingClock(1e-4)):
                results.append(run(inst, room, period, 1.0, 7))
        for key in ("room", "period", "H", "S", "evals", "trace"):
            self.assertEqual(results[0][key], results[1][key])

    def test_no_worsening_move_is_kept_after_feasibility(self):
        inst, room, period = load("test_n20_u0.8_0")
        self.assertGreater(evaluate(inst, room, period)["H"], 0)
        states = []
        propose = sa._propose

        def spy(tt, rng):
            states.append((tt.H, tt.E))
            return propose(tt, rng)

        with patch.object(sa.time, "process_time", TickingClock(2e-5)), patch.object(sa, "_propose", spy):
            result = sa.run_sa_hc(inst, room, period, 1.0, 0, accept_rate=0.8, final_ratio=0.1)
        first = next(i for i, (h, _) in enumerate(states) if h == 0)
        before = [e for _, e in states[:first + 1]]
        self.assertTrue(any(b > a for a, b in zip(before, before[1:])), "no worsening move kept while infeasible")
        after = [e for _, e in states[first:]]
        self.assertTrue(all(h == 0 for h, _ in states[first:]))
        self.assertTrue(all(b <= a for a, b in zip(after, after[1:])))
        self.assertGreater(len(after), 100)
        score = evaluate(inst, result["room"], result["period"])
        self.assertEqual((score["H"], score["S"]), (result["H"], result["S"]))
        self.assertEqual(result["H"], 0)
        self.assertLessEqual(result["E"], after[-1])


if __name__ == "__main__":
    unittest.main()
