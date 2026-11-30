import unittest
from unittest.mock import Mock, patch

from timetabling import ga, sa
from timetabling.instance import Instance, P
from timetabling.score import Timetable, evaluate


class CutoffTests(unittest.TestCase):
    def setUp(self):
        self.inst = Instance("cutoff", 0, 1, 0.4, [1], [0], [1], [[]], [2],
                             [[False] + [True] * (P - 1)], 1, 0)
        self.now = 0.0

    def clock(self):
        return self.now

    def check_result(self, result, evals):
        self.assertEqual(result["evals"], evals)
        self.assertEqual(result["period"], [5])
        self.assertEqual(result["trace"], [(0.0, 1, 1), (0.99, 0, 1)])
        self.assertEqual(result["first_feasible_time"], 0.99)
        score = evaluate(self.inst, result["room"], result["period"])
        for key in ("H", "S", "E"):
            self.assertEqual(result[key], score[key])

    def test_local_search_cutoff(self):
        for phase in ("calibration", "annealing", "hill climbing"):
            with self.subTest(phase=phase):
                self.now = 0.0
                trials = iter([(0.99, 5), (1.01, 1)])

                def propose(tt, rng):
                    old = tt.period[0]
                    self.now, period = next(trials)
                    tt.move(0, 0, period)
                    return lambda: tt.move(0, 0, old)

                with (
                    patch.object(sa.time, "process_time", self.clock),
                    patch.object(sa, "_propose", propose),
                    patch.object(sa, "T0_SAMPLES", 300 if phase == "calibration" else 0),
                ):
                    result = sa.run_sa(self.inst, [0], [0], 1, 0,
                                       hill_climb=phase == "hill climbing")
                self.check_result(result, 1)

    def test_repair_cutoff(self):
        # Initial child uses period 0. Repair evaluates period 5 on time and 1 late.
        rng = Mock()
        rng.randrange.side_effect = [0, 0, 0, 5, 0, 1]
        rng.choice.return_value = 0
        move = Timetable.move

        def timed_move(tt, meeting, room, period):
            move(tt, meeting, room, period)
            if period == 5:
                self.now = max(self.now, 0.99)
            elif period == 1:
                self.now = 1.01

        with (
            patch.object(ga.time, "process_time", self.clock),
            patch.object(ga.random, "Random", return_value=rng),
            patch.object(Timetable, "move", timed_move),
        ):
            result = ga.run_ga(self.inst, [0], [0], 1, 0)
        self.check_result(result, 2)

    def test_child_scored_at_or_after_deadline(self):
        for completion, expected_evals in [(1.0, 1), (1.01, 0)]:
            with self.subTest(completion=completion):
                self.now = 0.0
                rng = Mock()
                rng.randrange.side_effect = [0, 1]

                def construct(inst, room, period):
                    child = Timetable(inst, room, period)
                    if period == [1]:
                        self.now = completion
                    return child

                with (
                    patch.object(ga.time, "process_time", self.clock),
                    patch.object(ga.random, "Random", return_value=rng),
                    patch.object(ga, "Timetable", construct),
                ):
                    result = ga.run_ga(self.inst, [0], [0], 1, 0)
                self.assertEqual(result["evals"], expected_evals)
                self.assertEqual(result["period"], [expected_evals])
                self.assertEqual(len(result["trace"]), 1 + expected_evals)
