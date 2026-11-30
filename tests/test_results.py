import itertools
import json
import unittest
from pathlib import Path

import pandas as pd

from timetabling import experiment


ROOT = Path(__file__).resolve().parents[1] / "results"


class ExperimentResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.instances = pd.read_csv(ROOT / "instances.csv").set_index("instance")
        cls.selected = json.loads((ROOT / "selected_params.json").read_text())

    def check_grid(self, frame, split, methods):
        instances = self.instances[self.instances.split == split].index
        expected = set()
        for method, grid in methods.items():
            params = [json.dumps(p, sort_keys=True) for p in grid]
            expected.update(itertools.product(instances, [method], experiment.SEEDS, params))
        keys = frame[["instance", "method", "seed", "params"]]
        self.assertEqual(set(keys.itertuples(index=False, name=None)), expected)
        self.assertEqual(len(keys), len(expected))
        self.assertTrue((frame.budget == experiment.BUDGET).all())
        self.assertTrue((frame.evals > 0).all())
        self.assertTrue((frame.S == frame.G + frame.U + frame.C).all())

    def test_saved_starts_and_feasibility_certificates(self):
        root = ROOT.parent / "data" / "instances"
        for split, count in (("dev", experiment.N_DEV), ("test", experiment.N_TEST)):
            rows = self.instances[self.instances.split == split]
            expected = {f"{split}_n{n}_u{u}_{j}" for n in experiment.SIZES
                        for u in experiment.UTILIZATIONS for j in range(count)}
            self.assertEqual(len(rows), len(expected))
            self.assertEqual(set(rows.index), expected)
            for name, row in rows.iterrows():
                with self.subTest(instance=name):
                    inst, room, period = experiment._load(root, split, name)
                    score = experiment.evaluate(inst, room, period)
                    self.assertEqual((score["H"], score["S"]), (row.greedy_H, row.greedy_S))
                    hidden = json.loads((root / "hidden" / f"{name}.json").read_text())
                    self.assertEqual(experiment.evaluate(inst, **hidden)["H"], 0)

    def test_tuning_and_selection(self):
        for method, grid in experiment.GRIDS.items():
            with self.subTest(method=method):
                frame = pd.read_csv(ROOT / f"tuning_{method}.csv")
                self.check_grid(frame, "dev", {method: grid})
                self.assertEqual(json.loads(experiment.select_config(frame)), self.selected[method])

    def test_held_out_runs(self):
        runs = pd.read_csv(ROOT / "runs.csv")
        params = {**self.selected, "HC": {}}
        self.check_grid(runs, "test", {m: [p] for m, p in params.items()})
        for row in runs.itertuples():
            with self.subTest(instance=row.instance, method=row.method, seed=row.seed):
                trace = json.loads(row.trace)
                initial = self.instances.loc[row.instance]
                self.assertEqual(trace[0], [0, initial.greedy_H, initial.greedy_S])
                self.assertEqual(trace[-1][1:], [row.H, row.S])
                self.assertTrue(all(0 <= t <= row.budget for t, h, s in trace))
                for previous, current in zip(trace, trace[1:]):
                    self.assertLessEqual(previous[0], current[0])
                    self.assertLess(current[1:], previous[1:])
                first = next((t for t, h, s in trace if h == 0), None)
                if first is None:
                    self.assertTrue(pd.isna(row.first_feasible_time))
                else:
                    self.assertAlmostEqual(row.first_feasible_time, first)
