import gzip
import itertools
import json
import unittest
from pathlib import Path

import pandas as pd

from timetabling import experiment, extension
from timetabling.instance import Instance
from timetabling.score import evaluate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INSTANCES = ROOT / "data" / "instances"


class ExtensionResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.instances = pd.read_csv(RESULTS / "extension_instances.csv").set_index("instance")
        cls.runs = pd.read_csv(RESULTS / "extension_runs.csv")
        cls.loaded = {name: Instance.load(INSTANCES / extension.SPLIT / f"{name}.json") for name in cls.instances.index}

    def test_instances_are_new_and_certified(self):
        expected = {f"confirm_n{n}_u{u}_{j}" for n in experiment.SIZES for u in experiment.UTILIZATIONS
                    for j in range(experiment.N_TEST)}
        self.assertEqual(set(self.instances.index), expected)
        earlier = set(pd.read_csv(RESULTS / "instances.csv")["seed"])
        self.assertFalse(earlier & set(self.instances["seed"]))
        for name, row in self.instances.iterrows():
            with self.subTest(instance=name):
                start = json.loads((INSTANCES / extension.SPLIT / f"{name}.greedy.json").read_text())
                score = evaluate(self.loaded[name], **start)
                self.assertEqual((score["H"], score["S"]), (row.greedy_H, row.greedy_S))
                hidden = json.loads((INSTANCES / "hidden" / f"{name}.json").read_text())
                self.assertEqual(evaluate(self.loaded[name], **hidden)["H"], 0)

    def test_every_run_is_present_and_within_budget(self):
        keys = set(self.runs[["instance", "method", "seed", "budget"]].itertuples(index=False, name=None))
        expected = set(itertools.product(self.instances.index, extension.METHODS, experiment.SEEDS, extension.BUDGETS))
        self.assertEqual(keys, expected)
        self.assertEqual(len(self.runs), len(expected))
        selected = json.loads((RESULTS / "selected_params.json").read_text())
        params = {"HC": {}, "SA": selected["SA"], "GA": selected["GA"], "SA-HC": selected["SA"]}
        for row in self.runs.itertuples():
            trace = json.loads(row.trace)
            start = self.instances.loc[row.instance]
            self.assertEqual(json.loads(row.params), params[row.method])
            self.assertEqual(trace[0], [0, start.greedy_H, start.greedy_S])
            self.assertEqual(trace[-1][1:], [row.H, row.S])
            self.assertTrue(all(0 <= t <= row.budget for t, h, s in trace))

    def test_saved_timetables_match_recorded_scores(self):
        recorded = self.runs.set_index(["instance", "method", "seed", "budget"])
        seen = set()
        with gzip.open(RESULTS / "extension_assignments.jsonl.gz", "rt") as f:
            for line in f:
                saved = json.loads(line)
                key = (saved["instance"], saved["method"], saved["seed"], saved["budget"])
                self.assertNotIn(key, seen)
                seen.add(key)
                score = evaluate(self.loaded[saved["instance"]], saved["room"], saved["period"])
                for part in ("H", "S", "G", "U", "C"):
                    self.assertEqual(score[part], recorded.loc[key, part])
        self.assertEqual(seen, set(recorded.index))

    def test_two_stage_never_ends_worse_than_its_start(self):
        two_stage = self.runs[self.runs.method == "SA-HC"]
        start = self.instances.loc[two_stage.instance]
        self.assertTrue(((two_stage.H.to_numpy() < start.greedy_H.to_numpy())
                         | ((two_stage.H.to_numpy() == start.greedy_H.to_numpy())
                            & (two_stage.S.to_numpy() <= start.greedy_S.to_numpy()))).all())


class SensitivityResultsTests(unittest.TestCase):
    """The post hoc rerun of the follow-up instances with a cooler annealing setting (scripts/run_sensitivity.py)."""

    @classmethod
    def setUpClass(cls):
        cls.instances = pd.read_csv(RESULTS / "extension_instances.csv").set_index("instance")
        cls.runs = pd.read_csv(RESULTS / "sensitivity_runs.csv")
        cls.loaded = {name: Instance.load(INSTANCES / extension.SPLIT / f"{name}.json") for name in cls.instances.index}

    def test_every_run_is_present_with_its_setting(self):
        selected = json.loads((RESULTS / "selected_params.json").read_text())["SA"]
        cooler = {"accept_rate": 0.2, "final_ratio": 0.01}
        params = {"SA-cool": cooler, "SA-HC-cool": cooler, "SA-repeat": selected}
        keys = set(self.runs[["instance", "method", "seed", "budget"]].itertuples(index=False, name=None))
        expected = set(itertools.product(self.instances.index, params, experiment.SEEDS, extension.BUDGETS))
        self.assertEqual(keys, expected)
        self.assertEqual(len(self.runs), len(expected))
        for row in self.runs.itertuples():
            trace = json.loads(row.trace)
            start = self.instances.loc[row.instance]
            self.assertEqual(json.loads(row.params), params[row.method])
            self.assertEqual(trace[0], [0, start.greedy_H, start.greedy_S])
            self.assertEqual(trace[-1][1:], [row.H, row.S])
            self.assertTrue(all(0 <= t <= row.budget for t, h, s in trace))

    def test_saved_timetables_match_recorded_scores(self):
        recorded = self.runs.set_index(["instance", "method", "seed", "budget"])
        seen = set()
        with gzip.open(RESULTS / "sensitivity_assignments.jsonl.gz", "rt") as f:
            for line in f:
                saved = json.loads(line)
                key = (saved["instance"], saved["method"], saved["seed"], saved["budget"])
                self.assertNotIn(key, seen)
                seen.add(key)
                score = evaluate(self.loaded[saved["instance"]], saved["room"], saved["period"])
                for part in ("H", "S", "G", "U", "C"):
                    self.assertEqual(score[part], recorded.loc[key, part])
        self.assertEqual(seen, set(recorded.index))


if __name__ == "__main__":
    unittest.main()
