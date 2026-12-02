import json
import unittest
from itertools import product
from unittest.mock import patch

from verl.experimental.elastic.policy import Task
from verl.experimental.elastic.resident_policy import ResidentPolicy, forecast, residual_seconds


class Storage(dict):
    set = dict.__setitem__

    def mget(self, keys):
        return [self.get(key) for key in keys]


def profile(name):
    return {
        "job_name": name,
        "total_steps": 2,
        "rollout": {"request": 1, "limit": 2, "seconds": {"1": 5, "2": 4}},
        "train": {"request": 1, "limit": 1, "seconds": {"1": 8}},
        "switch_seconds": 3,
        "reconfigure_seconds": 1,
        "slo": 10,
    }


class ResidentProgressTest(unittest.TestCase):
    def test_tail_samples_and_live_work(self):
        self.assertEqual(residual_seconds(8, 9, [6, 11, 13], None), 3)
        self.assertGreater(residual_seconds(8, 9, [], None), 0)
        self.assertEqual(residual_seconds(8, 9, [], (2, 4, 9, 1)), 7)
        self.assertGreater(residual_seconds(8, 20, [], (2, 4, 20, 12)), 0)
        # Parallel rollout stays on profile residual before the tail and skips early-count extrapolation.
        self.assertAlmostEqual(residual_seconds(36.6, 8.6, [], (1, 16, 8.6, 0.2), stage="gen"), 28.0)
        self.assertEqual(residual_seconds(36.6, 20.0, [], (12, 16, 20.0, 2.0), stage="gen"), 4.0)
        self.assertEqual(residual_seconds(40.0, 35.0, [30.0, 45.0, 55.0], (2, 16, 35.0, 1.0), stage="gen"), 15.0)
        self.assertEqual(residual_seconds(8, 2, [], (1, 4, 2, 0), stage="train"), 6.0)

    def test_resize_leases(self):
        tasks = {name: Task.parse(profile(name), command=["resident"]) for name in ("a", "b")}
        steps = {"a": 1, "b": 1}
        slots = {"a": {"gen": [0], "train": [0]}, "b": {"gen": [1], "train": [1]}}
        for resize, finish in [(None, 21), (("a", [0], []), 16), (("a", [0], ["b"]), 21)]:
            self.assertEqual(forecast(tasks, steps, slots, overhead=5, resize=resize).completion["b"], finish)
        slots["b"]["gen"] = [0]
        result = forecast(tasks, steps, slots, overhead=5, resize=("a", [0], []), progress={"b": ("gen", True, 2)})
        self.assertEqual(result.completion["a"], 25.25)

    def test_overlap_drops_only_conflicting_peer(self):
        storage = Storage()
        policy = ResidentPolicy(
            dict(mode="benefit", prediction_mode="task_progress", overlap_resize=True,
                 jobs=[profile("a"), profile("b"), profile("c")]),
            storage,
        )
        policy.admitted.update(["a", "b", "c"])
        allocations = {
            "a": {"gen": [0], "train": [0]},
            "b": {"gen": [1], "train": [0]},
            "c": {"gen": [1], "train": [1]},
        }
        storage["b:resident:progress"] = json.dumps(
            dict(revision="r", step=2, stage="train", active=True, since=95, allocation=allocations["b"])
        )
        storage["c:resident:progress"] = json.dumps(
            dict(revision="r", step=2, stage="gen", active=True, since=96, allocation=allocations["c"])
        )
        with patch("time.time", return_value=100):
            progress = policy._peer_progress("a", "r", {"a": 1, "b": 1, "c": 1}, allocations)
        self.assertEqual(progress, {"c": ("gen", True, 4)})

    def test_option_matrix(self):
        for tail, ewma, overlap in product((False, True), repeat=3):
            with self.subTest(tail=tail, ewma=ewma, overlap=overlap):
                storage = Storage()
                policy = ResidentPolicy(dict(mode="benefit", jobs=[profile("a"), profile("b")],
                    tail_progress=tail, online_ewma=ewma, overlap_resize=overlap), storage)
                policy.admitted.update(["a", "b"])
                for rank, name in enumerate(("a", "b")):
                    slots = {"gen": [0, 1], "train": [rank]}
                    storage[f"{name}:resident:allocation"] = json.dumps(slots)
                    storage[f"{name}:resident:boundary"] = json.dumps(dict(revision="r", completed_step=1,
                        service_seconds={"gen": 12}, sample_slots=slots))
                policy.handled.add(("b", 1))
                storage["b:resident:progress"] = json.dumps(dict(revision="r", step=2, stage="train", active=True,
                    since=91, allocation=slots))
                storage["b:resident:work"] = json.dumps(dict(revision="r", step=2, stage="train", done=2,
                    total=4, start=91, at=99))
                with patch("time.time", return_value=100):
                    policy.tick(0)
                    policy.tick(0)
                decision = json.loads(storage["a:resident:decision"])
                self.assertEqual(decision.get("residual_seconds"), {"b": 7} if tail else None)
                self.assertEqual(policy.estimates, {("a", "gen", 2): 8} if ewma else {})
                self.assertEqual(policy.tasks["a"].rollout.seconds, {1: 5, 2: 4})

    def test_running_and_waiting_for_sync(self):
        tasks = {name: Task.parse(profile(name), command=["resident"]) for name in ("a", "b")}
        steps = {"a": 1, "b": 1}
        slots = {name: {"gen": [0], "train": [0]} for name in tasks}
        running = forecast(tasks, steps, slots, progress={"b": ("sync", True, 2)})
        self.assertEqual(running.completion, {"b": 1, "a": 17})
        waiting = forecast(tasks, steps, slots, progress={"a": ("gen", True, 4), "b": ("sync", False, 20)})
        self.assertEqual(waiting.completion, {"b": 4, "a": 15})

    def test_policy_switch_and_stale_step(self):
        for mode, step, use_report in [(None, 2, False), ("task_progress", 2, True), ("task_progress", 1, False)]:
            with self.subTest(mode=mode, step=step):
                storage = Storage()
                config = {"mode": "benefit", "jobs": [profile("a"), profile("b")]}
                if mode:
                    config["prediction_mode"] = mode
                policy = ResidentPolicy(config, storage)
                policy.admitted.update(["a", "b"])
                allocation = {"gen": [0, 1], "train": [0]}
                for name in policy.admitted:
                    storage[f"{name}:resident:allocation"] = json.dumps(allocation)
                    storage[f"{name}:resident:boundary"] = json.dumps({"revision": "r", "completed_step": 1})
                policy.handled.add(("b", 1))
                storage["b:resident:progress"] = json.dumps(
                    dict(step=step, revision="r", allocation=allocation, stage="sync", active=True, since=98)
                )
                with patch("time.time", return_value=100):
                    policy.tick(0)
                decision = json.loads(storage["a:resident:decision"])
                self.assertEqual(decision["baseline_completion"]["b"] == 1, use_report)
                self.assertEqual(decision["candidate_completion"]["b"] == 2, use_report)
                self.assertEqual("peer_progress" in decision, bool(mode))