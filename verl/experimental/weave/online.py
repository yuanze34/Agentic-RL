"""Capacity-bounded online admission using the ported original WEAVE planner."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from .global_scheduler import Job, WeaveScheduler, per_time_cost


class OnlineWeavePlanner:
    def __init__(self, profiles, *, audit_path: Path, capacity=2):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Online WEAVE pool capacity must be a positive integer")
        self.profiles = {row["job_name"]: row for row in profiles}
        if not profiles or len(self.profiles) != len(profiles):
            raise ValueError("Online WEAVE profiles require distinct task names")
        self.scheduler = WeaveScheduler(
            per_time_cost, max_group_size=5, simulate_steps=100, rollout_cost=1, train_cost=1
        )
        self.capacity = capacity
        self.audit_path = audit_path
        self.slots = {"gen": {}, "train": {}}
        self.active = {}
        self.completed = set()
        self.blocked = None

    def _nodes(self, scheduler, pool):
        return {
            (group.group_id, node)
            for group in scheduler.job_groups.values()
            for node in (group.all_rollout_nodes if pool == "gen" else group.all_train_nodes)
        }

    def _commit(self, scheduler):
        for pool in self.slots:
            nodes = self._nodes(scheduler, pool)
            self.slots[pool] = {node: slot for node, slot in self.slots[pool].items() if node in nodes}
            free = sorted(set(range(self.capacity)) - set(self.slots[pool].values()))
            for node in sorted(nodes - self.slots[pool].keys()):
                self.slots[pool][node] = free.pop(0)
        self.scheduler = scheduler
        self.blocked = None

    def _audit(self, record):
        with self.audit_path.open("a") as stream:
            stream.write(json.dumps({**record, "case_statistics": self.scheduler.case_stats}) + "\n")

    def admit(self, name, seconds):
        if name in self.active or name in self.completed:
            raise ValueError(f"Duplicate online WEAVE admission: {name}")
        profile = self.profiles[name]
        if seconds < profile["arrival_seconds"]:
            raise ValueError(f"Cannot plan {name} before its actual arrival")
        candidate = deepcopy(self.scheduler)
        _, _, group, _, _ = candidate.add_job(
            Job(
                name,
                profile["rollout"]["seconds"]["1"],
                profile["train"]["seconds"]["1"],
                profile["slo"],
                rollout_width=1,
                train_width=1,
            ),
            datetime.fromtimestamp(seconds),
        )
        required = {pool: len(self._nodes(candidate, pool)) for pool in self.slots}
        if any(count > self.capacity for count in required.values()):
            if self.blocked != name:
                self._audit({"action": "waiting-for-capacity", "task": name, "seconds": seconds, "required": required})
                self.blocked = name
            return None
        self._commit(candidate)
        job = next(job for job in group.jobs if job.job_id == name)
        allocation = {
            "group_id": group.group_id,
            "gen": [self.slots["gen"][(group.group_id, node)] for node in job.rollout_nodes],
            "train": [self.slots["train"][(group.group_id, node)] for node in job.train_nodes],
            "group_gen_gpus": len(group.all_rollout_nodes),
            "group_train_gpus": len(group.all_train_nodes),
        }
        self.active[name] = allocation
        self._audit({"action": "admitted", "task": name, "seconds": seconds, **allocation, "required": required})
        return allocation

    def complete(self, name, seconds):
        if name not in self.active:
            raise ValueError(f"Online WEAVE completion has no active admission: {name}")
        candidate = deepcopy(self.scheduler)
        candidate.remove_job(name, datetime.fromtimestamp(seconds))
        self._commit(candidate)
        del self.active[name]
        self.completed.add(name)
        self._audit({"action": "completed", "task": name, "seconds": seconds})
