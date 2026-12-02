"""Cost-gated DP changes for preinitialized resident tasks."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

from .policy import Task, nonnegative, positive


@dataclass(frozen=True)
class Forecast:
    completion: dict[str, float]

    @property
    def makespan(self):
        return max(self.completion.values(), default=0.0)

    @property
    def total_completion(self):
        return sum(self.completion.values())


def _resize_overhead(task, old_train, new_train) -> float:
    return (
        task.reconfigure_seconds
        if tuple(old_train) != tuple(new_train)
        else min(task.reconfigure_seconds, task.switch_seconds)
    )


def stage_key(stage, slots):
    sizes = (len(slots["gen"]), len(slots["train"])) if stage == "sync" else (len(slots[stage]),)
    return (stage, *sizes)


def stage_cost(task, stage, slots, estimates):
    key = stage_key(stage, slots)
    if stage == "sync":
        default = task.switch_seconds
    else:
        default = (task.rollout if stage == "gen" else task.train).seconds[key[1]]
    return estimates.get((task.name, *key), default)


def step_cost(task, slots, estimates):
    stages = ("gen", "train", "sync") if estimates else ("gen", "train")
    return sum(stage_cost(task, stage, slots, estimates) for stage in stages)


def held_pools(stage, active):
    if stage == "sync":
        return ("train", "gen") if active else ("train",)
    return (stage,) if active else ()


def residual_seconds(duration, elapsed, samples, work, stage=None):
    # Rollout prompt groups decode in parallel; gate linear work extrapolation to the tail.
    gen_tail = work is not None and work[1] > 0 and work[0] / work[1] >= 0.75
    if stage == "gen" and not gen_tail and elapsed < 0.8 * duration:
        return max(0.0, duration - elapsed)
    if work is not None and (stage != "gen" or gen_tail):
        done, total, age, silent = work
        if 0 < done < total:
            per_unit = (age - silent) / done
            return max(per_unit * (total - done) - silent, per_unit, silent, 0.001)
    survivors = [sample - elapsed for sample in samples if sample > elapsed]
    if survivors:
        return sum(survivors) / len(survivors)
    return max(duration - elapsed, 0.25 * max(duration, elapsed), 0.001)


def forecast(
    tasks, remaining, slots, *, expand=False, overhead=0.0, progress=None, resize=None, estimates=None, residuals=None
):
    """Simulate finite G/T/sync phases, including both-pool weight-sync leases."""
    names = sorted(remaining)
    if any(remaining[name] < 0 for name in names):
        raise ValueError("Remaining steps cannot be negative")
    allocation = {name: {pool: tuple(ids) for pool, ids in slots[name].items()} for name in names}
    todo = dict(remaining)
    phase = {name: "gen" for name in names}
    now = overhead if resize is None else 0.0
    estimates = estimates or {}
    ready = dict.fromkeys(names, now)
    running = {}
    owners = {"gen": {}, "train": {}}
    completed = {name: now for name in names if not todo[name]}
    blocked = set()
    if resize is not None:
        resizing, previous_train, pending = resize
        phase[resizing] = "acquire_resize"
        owners["train"].update(dict.fromkeys(previous_train, resizing))
        blocked.update(pending)

    def phase_seconds(name):
        return stage_cost(tasks[name], phase[name], allocation[name], estimates)

    for name, (stage, active, elapsed) in (progress or {}).items():
        phase[name] = stage
        for pool in held_pools(stage, active):
            for slot in allocation[name][pool]:
                if slot in owners[pool]:
                    raise ValueError("Conflicting resident progress leases")
                owners[pool][slot] = name
        if active:
            rem = (residuals or {}).get(name, max(0.0, phase_seconds(name) - elapsed))
            if (
                resize is not None
                and stage == "gen"
                and any(owners["gen"].get(slot) == name for slot in allocation[resize[0]]["gen"])
            ):
                # Waiting on an active rollout while holding train slots exposes the cluster to gen tail risk.
                rem += 0.25 * max(phase_seconds(name), elapsed)
            running[name] = now + rem
    while len(completed) < len(names):
        candidates = sorted(
            (name for name in names if name not in completed and name not in running and name not in blocked),
            key=lambda name: (phase[name] != "acquire_resize", phase[name] != "sync", ready[name], name),
        )
        for name in candidates:
            pools = ("gen",) if phase[name] in ("gen", "sync") else ("train",)
            if phase[name] == "acquire_resize":
                pools = ("gen", "train")
            if any(owners[pool].get(slot) not in (None, name) for pool in pools for slot in allocation[name][pool]):
                continue
            for pool in pools:
                for slot in allocation[name][pool]:
                    owners[pool][slot] = name
            if phase[name] == "acquire_resize":
                phase[name] = "resize"
                running[name] = now + overhead
            else:
                running[name] = now + phase_seconds(name)
        if not running:
            raise RuntimeError("Phase forecast deadlocked")
        now = min(running.values())
        finished = [name for name, end in running.items() if end == now]
        completed.update({name: now for name in finished if phase[name] == "sync" and todo[name] == 1})
        for name in finished:
            del running[name]
            old_phase = phase[name]
            if old_phase == "resize":
                for pool in owners:
                    owners[pool] = {slot: owner for slot, owner in owners[pool].items() if owner != name}
                blocked.clear()
                phase[name] = "gen"
                ready[name] = now
                continue
            if old_phase != "train":
                pools = ("gen", "train") if old_phase == "sync" else ("gen",)
                for pool in pools:
                    owners[pool] = {slot: owner for slot, owner in owners[pool].items() if owner != name}
            ready[name] = now
            if old_phase == "gen":
                phase[name] = "train"
            elif old_phase == "train":
                phase[name] = "sync"
            else:
                todo[name] -= 1
                phase[name] = "gen"
                if not todo[name]:
                    completed[name] = now
                    continue
                if expand and all(peer == name or peer in completed for peer in names):
                    task = tasks[name]
                    target = {"gen": tuple(range(task.rollout.limit)), "train": tuple(range(task.train.limit))}
                    current_seconds = step_cost(task, allocation[name], estimates)
                    target_seconds = step_cost(task, target, estimates)
                    expand_cost = _resize_overhead(task, allocation[name]["train"], target["train"])
                    if target != allocation[name] and todo[name] * (current_seconds - target_seconds) > expand_cost:
                        allocation[name] = target
                        # Reconfiguration occupies the safe boundary, before the next G phase.
                        ready[name] = now + expand_cost
                        running[name] = ready[name]
                        phase[name] = "resize"
    return Forecast(completed)


class ResidentPolicy:
    """One serialized resize at a time; no speculative lease acquisition."""

    @staticmethod
    def validate(config, physical_tasks=None):
        for flag in ("tail_progress", "online_ewma", "overlap_resize"):
            if type(config.get(flag, False)) is not bool:
                raise ValueError(f"resident {flag} must be a boolean")
        alpha = config.get("ewma_alpha", 0.5)
        if type(alpha) not in (int, float) or not 0 < alpha <= 1:
            raise ValueError("resident ewma_alpha must be in (0, 1]")
        if config.get("prediction_mode", "profile") not in ("profile", "task_progress"):
            raise ValueError("resident prediction_mode must be profile or task_progress")
        if config["mode"] not in ("benefit", "phase", "wait"):
            raise ValueError("Resident scheduling mode must be benefit, phase or wait")
        tasks = {raw["job_name"]: Task.parse(raw, command=["resident"]) for raw in config["jobs"]}
        if len(config["jobs"]) < 2 or len(tasks) != len(config["jobs"]):
            raise ValueError("Cost-gated resident scheduling requires at least two distinct predeclared tasks")
        if physical_tasks is not None:
            if set(tasks) != set(physical_tasks) or any(
                task.total_steps != physical_tasks[name].total_steps for name, task in tasks.items()
            ):
                raise ValueError("Resident policy profiles must match all physical tasks and step counts")
            for name, task in tasks.items():
                physical = physical_tasks[name]
                if task.rollout.limit > physical.rollout.limit or task.train.limit > physical.train.limit:
                    raise ValueError(f"{name}: logical DP limit exceeds its prepared physical capacity")
        arrivals = {
            raw["job_name"]: nonnegative(raw.get("arrival_seconds", 0), "resident arrival_seconds")
            for raw in config["jobs"]
        }
        if min(arrivals.values()) != 0:
            raise ValueError("At least one resident task must arrive at the ready epoch")
        margin = nonnegative(config.get("margin_seconds", 10), "resident margin_seconds")
        return tasks, arrivals, margin

    def __init__(self, config, storage, *, audit_path: Path | None = None):
        self.tasks, self.arrivals, self.margin = self.validate(config)
        self.mode = config["mode"]
        self.prediction_mode = config.get("prediction_mode", "profile")
        self.tail = config.get("tail_progress", False)
        self.ewma = config.get("online_ewma", False)
        self.overlap = config.get("overlap_resize", False)
        self.alpha = config.get("ewma_alpha", 0.5)
        self.estimates = {}
        self.samples = defaultdict(lambda: deque(maxlen=32))
        self.storage = storage
        self.audit_path = audit_path
        self.started = None
        self.started_unix = positive(config["started_unix"], "started_unix") if "started_unix" in config else None
        self.online = config.get("online", False)
        if type(self.online) is not bool:
            raise ValueError("Resident online must be a boolean")
        if self.online and self.started_unix is None:
            raise ValueError("Online resident scheduling requires the submission epoch")
        self.admitted = set()
        self.handled = set()
        self.inflight = None
        for name in self.tasks:
            storage.set(f"{name}:resident:admitted", "0")

    def _read(self, name, suffix):
        raw = self.storage.get(f"{name}:resident:{suffix}")
        return json.loads(raw) if raw is not None else None

    def _completed(self, name):
        return self.storage.get(f"{name}:status") in ("completed", b"completed")

    def _peer_progress(self, name, revision, steps, allocations):
        peers = [peer for peer in steps if peer != name and peer in self.admitted]
        if not (self.tail or self.prediction_mode == "task_progress") or not peers:
            return {}
        packets = self.storage.mget([f"{peer}:resident:progress" for peer in peers])
        now = time.time()
        progress = {}
        for peer, raw in zip(peers, packets, strict=True):
            if raw is None:
                continue
            try:
                report = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                continue
            if (
                isinstance(report, dict)
                and report.get("revision") == revision
                and report.get("step") == self.tasks[peer].total_steps - steps[peer] + 1
                and report.get("allocation") == allocations[peer]
                and report.get("stage") in ("gen", "train", "sync")
                and type(report.get("active")) is bool
                and type(report.get("since")) in (float, int)
                and 0 < report["since"] <= now
                and math.isfinite(report["since"])
            ):
                progress[peer] = (report["stage"], report["active"], now - report["since"])
        occupied = {("train", slot) for slot in allocations[name]["train"]} if self.overlap else set()
        consistent = {}
        for peer, state in progress.items():
            held = {(pool, slot) for pool in held_pools(state[0], state[1]) for slot in allocations[peer][pool]}
            if held & occupied:
                continue
            occupied.update(held)
            consistent[peer] = state
        return consistent

    def _observe(self, name, packet):
        slots = packet.get("sample_slots")
        if not slots:
            return
        for stage, seconds in packet.get("service_seconds", {}).items():
            if stage not in ("gen", "train", "sync") or type(seconds) not in (float, int) or not 0 < seconds < math.inf:
                continue
            key = (name, *stage_key(stage, slots))
            if self.tail:
                self.samples[key].append(seconds)
            if self.ewma:
                previous = stage_cost(self.tasks[name], stage, slots, self.estimates)
                self.estimates[key] = self.alpha * seconds + (1 - self.alpha) * previous

    def _residuals(self, revision, steps, allocations, progress):
        residuals = {}
        for peer, (stage, active, elapsed) in progress.items():
            if not active:
                continue
            try:
                raw = self._read(peer, "work")
            except ValueError:
                raw = None
            work = None
            now = time.time()
            if (
                isinstance(raw, dict)
                and raw.get("revision") == revision
                and raw.get("stage") == stage
                and raw.get("step") == self.tasks[peer].total_steps - steps[peer] + 1
                and type(raw.get("done")) is int
                and type(raw.get("total")) is int
                and 0 < raw["done"] < raw["total"]
                and type(raw.get("start")) in (int, float)
                and type(raw.get("at")) in (int, float)
                and 0 < raw["start"] <= raw["at"] <= now
            ):
                work = raw["done"], raw["total"], now - raw["start"], now - raw["at"]
            slots = allocations[peer]
            duration = stage_cost(self.tasks[peer], stage, slots, self.estimates)
            residuals[peer] = residual_seconds(
                duration, elapsed, self.samples[(peer, *stage_key(stage, slots))], work, stage=stage
            )
        return residuals

    def _admit(self, name):
        if name not in self.admitted:
            self.admitted.add(name)
            self.storage.set(f"{name}:resident:admitted", "1")
            self._audit({"action": "admitted", "task": name})

    def _audit(self, record):
        if self.audit_path is not None:
            with self.audit_path.open("a") as stream:
                stream.write(json.dumps({"time": time.time(), **record}) + "\n")

    def _reply(self, name, packet, target=None, **details):
        decision = {
            "revision": packet["revision"],
            "completed_step": packet["completed_step"],
            "id": f"benefit-{packet['completed_step']}",
            "action": "resize" if target is not None else "continue",
            **details,
        }
        if target is not None:
            decision.update(
                train_slots=list(target["train"]),
                rollout_slots=list(target["gen"]),
                train_dp=len(target["train"]),
                rollout_dp=len(target["gen"]),
            )
            self.inflight = (name, target)
        if self.tail or self.ewma or self.overlap:
            decision["prediction_options"] = {
                "prediction_mode": self.prediction_mode,
                "tail_progress": self.tail,
                "online_ewma": self.ewma,
                "ewma_alpha": self.alpha,
                "overlap_resize": self.overlap,
            }
        self.storage.set(f"{name}:resident:decision", json.dumps(decision))
        self.handled.add((name, packet["completed_step"]))
        self._audit({"task": name, **decision})

    def _has_reducible_active_peer(self, active) -> bool:
        for peer in active:
            allocation = self._read(peer, "allocation")
            if allocation is None:
                return True
            task = self.tasks[peer]
            if len(allocation["train"]) > task.train.request:
                return True
        return False

    def tick(self, num_uninited_jobs):
        if num_uninited_jobs:
            if self.online:
                for name in self.admitted:
                    packet = self._read(name, "boundary")
                    if packet is not None and (name, packet["completed_step"]) not in self.handled:
                        if packet["completed_step"] > self.tasks[name].total_steps:
                            raise ValueError("Resident progress exceeds the declared workload")
                        self._reply(name, packet, reason="drain-for-online-init")
            return
        if self.started is None:
            self.started = time.monotonic()
        elapsed = time.monotonic() - self.started if self.started_unix is None else time.time() - self.started_unix
        visible = [
            name
            for name in self.tasks
            if self.arrivals[name] <= elapsed
            and not self._completed(name)
            and (not self.online or self._read(name, "allocation") is not None)
        ]
        if self.inflight is not None:
            name, target = self.inflight
            if self._read(name, "allocation") == {pool: list(ids) for pool, ids in target.items()}:
                self.inflight = None
                for peer in visible:
                    self._admit(peer)
        active = sorted(name for name in self.admitted if not self._completed(name))
        for name in visible:
            if name not in self.admitted and (
                not active
                or self.mode == "phase"
                or (self.mode == "benefit" and not self._has_reducible_active_peer(active))
            ):
                self._admit(name)
                active.append(name)
        packets = {name: self._read(name, "boundary") for name in active}
        for name, packet in packets.items():
            if packet is None or (name, packet["completed_step"]) in self.handled:
                continue
            task = self.tasks[name]
            if self.ewma or self.tail:
                self._observe(name, packet)
            remaining = task.total_steps - packet["completed_step"]
            if remaining < 0:
                raise ValueError("Resident progress exceeds the declared workload")
            if not remaining or self.mode != "benefit" or self.inflight is not None:
                self._reply(name, packet)
                continue
            peers = [peer for peer in visible if peer != name]
            current = self._read(name, "allocation")
            if not peers:
                target = {"gen": list(range(task.rollout.limit)), "train": list(range(task.train.limit))}
                old = step_cost(task, current, self.estimates)
                new = step_cost(task, target, self.estimates)
                gain = remaining * (old - new) - _resize_overhead(task, current["train"], target["train"])
                self._reply(
                    name, packet, target if gain > self.margin else None, reason="expand", predicted_saving=gain
                )
                continue
            allocations = {name: current}
            steps = {name: remaining}
            for peer in peers:
                other_packet = self._read(peer, "boundary")
                peer_remaining = self.tasks[peer].total_steps - (other_packet["completed_step"] if other_packet else 0)
                if peer_remaining < 0:
                    raise ValueError("Resident peer progress exceeds its declared workload")
                if peer_remaining:
                    allocations[peer] = self._read(peer, "allocation")
                    if allocations[peer] is None:
                        raise RuntimeError("Resident peer has not published its initial allocation")
                    steps[peer] = peer_remaining
            if len(steps) == 1:
                self._reply(name, packet)
                for peer in peers:
                    self._admit(peer)
                continue
            progress = self._peer_progress(name, packet["revision"], steps, allocations)
            residuals = self._residuals(packet["revision"], steps, allocations, progress) if self.tail else {}
            inputs = dict(progress=progress, residuals=residuals, estimates=self.estimates)
            baseline = forecast(self.tasks, steps, allocations, **inputs)
            candidates = []
            memberships = []
            for pool, component in (("gen", task.rollout), ("train", task.train)):
                capacity = max(
                    getattr(peer, "rollout" if pool == "gen" else "train").limit for peer in self.tasks.values()
                )
                available = set(range(capacity))
                memberships.append(
                    [
                        list(slots)
                        for count in component.seconds
                        if component.request <= count <= component.limit
                        for slots in combinations(sorted(available), count)
                    ]
                )
            for gen_slots, train_slots in product(*memberships):
                target = {"gen": gen_slots, "train": train_slots}
                if target == current:
                    continue
                changed = forecast(
                    self.tasks,
                    steps,
                    {**allocations, name: target},
                    expand=True,
                    overhead=_resize_overhead(task, current["train"], train_slots),
                    resize=(name, current["train"], set(steps) - self.admitted) if self.overlap else None,
                    **inputs,
                )
                deadline_ok = all(
                    self.tasks[job].deadline is None or elapsed + seconds <= self.tasks[job].deadline
                    for job, seconds in changed.completion.items()
                )
                slo_ok = all(
                    seconds
                    <= self.tasks[job].slo
                    * steps[job]
                    * (
                        min(self.tasks[job].rollout.seconds.values())
                        + min(self.tasks[job].train.seconds.values())
                        + self.tasks[job].switch_seconds
                    )
                    for job, seconds in changed.completion.items()
                )
                gain = baseline.makespan - changed.makespan
                accept = (
                    gain > self.margin
                    and changed.total_completion <= baseline.total_completion
                    and deadline_ok
                    and slo_ok
                    and packet["completed_step"] > 0
                )
                candidates.append((accept, gain, -changed.total_completion, target, changed, deadline_ok, slo_ok))
            if not candidates:
                self._reply(name, packet)
                for peer in peers:
                    self._admit(peer)
                continue
            accept, gain, _, target, changed, deadline_ok, slo_ok = max(candidates, key=lambda row: row[:3])
            self._reply(
                name,
                packet,
                target if accept else None,
                reason="shrink-admit"
                if any(len(target[pool]) < len(current[pool]) for pool in ("gen", "train"))
                else "reclaim-rebalance",
                predicted_saving=gain,
                baseline_completion=baseline.completion,
                candidate_completion=changed.completion,
                **({"peer_progress": progress} if self.tail or self.prediction_mode == "task_progress" else {}),
                **({"residual_seconds": residuals} if self.tail else {}),
                deadline_ok=deadline_ok,
                slo_ok=slo_ok,
            )
            if not accept:
                for peer in peers:
                    self._admit(peer)
