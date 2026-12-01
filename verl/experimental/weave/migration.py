"""WEAVE's one-shot, capacity-bounded request aggregation.

The static policy follows Weave/roll/distributed/scheduler/migration_scheduler.py
(Apache-2.0): check once per second, wait five seconds, then consolidate when
the remaining requests fit in the destination workers. Migration recomputes KV
from the prompt and generated tokens; it does not transfer KV blocks.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class MigrationConfig:
    enabled: bool = False
    policy: str = "static"
    destination_workers: tuple[int, ...] = (-1,)
    max_batch_size: int = 16
    check_interval: float = 1.0
    min_elapsed: float = 5.0
    drain_timeout: float = 120.0
    switch_overhead_seconds: float = 0.8
    recompute_factor: float = 0.15
    abort_overhead_seconds: float = 0.2
    min_net_benefit_seconds: float = 1.0
    slo_budget_seconds: float | None = None
    owner_train_seconds: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "destination_workers", tuple(self.destination_workers))
        if self.policy not in ("static", "naive", "cost_aware"):
            raise ValueError("WEAVE migration policy must be 'static', 'naive', or 'cost_aware'")
        if not self.destination_workers or len(set(self.destination_workers)) != len(self.destination_workers):
            raise ValueError("WEAVE migration destinations must be nonempty and unique")
        if not all(isinstance(worker, int) for worker in self.destination_workers):
            raise ValueError("WEAVE migration destination workers must be integer IDs")
        if self.max_batch_size <= 0 or self.check_interval <= 0 or self.min_elapsed < 0 or self.drain_timeout <= 0:
            raise ValueError("Invalid WEAVE migration capacity or timing")
        if (
            self.switch_overhead_seconds < 0
            or self.recompute_factor < 0
            or self.abort_overhead_seconds < 0
            or self.owner_train_seconds < 0
            or (self.slo_budget_seconds is not None and self.slo_budget_seconds <= 0)
        ):
            raise ValueError("Invalid cost-aware migration parameters")


class AggregationPolicy:
    def __init__(self, config: MigrationConfig, *, now: float | None = None):
        self.config = config
        self.start_time = time.monotonic() if now is None else now
        self.last_check = self.start_time
        self.migrated = False
        self.selected_sources: list[int] | None = None
        self.last_decision_metrics: dict | None = None

    def _plan_cost_aware(
        self,
        requests: dict[str, int],
        ready_workers: list[int],
        *,
        elapsed: float,
        request_ages: dict[str, float] | None = None,
        completed_durations: list[float] | None = None,
        readiness: dict | None = None,
    ) -> dict[tuple[int, int], list[str]] | None:
        if len(ready_workers) < 2:
            return None
        info = readiness or {}
        ready_peers = int(info.get("ready_peers", 0))
        demand_slots = int(info.get("demand_slots", ready_peers))
        if ready_peers <= 0 or demand_slots <= 0:
            # SOW Content 2: never consolidate or drop rollout slots unless a
            # candidate task is actually ready to consume freed capacity.
            return None
        switch_seconds = float(info.get("switch_seconds", self.config.switch_overhead_seconds))
        ages = {req: max(0.0, (request_ages or {}).get(req, elapsed)) for req in requests}
        done = sorted(d for d in (completed_durations or ()) if d > 0)
        if done:
            p75_done = done[int(0.75 * (len(done) - 1))]
            rem_per_wave = max(2.5, p75_done * 0.6, max(ages.values(), default=elapsed) * 0.45)
        else:
            rem_per_wave = max(3.0, max(ages.values(), default=elapsed) * 0.5)

        per_worker = {worker: [] for worker in ready_workers}
        for req, worker in requests.items():
            if worker in per_worker:
                per_worker[worker].append(req)
        max_cur_load = max((len(items) for items in per_worker.values()), default=1)
        wave_cap = max(1, self.config.max_batch_size // 2)
        natural_tail = max(1, math.ceil(max_cur_load / wave_cap)) * rem_per_wave

        # Rank lightest/emptiest workers first as release candidates.
        ranked = sorted(
            ready_workers,
            key=lambda w: (len(per_worker[w]), sum(ages[r] for r in per_worker[w]), w),
        )
        max_stragglers_per_source = max(5, self.config.max_batch_size // 3)
        max_release = min(len(ready_workers) - 1, demand_slots)
        best = None
        for release_count in range(1, max_release + 1):
            sources = ranked[:release_count]
            destinations = [w for w in ready_workers if w not in sources]
            if len(requests) > len(destinations) * self.config.max_batch_size:
                continue
            # SOW Content 2: consolidate already-idle workers or tail stragglers
            # once per-source unfinished count has drained to the tail regime.
            if any(len(per_worker[s]) > max_stragglers_per_source for s in sources):
                continue
            loads = {d: list(per_worker[d]) for d in destinations}
            plan: dict[tuple[int, int], list[str]] = {}
            feasible = True
            for source in sources:
                pending = list(per_worker[source])
                while pending:
                    dest = min(destinations, key=lambda d: len(loads[d]))
                    room = self.config.max_batch_size - len(loads[dest])
                    if room <= 0:
                        feasible = False
                        break
                    moved = pending[:room]
                    plan.setdefault((source, dest), []).extend(moved)
                    loads[dest].extend(moved)
                    pending = pending[room:]
                if not feasible:
                    break
            if not feasible:
                continue
            migrated_reqs = [req for s in sources for req in per_worker[s]]
            if migrated_reqs:
                mean_age = sum(ages[r] for r in migrated_reqs) / len(migrated_reqs)
                recompute_cost = self.config.abort_overhead_seconds + self.config.recompute_factor * mean_age
            else:
                recompute_cost = 0.0
            max_dest_load = max((len(items) for items in loads.values()), default=0)
            extra_seqs = max(0, max_dest_load - max_cur_load)
            batch_dilation = 1.0 + 0.025 * extra_seqs
            consolidated_tail = natural_tail * batch_dilation + recompute_cost
            owner_slowdown = max(0.0, consolidated_tail - natural_tail)
            if self.config.slo_budget_seconds is not None and (
                elapsed + consolidated_tail + self.config.owner_train_seconds > self.config.slo_budget_seconds
            ):
                continue
            used_slots = min(release_count, demand_slots)
            benefit = used_slots * natural_tail
            total_cost = owner_slowdown + used_slots * switch_seconds
            net_gain = benefit - total_cost
            if net_gain < self.config.min_net_benefit_seconds:
                continue
            candidate = (net_gain, release_count, sources, destinations, plan, benefit, total_cost)
            if best is None or candidate[:2] > best[:2]:
                best = candidate

        if best is None:
            return None
        net_gain, _, sources, destinations, plan, benefit, total_cost = best
        self.selected_sources = list(sources)
        self.last_decision_metrics = {
            "policy": "cost_aware",
            "ready_peers": ready_peers,
            "demand_slots": demand_slots,
            "switch_seconds": switch_seconds,
            "estimated_benefit_seconds": benefit,
            "estimated_cost_seconds": total_cost,
            "net_gain_seconds": net_gain,
            "retained_destinations": list(destinations),
        }
        if len(destinations) <= 1:
            self.migrated = True
        return plan

    def plan(
        self,
        requests: dict[str, int],
        ready_workers: list[int],
        *,
        now: float | None = None,
        request_ages: dict[str, float] | None = None,
        completed_durations: list[float] | None = None,
        readiness: dict | None = None,
    ) -> dict[tuple[int, int], list[str]] | None:
        """None means no decision; an empty dict can still release idle sources."""
        now = time.monotonic() if now is None else now
        if self.migrated or now - self.last_check <= self.config.check_interval:
            return None
        self.last_check = now
        elapsed = now - self.start_time
        if elapsed < self.config.min_elapsed or not requests:
            return None
        if self.config.policy == "cost_aware":
            return self._plan_cost_aware(
                requests,
                ready_workers,
                elapsed=elapsed,
                request_ages=request_ages,
                completed_durations=completed_durations,
                readiness=readiness,
            )
        destinations = [
            ready_workers[index] if index < 0 and -index <= len(ready_workers) else index
            for index in self.config.destination_workers
        ]
        if len(set(destinations)) != len(destinations):
            raise ValueError("WEAVE migration destinations resolve to the same worker")
        if any(worker not in ready_workers for worker in destinations):
            self.migrated = True
            return None
        if self.config.policy == "static" and len(requests) > len(destinations) * self.config.max_batch_size:
            return None

        per_worker = {worker: [] for worker in ready_workers}
        for request, worker in requests.items():
            per_worker[worker].append(request)
        sources = [worker for worker in ready_workers if worker not in destinations and per_worker[worker]]
        plan = {}
        for destination in destinations:
            available = (
                len(requests)
                if self.config.policy == "naive"
                else self.config.max_batch_size - len(per_worker[destination])
            )
            while available > 0 and sources:
                source = sources.pop()
                moved = per_worker[source][:available]
                plan[source, destination] = moved
                available -= len(moved)
                per_worker[source] = per_worker[source][len(moved) :]
                if per_worker[source]:
                    sources.append(source)
        if any(per_worker[worker] for worker in ready_workers if worker not in destinations):
            return None
        self.selected_sources = [worker for worker in ready_workers if worker not in destinations]
        self.last_decision_metrics = None
        self.migrated = True
        return plan


def resolved_destinations(config: MigrationConfig, workers: list[int]) -> list[int]:
    return [workers[index] if index < 0 and -index <= len(workers) else index for index in config.destination_workers]
