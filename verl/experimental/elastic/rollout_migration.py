"""Elastic request-level rollout tail migration.

Combines capacity-bounded request aggregation, Ray load-balancer/client
integration for request recomputation, and trainer-side worker retirement.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import asdict, dataclass

import ray

from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, GlobalRequestLoadBalancer

logger = logging.getLogger(__name__)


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
            raise ValueError("Rollout migration policy must be 'static', 'naive', or 'cost_aware'")
        if not self.destination_workers or len(set(self.destination_workers)) != len(self.destination_workers):
            raise ValueError("Rollout migration destinations must be nonempty and unique")
        if not all(isinstance(worker, int) for worker in self.destination_workers):
            raise ValueError("Rollout migration destination workers must be integer IDs")
        if self.max_batch_size <= 0 or self.check_interval <= 0 or self.min_elapsed < 0 or self.drain_timeout <= 0:
            raise ValueError("Invalid rollout migration capacity or timing")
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
            # Never consolidate or drop rollout slots unless a candidate task is
            # actually ready to consume freed capacity.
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
            # Consolidate already-idle workers or tail stragglers once
            # per-source unfinished count has drained to the tail regime.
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
            raise ValueError("Rollout migration destinations resolve to the same worker")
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


class MigrationLoadBalancer(GlobalRequestLoadBalancer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._generation_requests: dict[str, tuple[str, str]] = {}
        self._request_started_at: dict[str, float] = {}
        self._completed_durations: list[float] = []
        self._worker_servers: dict[int, str] = {}
        self._active_workers: list[int] = []
        self._migration_config = MigrationConfig()
        self._aggregation: AggregationPolicy | None = None
        self._failure: str | None = None

    def begin_phase(self, workers: dict[int, str], migration: dict) -> None:
        if self._generation_requests:
            raise RuntimeError("Cannot begin rollout generation with unfinished requests")
        self._worker_servers = dict(workers)
        self._active_workers = list(workers)
        self._request_started_at.clear()
        self._completed_durations.clear()
        self._migration_config = MigrationConfig(**migration)
        self._aggregation = AggregationPolicy(self._migration_config)
        self._failure = None

    def acquire_generation(self, session_id: str, generation_id: str):
        self._raise_failure()
        if generation_id in self._generation_requests:
            raise ValueError(f"Duplicate rollout generation request {generation_id}")
        server_id, handle = self.acquire_server(session_id)
        self._generation_requests[generation_id] = (server_id, session_id)
        self._request_started_at[generation_id] = time.monotonic()
        return server_id, handle

    def finish_generation(self, server_id: str, generation_id: str) -> None:
        if self._generation_requests.pop(generation_id, None) is None:
            raise ValueError(f"Unknown rollout generation request {generation_id}")
        started = self._request_started_at.pop(generation_id, None)
        if started is not None:
            self._completed_durations.append(max(0.0, time.monotonic() - started))
        self.release_server(server_id)
        self._raise_failure()

    def claim_migration(self, now: float | None = None, readiness: dict | None = None) -> dict | None:
        self._raise_failure()
        if self._aggregation is None or not self._migration_config.enabled:
            return None
        current_now = time.monotonic() if now is None else now
        server_workers = {server: worker for worker, server in self._worker_servers.items()}
        active_set = set(self._active_workers)
        requests = {
            request: server_workers[server]
            for request, (server, _) in self._generation_requests.items()
            if server_workers.get(server) in active_set
        }
        ages = {
            request: max(0.0, current_now - self._request_started_at.get(request, self._aggregation.start_time))
            for request in requests
        }
        workers = list(self._active_workers)
        plan = self._aggregation.plan(
            requests,
            workers,
            now=current_now,
            request_ages=ages,
            completed_durations=self._completed_durations,
            readiness=readiness,
        )
        if plan is None:
            return None
        if self._aggregation.selected_sources is not None:
            sources = list(self._aggregation.selected_sources)
        else:
            destinations = resolved_destinations(self._migration_config, workers)
            sources = [worker for worker in workers if worker not in destinations]
        # A claimed plan atomically stops new dispatches to every source.
        self.remove_servers([self._worker_servers[worker] for worker in sources])
        self._active_workers = [worker for worker in self._active_workers if worker not in sources]
        for (source, destination), request_ids in plan.items():
            for request_id in request_ids:
                _, session = self._generation_requests[request_id]
                self._request_id_to_server[session] = self._worker_servers[destination]
        result = {
            "workers": sources,
            "requests": {
                worker: [request for request, owner in requests.items() if owner == worker] for worker in sources
            },
        }
        if self._aggregation.last_decision_metrics is not None:
            result["metrics"] = dict(self._aggregation.last_decision_metrics)
        return result

    def outstanding_on_workers(self, workers: list[int]) -> int:
        servers = {self._worker_servers[worker] for worker in workers}
        return sum(server in servers for server, _ in self._generation_requests.values())

    def fail_generation(self, message: str) -> None:
        self._failure = message

    def _raise_failure(self) -> None:
        if self._failure is not None:
            raise RuntimeError(f"Rollout migration failed: {self._failure}")


class MigrationLLMServerClient(FullyAsyncLLMServerClient):
    async def _acquire_generation_server(self, request_id: str, generation_id: str):
        return await self._load_balancer.acquire_generation.remote(request_id, generation_id)

    async def _release_generation_server(self, server_id: str, generation_id: str) -> None:
        await self._load_balancer.finish_generation.remote(server_id, generation_id)


def probe_peer_generation_readiness(storage, owner_job: str, *, default_switch_seconds: float = 0.8) -> dict:
    """Inspect Redis control state for candidate tasks ready to enter GENERATE."""
    if storage is None or not hasattr(storage, "keys"):
        return {"ready_peers": 0, "demand_slots": 0, "switch_seconds": default_switch_seconds, "candidates": []}
    ready_candidates: list[str] = []
    demand_slots = 0
    for raw_key in storage.keys("*:generate:status"):
        key = raw_key.decode() if isinstance(raw_key, bytes) else str(raw_key)
        peer = key.removesuffix(":generate:status")
        if not peer or peer == owner_job:
            continue
        gen_status = storage.get(key)
        if isinstance(gen_status, bytes):
            gen_status = gen_status.decode()
        if gen_status != "pending":
            continue
        job_status = storage.get(f"{peer}:status")
        if isinstance(job_status, bytes):
            job_status = job_status.decode()
        if job_status != "running":
            continue
        admitted = storage.get(f"{peer}:resident:admitted")
        if admitted in ("0", b"0"):
            continue
        ready_candidates.append(peer)
        alloc_raw = storage.get(f"{peer}:resident:allocation")
        if alloc_raw is not None:
            alloc = json.loads(alloc_raw.decode() if isinstance(alloc_raw, bytes) else alloc_raw)
            demand_slots += max(1, len(alloc.get("gen", [0])))
        else:
            gpu_raw = storage.get(f"{peer}:gen_gpu_list")
            if isinstance(gpu_raw, bytes):
                gpu_raw = gpu_raw.decode()
            demand_slots += max(1, len(gpu_raw.split(",")) if gpu_raw else 1)
    return {
        "ready_peers": len(ready_candidates),
        "demand_slots": demand_slots,
        "switch_seconds": default_switch_seconds,
        "candidates": sorted(ready_candidates),
    }


class MigrationController:
    def __init__(
        self,
        client,
        manager,
        checkpoint_manager,
        workers: list[int],
        config: MigrationConfig,
        *,
        readiness_fn=None,
    ):
        self.client = client
        self.manager = manager
        self.checkpoint_manager = checkpoint_manager
        self.config = config
        self.readiness_fn = readiness_fn
        self.remaining_workers = workers.copy()
        self.history: list[dict] = []
        self.error: Exception | None = None
        self._stop = threading.Event()
        self._abort = threading.Event()
        self._thread: threading.Thread | None = None
        replicas = manager.get_replicas()
        ray.get(
            manager.global_load_balancer.begin_phase.remote(
                {worker: replicas[worker].server_address for worker in workers}, asdict(config)
            )
        )

    def start(self) -> None:
        if self.config.enabled and len(self.remaining_workers) > 1:
            self._thread = threading.Thread(target=self._run, name="elastic-rollout-migration", daemon=True)
            self._thread.start()

    def finish(self, *, abort: bool = False) -> list[int]:
        if abort:
            self._abort.set()
        self._stop.set()
        if self._thread is not None:
            timeout = 5.0 if abort else self.config.drain_timeout + 5
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                raise TimeoutError("Rollout migration controller did not stop")
        if self.error is not None and not abort:
            raise RuntimeError("Rollout request migration failed") from self.error
        return self.remaining_workers.copy()

    def _current_readiness(self) -> dict | None:
        if self.config.policy != "cost_aware":
            return None
        if self.readiness_fn is not None:
            return self.readiness_fn(list(self.remaining_workers))
        storage = getattr(self.client, "storage", None)
        owner = getattr(getattr(self.client, "config", None), "job_name", "")
        return probe_peer_generation_readiness(
            storage, owner, default_switch_seconds=self.config.switch_overhead_seconds
        )

    def _run(self) -> None:
        try:
            while not self._stop.wait(self.config.check_interval):
                if len(self.remaining_workers) <= 1:
                    return
                readiness = self._current_readiness()
                if readiness is not None:
                    plan = ray.get(self.manager.global_load_balancer.claim_migration.remote(readiness=readiness))
                else:
                    plan = ray.get(self.manager.global_load_balancer.claim_migration.remote())
                if plan is not None:
                    self._retire(plan)
                    if self.config.policy != "cost_aware" or len(self.remaining_workers) <= 1:
                        return
        except Exception as exc:
            if self._abort.is_set():
                return
            self.error = exc
            logger.exception("Rollout request migration failed")
            self.client.crash()
            ray.get(self.manager.global_load_balancer.fail_generation.remote(str(exc)), timeout=5)

    def _retire(self, plan: dict) -> None:
        workers = plan["workers"]
        replicas = self.manager.get_replicas()
        requests = []
        for worker in workers:
            if plan["requests"][worker]:
                for server in replicas[worker].servers:
                    requests.append(server.migrate_requests.remote(plan["requests"][worker]))
        if requests:
            ray.get(requests, timeout=self.config.drain_timeout)
        deadline = time.monotonic() + self.config.drain_timeout
        while ray.get(self.manager.global_load_balancer.outstanding_on_workers.remote(workers)):
            if self._abort.is_set():
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Rollout workers {workers} did not drain before migration timeout")
            time.sleep(0.01)
        if self._abort.is_set():
            return
        for worker in workers:
            ray.get(
                [server.wait_for_requests_to_drain.remote() for server in replicas[worker].servers],
                timeout=self.config.drain_timeout,
            )
        if self._abort.is_set():
            return
        self.checkpoint_manager.suspend_tenant_replicas([replicas[worker] for worker in workers])
        self.client.release_generate_workers(workers)
        self.remaining_workers = [worker for worker in self.remaining_workers if worker not in workers]
        entry = {
            "released_workers": list(workers),
            "migrated_requests": sum(len(plan["requests"][worker]) for worker in workers),
        }
        if "metrics" in plan:
            entry["decision"] = plan["metrics"]
        self.history.append(entry)
        logger.info("Elastic rollout consolidated requests and released workers %s", workers)
