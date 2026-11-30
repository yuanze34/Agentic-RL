"""Trainer-side request aggregation and physical worker retirement."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict

import ray

from .migration import MigrationConfig

logger = logging.getLogger(__name__)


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
        self._thread: threading.Thread | None = None
        replicas = manager.get_replicas()
        ray.get(
            manager.global_load_balancer.begin_phase.remote(
                {worker: replicas[worker].server_address for worker in workers}, asdict(config)
            )
        )

    def start(self) -> None:
        if self.config.enabled and len(self.remaining_workers) > 1:
            self._thread = threading.Thread(target=self._run, name="weave-migration", daemon=True)
            self._thread.start()

    def finish(self) -> list[int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.config.drain_timeout + 5)
            if self._thread.is_alive():
                raise TimeoutError("WEAVE migration controller did not stop")
        if self.error is not None:
            raise RuntimeError("WEAVE request migration failed") from self.error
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
            self.error = exc
            logger.exception("WEAVE request migration failed")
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
            if time.monotonic() >= deadline:
                raise TimeoutError(f"WEAVE workers {workers} did not drain before migration timeout")
            time.sleep(0.01)
        for worker in workers:
            ray.get(
                [server.wait_for_requests_to_drain.remote() for server in replicas[worker].servers],
                timeout=self.config.drain_timeout,
            )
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
        logger.info("WEAVE consolidated requests and released rollout workers %s", workers)
