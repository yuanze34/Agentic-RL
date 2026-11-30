"""Trainer-facing adapters for shared rollout slots and CPU weight publication."""

from __future__ import annotations

import time
from dataclasses import dataclass

import ray
import torch

from verl.experimental.elastic.dual_engine import NAMESPACE, SharedDualEngineSlot, layout_signature, slot_name
from verl.experimental.elastic.dual_engine_vllm import pack_cpu_weights
from verl.experimental.separation.engine_workers import DetachActorWorker
from verl.experimental.weave.rollout import WeaveLoadBalancer
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.rollout.llm_server import LLMServerClient


class DualEngineWeightExportMixin:
    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def export_rollout_cpu_weights(self):
        # All FSDP ranks must participate in full-state export, even though
        # only rank zero returns the CPU image to the task controller.
        engine = self.actor.engine
        tensors, peft_config = engine.get_per_tensor_param()
        if peft_config is not None:
            raise ValueError("Dual Engine publication requires full-model weights")
        rank = torch.distributed.get_rank()
        image = {}
        for name, tensor in tensors:
            if rank == 0:
                image[name] = tensor.detach().to(device="cpu", copy=True)
        torch.cuda.synchronize()
        return image if rank == 0 else None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def export_packed_rollout_cpu_weights(self):
        # All FSDP ranks participate in full-state gather; rank zero packs
        # once into a flat zero-copy Ray plasma buffer.
        engine = self.actor.engine
        tensors, peft_config = engine.get_per_tensor_param()
        if peft_config is not None:
            raise ValueError("Dual Engine publication requires full-model weights")
        rank = torch.distributed.get_rank()
        if rank == 0:
            packed = pack_cpu_weights(tensors)
        else:
            for _ in tensors:
                pass
            packed = None
        torch.cuda.synchronize()
        return packed


class DualEngineActorWorker(DualEngineWeightExportMixin, DetachActorWorker):
    pass


class TaskEndpoint:
    """A CPU-only task proxy; it never creates an Engine."""

    def __init__(self, slot: ray.actor.ActorHandle, task: str, drain_timeout: float = 120):
        self.slot = slot
        self.task = task
        self.step: int | None = None
        self.drain_timeout = drain_timeout

    def set_step(self, step: int):
        self.step = step

    async def generate(self, **kwargs):
        if self.step is None:
            raise RuntimeError("Generation requested before a task weight version was published")
        return await self.slot.generate.remote(self.task, self.step, **kwargs)

    async def migrate_requests(self, request_ids):
        if self.step is None:
            raise RuntimeError("Migration requested before a task weight version was published")
        return await self.slot.migrate_requests.remote(self.task, self.step, request_ids)

    async def wait_for_requests_to_drain(self):
        if self.step is None:
            raise RuntimeError("Request drain requested before a task weight version was published")
        return await self.slot.wait_for_requests_to_drain.remote(self.task, self.step, self.drain_timeout)


@dataclass
class SharedReplica:
    replica_rank: int
    server_address: str
    server_handle: ray.actor.ActorHandle
    slot: ray.actor.ActorHandle

    @property
    def servers(self):
        return [self.server_handle]

    async def sleep(self):
        # Initial setup has no task lease or device-resident task weights.
        return


class DualEngineManager:
    def __init__(self, config):
        self.config = config
        self.task = config.trainer.v1.weave.job_name
        self.signature = layout_signature(config)
        self.step = None
        self.active_workers: set[int] = set()
        self._pending_publish: list[ray.ObjectRef] = []
        placements = config.trainer.v1.weave.gen_replica_placements
        if not placements or len(placements) != config.actor_rollout_ref.rollout.n_gpus_per_node:
            raise ValueError("Dual Engine rollout requires explicit shared placement metadata for every slot")
        self.rollout_replicas = []
        owner_cls = ray.remote(SharedDualEngineSlot)
        slots = []
        for placement in placements:
            slot = owner_cls.options(
                name=slot_name(placement["id"]),
                namespace=NAMESPACE,
                get_if_exists=True,
                lifetime="detached",
                num_cpus=0,
                max_concurrency=128,
            ).remote()
            slots.append((slot, placement))
        ray.get([slot.initialize.remote(config, placement["id"]) for slot, placement in slots])
        for index, (slot, placement) in enumerate(slots):
            endpoint = (
                ray.remote(TaskEndpoint)
                .options(num_cpus=0, max_concurrency=128)
                .remote(slot, self.task, config.trainer.v1.weave.migration.drain_timeout)
            )
            self.rollout_replicas.append(SharedReplica(index, f"dual://{self.task}/{placement['id']}", endpoint, slot))
        self.server_addresses = [replica.server_address for replica in self.rollout_replicas]
        self.server_handles = [replica.server_handle for replica in self.rollout_replicas]
        self.global_load_balancer = ray.remote(WeaveLoadBalancer).options(num_cpus=0).remote(servers={})

    def get_replicas(self):
        return self.rollout_replicas

    def get_client(self, client_cls=LLMServerClient):
        return client_cls(config=self.config, load_balancer_handle=self.global_load_balancer)

    def wait_published(self) -> float:
        if not self._pending_publish:
            return 0.0
        started = time.monotonic()
        pending = self._pending_publish
        self._pending_publish = []
        ray.get(pending)
        return time.monotonic() - started

    def publish(self, weights, step, *, prepare_slots=None, async_prepare: bool = False):
        started = time.monotonic()
        self.wait_published()
        targets = (
            {replica.replica_rank for replica in self.rollout_replicas} if prepare_slots is None else set(prepare_slots)
        )
        refs = [
            replica.slot.publish.remote(
                self.task,
                step,
                weights,
                self.signature,
                prepare=(replica.replica_rank in targets),
                preserve_standby=async_prepare,
            )
            for replica in self.rollout_replicas
        ]
        if async_prepare:
            self._pending_publish = refs
        else:
            ray.get(refs)
            self._pending_publish = []
        ray.get([replica.server_handle.set_step.remote(step) for replica in self.rollout_replicas])
        self.step = step
        return {"dual_engine/prepare_seconds": time.monotonic() - started}

    def activate(self, worker_ids):
        if self.step is None:
            raise RuntimeError("Cannot activate a task before weight publication")
        self.wait_published()
        ray.get([self.rollout_replicas[index].slot.activate.remote(self.task, self.step) for index in worker_ids])
        self.active_workers.update(worker_ids)

    def release(self, worker_ids):
        if len(set(worker_ids)) != len(worker_ids) or any(index not in self.active_workers for index in worker_ids):
            raise RuntimeError("Only active task-owned rollout workers may be released")
        ray.get([self.rollout_replicas[index].slot.release.remote(self.task) for index in worker_ids])
        self.active_workers.difference_update(worker_ids)


class DualEngineCheckpointManager:
    def __init__(self, actor_wg, manager):
        self.actor_wg = actor_wg
        self.manager = manager

    def update_weights(self, global_steps, *, prepare_slots=None, async_prepare: bool = False):
        started = time.monotonic()
        if hasattr(self.actor_wg, "export_packed_rollout_cpu_weights"):
            images = ray.get(self.actor_wg.export_packed_rollout_cpu_weights())
            nonempty = [image for image in images if image is not None]
            if len(nonempty) != 1 or not nonempty[0]:
                raise RuntimeError("FSDP export must return exactly one complete CPU image")
            payload = nonempty[0]
        else:
            images = ray.get(self.actor_wg.export_rollout_cpu_weights())
            nonempty = [image for image in images if image is not None]
            if len(nonempty) != 1 or not nonempty[0]:
                raise RuntimeError("FSDP export must return exactly one complete CPU image")
            payload = ray.put(nonempty[0])
        metrics = self.manager.publish(payload, global_steps, prepare_slots=prepare_slots, async_prepare=async_prepare)
        metrics["dual_engine/publish_seconds"] = time.monotonic() - started
        return metrics

    def suspend_tenant_replicas(self, replicas=None):
        selected = (
            [self.manager.rollout_replicas[index] for index in sorted(self.manager.active_workers)]
            if replicas is None
            else replicas
        )
        if any(
            not 0 <= replica.replica_rank < len(self.manager.rollout_replicas)
            or replica is not self.manager.rollout_replicas[replica.replica_rank]
            for replica in selected
        ):
            raise ValueError("Cannot suspend another task's dual Engine replicas")
        self.manager.release([replica.replica_rank for replica in selected])
