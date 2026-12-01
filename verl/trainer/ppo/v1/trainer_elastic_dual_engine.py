"""Resident elasticity, original Weave request aggregation, and fixed dual Engines."""

import logging
import time
from copy import deepcopy

import ray
from omegaconf import open_dict

from verl.experimental.elastic.dual_engine_manager import DualEngineCheckpointManager, DualEngineManager
from verl.experimental.elastic.storage import read_json, write_json
from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_elastic_resident import PPOTrainerElasticResident
from verl.trainer.ppo.v1.trainer_separate_async import HybridEngineMode
from verl.trainer.ppo.v1.trainer_weave import PPOTrainerWeaveSeparate

logger = logging.getLogger(__name__)


@register_trainer("elastic_dual_engine_separate")
class PPOTrainerElasticDualEngine(PPOTrainerElasticResident):
    _supports_request_migration = True

    def __init__(self, config):
        self._joint_migrations = []
        self._initial_dual_pids = None
        super().__init__(config)

    def _build_llm_server_manager_now(self, resource_pool, name_suffix):
        config = deepcopy(self.config)
        with open_dict(config.actor_rollout_ref.rollout):
            config.actor_rollout_ref.rollout.n_gpus_per_node = self.rollout_capacity
        return DualEngineManager(config)

    def _setup(self):
        PPOTrainerWeaveSeparate._run_parallel_disagg_setup(self)
        self.standalone_server_manager = self.llm_server_manager
        self._set_active_transport()
        self.current_mode = HybridEngineMode.TRAINER

    def _set_active_transport(self):
        self.checkpoint_manager = DualEngineCheckpointManager(self.actor_rollout_wg, self.llm_server_manager)
        self.standalone_checkpoint_manager = self.checkpoint_manager

    def _suspend_initial_rollout(self):
        wait_fn = getattr(self.llm_server_manager, "wait_published", None)
        if wait_fn is not None:
            wait_fn()
        if self.llm_server_manager.active_workers:
            raise RuntimeError("A newly initialized task must not own generation leases")
        if self.llm_server_manager.step != self.global_steps:
            raise RuntimeError("Initial full CPU weight publication is incomplete")

    def _prepare_added_rollout_slots(self):
        # Publication already covers physical capacity; added slots wake only
        # when their next generation lease is granted.
        wait_fn = getattr(self.llm_server_manager, "wait_published", None)
        if wait_fn is not None:
            wait_fn()
        if self.llm_server_manager.step != self.global_steps:
            raise RuntimeError("Expanded rollout slots have no current CPU weight version")

    def _selected_workers(self, worker_ids):
        if len(set(worker_ids)) != len(worker_ids):
            raise ValueError("Generation worker IDs must be distinct")
        selected = [slot for slot in self.rollout_slots if slot in worker_ids]
        if not selected:
            raise RuntimeError("No allocated generation worker belongs to the active resident slots")
        return selected

    def _weave_activate_generate(self, worker_ids):
        selected = self._selected_workers(worker_ids)
        started = time.monotonic()
        self.standalone_server_manager.activate(selected)
        self._add_standalone_replicas(self._standalone_replicas_for_workers(selected))
        self._weave_active_gen_workers = selected
        self._durations["switch"] = time.monotonic() - started
        self._generation_started = time.monotonic()
        logger.info(
            "RESIDENT generation step=%d rollout_dp=%d workers=%s",
            self.global_steps,
            self.active_rollout_dp,
            selected,
        )

    def _weave_deactivate_generate(self, worker_ids):
        selected = self._selected_workers(worker_ids)
        self._remove_standalone_replicas(self._standalone_replicas_for_workers(selected))
        self.standalone_server_manager.release(selected)

    def _dual_tail_readiness(self, active_workers: list[int]) -> dict:
        from verl.experimental.weave.runtime import probe_peer_generation_readiness

        info = probe_peer_generation_readiness(
            self.weave_client.storage,
            self.weave_client.config.job_name,
            default_switch_seconds=self._weave_migration_config.switch_overhead_seconds,
        )
        candidates = info.get("candidates", [])
        if not candidates or not active_workers:
            return info
        try:
            replicas = self.llm_server_manager.get_replicas()
            statuses = ray.get([replicas[w].slot.status.remote() for w in active_workers])
            published_any = any(peer in slot.get("published_steps", {}) for peer in candidates for slot in statuses)
            prewarmed_any = any(
                slot.get("prepared") is not None and slot["prepared"].get("task") in candidates for slot in statuses
            )
            if prewarmed_any:
                info["switch_seconds"] = 0.12
            elif published_any:
                info["switch_seconds"] = 0.25
        except Exception:
            pass
        return info

    def _weave_start_migration(self):
        if self._weave_migration_config.policy == "cost_aware":
            from verl.experimental.weave.runtime import MigrationController

            self._weave_migration = MigrationController(
                self.weave_client,
                self.standalone_server_manager,
                self.standalone_checkpoint_manager,
                self._weave_active_gen_workers,
                self._weave_migration_config,
                readiness_fn=self._dual_tail_readiness,
            )
            self._weave_migration.start()
            return
        PPOTrainerWeaveSeparate._weave_start_migration(self)

    def _weave_finish_migration(self):
        controller = self._weave_migration
        PPOTrainerWeaveSeparate._weave_finish_migration(self)
        if controller is not None:
            self._joint_migrations.extend({"step": self.global_steps, **entry} for entry in controller.history)

    def _update_standalone_weights(self):
        if self._training_started is not None:
            self._durations["train"] = time.monotonic() - self._training_started
        return self.standalone_checkpoint_manager.update_weights(
            self.global_steps,
            prepare_slots=self.rollout_slots,
            async_prepare=True,
        )

    def _write_resident_state(self):
        wait_fn = getattr(self.llm_server_manager, "wait_published", None)
        if wait_fn is not None:
            wait_fn()
        super()._write_resident_state()
        path = self.control_dir / "resident.json"
        state = read_json(path)
        state["rollout_backend"] = "fixed_dual_engine"
        state["long_tail_policy"] = (
            "cost_readiness_aware" if self._weave_migration_config.policy == "cost_aware" else "original_weave"
        )
        state["migrations"] = self._joint_migrations
        state["dual_engine_slots"] = [
            ray.get(replica.slot.status.remote()) for replica in self.llm_server_manager.get_replicas()
        ]
        pids = [engine["workers"][0]["pid"] for slot in state["dual_engine_slots"] for engine in slot["engines"]]
        if self._initial_dual_pids is None:
            self._initial_dual_pids = pids
        elif pids != self._initial_dual_pids:
            raise RuntimeError("A physical dual Engine worker restarted during resident resizing")
        state["dual_engine_initial_pids"] = self._initial_dual_pids
        state["dual_engine_snapshot_unix"] = time.time()
        write_json(path, state)
