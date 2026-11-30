"""Exclusive separated PPO without a rollout Engine on the training GPU."""

from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_separate_async import HybridEngineMode
from verl.trainer.ppo.v1.trainer_weave import PPOTrainerWeaveSeparate
from verl.utils.config import omega_conf_to_dataclass


@register_trainer("independent_separate")
class PPOTrainerIndependentSeparate(PPOTrainerWeaveSeparate):
    _deferred_tenant_weight_sync = False

    def _build_llm_server_manager_now(self, resource_pool, name_suffix):
        return self._create_standalone_server_manager(start_rank=0)

    def _get_initial_checkpoint_engine_config(self):
        return omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)

    def _setup(self):
        PPOTrainerWeaveSeparate._run_parallel_disagg_setup(self)
        self.standalone_server_manager = self.llm_server_manager
        self.standalone_checkpoint_manager = self.checkpoint_manager
        self.current_mode = HybridEngineMode.TRAINER

    def on_init_end(self):
        try:
            self.checkpoint_manager.update_weights(self.global_steps)
            self._remove_standalone_replicas(self.standalone_server_manager.get_replicas())
            self.checkpoint_manager.suspend_tenant_replicas()
            self.weave_client.finish_init()
        except BaseException:
            self.weave_client.crash()
            raise
