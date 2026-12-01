from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import ray
from omegaconf import OmegaConf

from verl.experimental.elastic.local import PhasePolicy
from verl.experimental.elastic.rollout_migration import (
    MigrationConfig,
    MigrationController,
    MigrationLLMServerClient,
    MigrationLoadBalancer,
)
from verl.experimental.weave.protocol import Event, EventType, Phase
from verl.experimental.weave.resource_manager import JobStatus, ResourceManager
from verl.trainer.ppo.v1.trainer_elastic import PPOTrainerElasticSeparate
from verl.trainer.ppo.v1.trainer_elastic_dual_engine import PPOTrainerElasticDualEngine
from verl.trainer.ppo.v1.trainer_elastic_resident import PPOTrainerElasticResident
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync


def test_elastic_migration_config_overrides_legacy_and_does_not_require_its_settings():
    config = OmegaConf.create(
        {"trainer": {"v1": {"weave": {"migration": {"enabled": True}}, "elastic": {"migration": None}}}}
    )
    assert PPOTrainerElasticSeparate._migration_config(config).enabled
    config.trainer.v1.elastic.migration = {"enabled": False, "policy": "cost_aware"}
    assert not PPOTrainerElasticSeparate._migration_config(config).enabled
    del config.trainer.v1.weave
    assert PPOTrainerElasticResident._migration_config(config).policy == "cost_aware"


@pytest.mark.parametrize(("ratio", "peer_slots"), [(1.0, [0]), (0.5, [0, 1])])
def test_resident_migration_hands_off_before_rollout_finishes(tmp_path, monkeypatch, ratio, peer_slots):
    mapping = tmp_path / "mapping.txt"
    mapping.write_text("A 0 0\nB 0 0\n")
    resources = ResourceManager("gen", [0, 1, 2], "train", [0], mapping)
    resources.register_job(JobStatus("A", Phase.GENERATE, 1, [0, 1, 2], [0]))
    resources.register_job(JobStatus("B", Phase.GENERATE, 1, peer_slots, [0]))
    for _ in range(3):
        resources.allocate_worker("A", "gen")
    metadata = {name: dict(rollout_seconds=1, switch_seconds=0, deadline_unix=None) for name in ("A", "B")}
    policy = PhasePolicy({}, metadata, min_concurrency_ratio=ratio)
    queue = [Event("B", EventType.READY, phase=Phase.GENERATE)]
    assert policy(queue, resources, 0) is None

    def remote(fn):
        return SimpleNamespace(remote=fn)

    calls = []
    balancer = MigrationLoadBalancer(servers={})
    replicas = [
        SimpleNamespace(
            server_address=f"s{index}",
            server_handle=object(),
            servers=[
                SimpleNamespace(
                    migrate_requests=remote(lambda ids: calls.append(("abort", ids))),
                    wait_for_requests_to_drain=remote(lambda: calls.append(("drain",))),
                )
            ],
        )
        for index in range(3)
    ]
    manager = SimpleNamespace(
        get_replicas=lambda: replicas,
        global_load_balancer=SimpleNamespace(
            begin_phase=remote(balancer.begin_phase),
            outstanding_on_workers=remote(balancer.outstanding_on_workers),
            add_servers=remote(balancer.add_servers),
            remove_servers=remote(balancer.remove_servers),
        ),
    )

    def release(workers):
        calls.append(("release", workers))
        resources.release("A", "gen", workers)

    trainer = PPOTrainerElasticResident.__new__(PPOTrainerElasticResident)
    trainer.rollout_slots = [0, 1]
    trainer.active_rollout_dp = 2
    trainer.global_steps = 1
    trainer._durations = {}
    trainer.standalone_server_manager = manager
    trainer.standalone_checkpoint_manager = SimpleNamespace(
        resume_tenant_replicas=lambda _: None,
        suspend_tenant_replicas=lambda items: calls.append(("sleep", [item.server_address for item in items])),
    )
    trainer.weave_client = SimpleNamespace(release_generate_workers=release, finish_phase=Mock(), wait_for_phase=Mock())
    trainer._weave_migration_config = MigrationConfig(enabled=True, check_interval=0.1, min_elapsed=0)
    monkeypatch.setattr(ray, "get", lambda value, **kwargs: value)
    monkeypatch.setattr(MigrationController, "start", lambda self: None)
    monkeypatch.setattr(PPOTrainerSeparateAsync, "on_sample_end", lambda self: None)
    trainer._weave_activate_generate([0, 1, 2])
    trainer._weave_start_migration()
    assert balancer.acquire_generation("session", "request")[0] == "s0"
    plan = balancer.claim_migration(now=balancer._aggregation.start_time + 1)
    assert plan == {"workers": [0], "requests": {0: ["request"]}}
    balancer.finish_generation("s0", "request")
    assert balancer.acquire_generation("session", "resumed")[0] == "s1"
    trainer._weave_migration._retire(plan)
    assert calls == [("abort", ["request"]), ("drain",), ("sleep", ["s0"]), ("release", [0])]
    events = policy(queue, resources, 0)
    assert events[0].job_name == "B"
    assert [event.worker_id for event in events[1:]] == ["0"]
    assert resources.gen_resource_mapping == {0: "B", 1: "A", 2: "A"}

    balancer.finish_generation("s1", "resumed")
    trainer.on_sample_end()
    assert calls[-2:] == [("sleep", ["s1"]), ("release", [1])]
    trainer.weave_client.finish_phase.assert_called_once_with(Phase.GENERATE)
    assert trainer.rollout_slots == [0, 1]


def test_elastic_trainers_use_elastic_rollout_migration_classes(monkeypatch):
    def remote(fn):
        return SimpleNamespace(remote=fn)

    replicas = [SimpleNamespace(server_address=f"s{i}", server_handle=object(), servers=[]) for i in range(2)]
    balancer = MigrationLoadBalancer(servers={})
    seen_client_cls = []
    manager = SimpleNamespace(
        get_replicas=lambda: replicas,
        get_client=lambda client_cls=None: seen_client_cls.append(client_cls) or client_cls,
        global_load_balancer=SimpleNamespace(begin_phase=remote(balancer.begin_phase)),
    )
    monkeypatch.setattr(ray, "get", lambda value, **kwargs: value)
    monkeypatch.setattr(MigrationController, "start", lambda self: None)

    for trainer_cls in (PPOTrainerElasticSeparate, PPOTrainerElasticResident, PPOTrainerElasticDualEngine):
        trainer = trainer_cls.__new__(trainer_cls)
        trainer.standalone_server_manager = manager
        trainer.standalone_checkpoint_manager = SimpleNamespace()
        trainer.weave_client = SimpleNamespace()
        trainer._weave_active_gen_workers = [0, 1]
        trainer._weave_migration_config = MigrationConfig(enabled=True, policy="static")
        assert trainer.get_llm_client() is MigrationLLMServerClient
        trainer._weave_start_migration()
        assert isinstance(trainer._weave_migration, MigrationController)
    assert seen_client_cls == [MigrationLLMServerClient] * 3


def test_stop_failed_rollout_crashes_first_and_aborts_stuck_drain(monkeypatch):
    import threading
    import time

    def remote(fn):
        return SimpleNamespace(remote=fn)

    events = []
    drain_started = threading.Event()
    balancer = MigrationLoadBalancer(servers={})
    replicas = [
        SimpleNamespace(
            server_address=f"s{i}",
            server_handle=object(),
            servers=[SimpleNamespace(migrate_requests=remote(lambda ids: None))],
        )
        for i in range(2)
    ]

    def outstanding(_workers):
        drain_started.set()
        return 1

    manager = SimpleNamespace(
        get_replicas=lambda: replicas,
        global_load_balancer=SimpleNamespace(
            begin_phase=remote(balancer.begin_phase),
            claim_migration=remote(lambda **kwargs: {"workers": [0], "requests": {0: ["req"]}}),
            outstanding_on_workers=remote(outstanding),
            fail_generation=remote(lambda msg: None),
        ),
    )
    monkeypatch.setattr(ray, "get", lambda value, **kwargs: value)

    controller = MigrationController(
        SimpleNamespace(crash=lambda: None),
        manager,
        SimpleNamespace(suspend_tenant_replicas=lambda items: events.append("suspend")),
        [0, 1],
        MigrationConfig(enabled=True, check_interval=0.01, min_elapsed=0, drain_timeout=60.0),
    )
    controller.start()
    assert drain_started.wait(timeout=2.0)

    trainer = PPOTrainerElasticSeparate.__new__(PPOTrainerElasticSeparate)
    trainer._weave_migration = controller
    trainer._weave_active_gen_workers = [0, 1]
    trainer.weave_client = SimpleNamespace(crash=lambda: events.append("crash"))

    orig_finish = controller.finish

    def tracked_finish(*, abort=False):
        events.append(f"finish(abort={abort})")
        return orig_finish(abort=abort)

    monkeypatch.setattr(controller, "finish", tracked_finish)
    started = time.monotonic()
    trainer._stop_failed_rollout()
    elapsed = time.monotonic() - started
    assert elapsed < 2.0
    assert events == ["crash", "finish(abort=True)"]
    assert trainer._weave_migration is None
