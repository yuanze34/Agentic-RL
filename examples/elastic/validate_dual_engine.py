"""Real full-weight A/B/C/A rotation on one fixed two-Engine rollout slot."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import ray
import torch
from transformers import AutoModelForCausalLM

from verl.experimental.elastic.dual_engine import NAMESPACE, SharedDualEngineSlot, layout_signature
from verl.experimental.weave.placement import SharedPoolSpec, create_detached_pool
from verl.workers.config import HFModelConfig, RolloutConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("gpu-memory-utilization must be between zero and one")
    args.output.mkdir(parents=True, exist_ok=False)
    model_config = HFModelConfig(path=args.model)
    rollout = RolloutConfig(
        name="vllm",
        nnodes=1,
        n_gpus_per_node=1,
        tensor_model_parallel_size=1,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
        enforce_eager=True,
        load_format="auto",
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=4096,
        max_num_seqs=8,
        prompt_length=128,
        response_length=16,
    )
    config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(model=model_config, rollout=rollout))
    signature = layout_signature(config)
    reference = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).eval()
    prompt = model_config.tokenizer.encode("The capital of France is", add_special_tokens=False)
    tokens = torch.tensor([prompt])
    initial_norm = reference.model.norm.weight.detach().clone()
    images = {}
    expected = {}
    for task, factor in (("A", 1), ("B", -1), ("C", 0)):
        with torch.no_grad():
            reference.model.norm.weight.copy_(initial_norm * factor)
            expected[task] = reference(tokens).logits[0, -1].argmax().item()
        images[task] = {name: tensor.detach().clone() for name, tensor in reference.state_dict().items()}
    assert len(set(expected.values())) == 3, expected
    del reference
    ray.init(num_cpus=12, num_gpus=1, include_dashboard=False)
    pool = None
    owner = None
    try:
        from ray.util.placement_group import remove_placement_group

        image_refs = {task: ray.put(image) for task, image in images.items()}
        del images
        pool = create_detached_pool(SharedPoolSpec(f"dual_validate_{os.getpid()}", 1, 2))
        owner = ray.remote(SharedDualEngineSlot).options(num_cpus=0, namespace=NAMESPACE, max_concurrency=128).remote()
        ray.get(owner.initialize.remote(config, pool.id.hex()), timeout=300)
        outputs = []
        statuses = []
        pids = None
        prepublished = set()
        overlap_verified = False
        overlap_tokens = 3072
        for step, task in enumerate(("A", "B", "C", "A")):
            if (task, step) not in prepublished:
                ray.get(owner.publish.remote(task, step, image_refs[task], signature), timeout=120)
            prepared = ray.get(owner.status.remote())
            standby = prepared["engines"][0 if prepared["active"] is None else 1 - prepared["active"]]
            assert standby["sleeping"] and all(worker["cpu_image"] for worker in standby["workers"])
            assert all(worker["cpu_backup_bytes"] == 0 for worker in standby["workers"])
            assert all(
                worker["cpu_image_bytes"] > 0 and worker["cpu_image_bytes"] == worker["cpu_image_pinned_bytes"]
                for worker in standby["workers"]
            )
            ray.get(owner.activate.remote(task, step), timeout=120)
            output = ray.get(
                owner.generate.remote(
                    task,
                    step,
                    prompt_ids=prompt,
                    request_id=f"dual-{task}-{step}",
                    sampling_params={"max_tokens": 1, "temperature": 0, "ignore_eos": True, "logprobs": True},
                ),
                timeout=60,
            )
            assert output.token_ids == [expected[task]], (task, output, expected)
            assert output.extra_fields["task"] == task and output.extra_fields["global_steps"] == step
            status = ray.get(owner.status.remote())
            assert status["engine_count"] == 2
            assert sum(not engine["sleeping"] for engine in status["engines"]) == 1
            current_pids = [worker["pid"] for engine in status["engines"] for worker in engine["workers"]]
            if pids is None:
                pids = current_pids
            assert current_pids == pids
            usage = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                text=True,
            )
            memory = {int(pid): int(mib) * 1024**2 for pid, mib in (line.split(",") for line in usage.splitlines())}
            for engine in status["engines"]:
                for worker in engine["workers"]:
                    worker["nvml_bytes"] = memory[worker["pid"]]
            awake = status["engines"][status["active"]]["workers"][0]
            asleep = status["engines"][1 - status["active"]]["workers"][0]
            assert awake["nvml_bytes"] - asleep["nvml_bytes"] > 0.8 * asleep["virtual_pool_bytes"]
            outputs.append({"task": task, "step": step, "tokens": output.token_ids})
            statuses.append(status)
            if step == 0:
                request = {
                    "prompt_ids": prompt,
                    "sampling_params": {"max_tokens": overlap_tokens, "temperature": 0, "ignore_eos": True},
                }
                baseline = ray.get(owner.generate.remote("A", 0, request_id="baseline", **request), timeout=120)
                pending = owner.generate.remote("A", 0, request_id="overlap", **request)
                deadline = time.monotonic() + 10
                while ray.get(owner.status.remote())["inflight"] != 1:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Generation did not enter the slot before standby preparation")
                    time.sleep(0.01)
                preparation = ray.get(owner.publish.remote("B", 1, image_refs["B"], signature), timeout=120)
                assert not ray.wait([pending], timeout=0)[0], "Generation finished before standby preparation"
                prepublished.add(("B", 1))
                concurrent = ray.get(pending, timeout=120)
                assert concurrent.token_ids == baseline.token_ids
                assert len(concurrent.token_ids) == overlap_tokens
                assert concurrent.extra_fields["task"] == "A" and concurrent.extra_fields["global_steps"] == 0
                overlap_verified = True
            ray.get(owner.release.remote(task))
        result = {
            "verified": True,
            "expected_tokens": expected,
            "outputs": outputs,
            "engine_count": 2,
            "stable_worker_pids": pids,
            "generation_preparation_overlap_verified": overlap_verified,
            "overlap_token_count": overlap_tokens,
            "overlap_preparation_seconds": preparation["prepare_seconds"],
            "switches": statuses[-1]["history"],
            "statuses": statuses,
            "limitations": "Single-GPU BF16 Qwen3 validation; no 27B/NPU latency acceptance claim.",
        }
        (args.output / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({key: value for key, value in result.items() if key != "statuses"}, indent=2), flush=True)
    finally:
        if owner is not None:
            try:
                ray.get(owner.close.remote(), timeout=30)
            finally:
                ray.kill(owner, no_restart=True)
        if pool is not None:
            remove_placement_group(pool)
        ray.shutdown()


if __name__ == "__main__":
    main()
