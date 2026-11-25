"""ABBA comparison of cached WEAVE and prepared dual Engine handoffs."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import ray
import torch
from transformers import AutoModelForCausalLM

from verl.experimental.elastic.dual_engine import DualEngineSlot, RayEngine, SharedDualEngineSlot, layout_signature
from verl.experimental.weave.placement import SharedPoolSpec, create_detached_pool
from verl.workers.config import HFModelConfig, RolloutConfig


def summarize(values):
    return {
        "samples": len(values),
        "mean_seconds": statistics.mean(values),
        "median_seconds": statistics.median(values),
        "p95_seconds": statistics.quantiles(values, n=100, method="inclusive")[94],
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


class SwitchBenchmark(SharedDualEngineSlot):
    async def compare(self, image_a, image_b, signature, prompt, expected, samples, warmup):
        images = {"A": image_a, "B": image_b}
        states = ["level2", "level2"]
        rows = []
        initial = [await server.image_status.remote() for server in self.servers]
        initial_pids = [worker["pid"] for server in initial for worker in server["workers"]]
        assert len(initial_pids) == 2

        async def normalize():
            for index, state in enumerate(states):
                if state == "awake":
                    await self.servers[index].sleep_image.remote()
                    states[index] = "level2"
            for index, state in enumerate(states):
                if state == "level1":
                    await self.servers[index].resume_tenant.remote()
                    await self.servers[index].sleep_image.remote()
                    states[index] = "level2"

        def request(identifier):
            return {
                "prompt_ids": prompt,
                "request_id": identifier,
                "sampling_params": {"max_tokens": 1, "temperature": 0, "ignore_eos": True, "logprobs": True},
            }

        for block, mode in enumerate(("weave", "dual", "dual", "weave")):
            await normalize()
            print(f"BLOCK {block} {mode}", flush=True)
            if mode == "weave":
                for index, task in enumerate(("A", "B")):
                    server = self.servers[index]
                    await server.prepare_image.remote(task, 0, images[task])
                    await server.activate_image.remote(task, 0)
                    output = await server.generate.remote(**request(f"init-{block}-{task}"))
                    assert output.token_ids == [expected[task]]
                    await server.suspend_tenant.remote()
                    states[index] = "level1"
                active = None
            else:
                self.slot = DualEngineSlot([RayEngine(server) for server in self.servers], signature)

            for step in range(warmup + samples):
                index = step % 2
                task = ("A", "B")[index]
                if mode == "dual":
                    preparation = await self.slot.publish(task, step, images[task], signature)
                    started = time.monotonic()
                    await self.slot.activate(task, step)
                    switched = time.monotonic()
                    output = await self.slot.generate(task, step, **request(f"{mode}-{block}-{step}"))
                    first_token = time.monotonic()
                    detail = dict(self.slot.history[-1])
                    detail["prepare_seconds"] = preparation["prepare_seconds"]
                    workers = detail["activate_metrics"]["workers"]
                    assert all(worker["bytes"] > 0 and worker["bytes"] == worker["pinned_bytes"] for worker in workers)
                    await self.slot.release(task)
                    states[:] = ["awake" if item == index else "level2" for item in range(2)]
                else:
                    started = time.monotonic()
                    if active is not None:
                        await self.servers[active].suspend_tenant.remote()
                        states[active] = "level1"
                    slept = time.monotonic()
                    await self.servers[index].resume_tenant.remote()
                    switched = time.monotonic()
                    states[index] = "awake"
                    active = index
                    output = await self.servers[index].generate.remote(**request(f"{mode}-{block}-{step}"))
                    first_token = time.monotonic()
                    detail = {"suspend_seconds": slept - started, "resume_seconds": switched - slept}
                assert output.token_ids == [expected[task]], (mode, task, output.token_ids, expected)
                assert states.count("awake") == 1
                if step >= warmup:
                    rows.append(
                        {
                            "block": block,
                            "mode": mode,
                            "task": task,
                            "switch_seconds": switched - started,
                            "switch_to_first_token_seconds": first_token - started,
                            "detail": detail,
                        }
                    )
            status = [await server.image_status.remote() for server in self.servers]
            assert [worker["pid"] for server in status for worker in server["workers"]] == initial_pids
        await normalize()
        return {"rows": rows, "stable_worker_pids": initial_pids, "engine_count": len(self.servers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-block", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("gpu-memory-utilization must be between zero and one")
    if args.samples_per_block < 4 or args.samples_per_block % 2 or args.warmup < 2 or args.warmup % 2:
        parser.error("Use an even sample count >=4 and an even warmup count >=2")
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
        max_model_len=512,
        max_num_seqs=8,
        prompt_length=128,
        response_length=16,
    )
    config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(model=model_config, rollout=rollout))
    signature = layout_signature(config)
    reference = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).eval()
    prompt = model_config.tokenizer.encode("The capital of France is", add_special_tokens=False)
    tokens = torch.tensor([prompt])
    norm = reference.model.norm.weight.detach().clone()
    images, expected = {}, {}
    for task, factor in (("A", 1), ("B", -1)):
        with torch.no_grad():
            reference.model.norm.weight.copy_(norm * factor)
            expected[task] = reference(tokens).logits[0, -1].argmax().item()
        images[task] = {name: tensor.detach().clone() for name, tensor in reference.state_dict().items()}
    assert expected["A"] != expected["B"]
    del reference

    ray.init(num_cpus=12, num_gpus=1, include_dashboard=False)
    pool, owner = None, None
    try:
        from ray.util.placement_group import remove_placement_group

        image_a, image_b = ray.put(images["A"]), ray.put(images["B"])
        del images
        pool = create_detached_pool(SharedPoolSpec(f"switch_benchmark_{os.getpid()}", 1, 2))
        owner = ray.remote(SwitchBenchmark).options(num_cpus=0, max_concurrency=128).remote()
        ray.get(owner.initialize.remote(config, pool.id.hex()), timeout=300)
        result = ray.get(
            owner.compare.remote(image_a, image_b, signature, prompt, expected, args.samples_per_block, args.warmup),
            timeout=1200,
        )
        result["summaries"] = {
            mode: {
                field: summarize([row[field] for row in result["rows"] if row["mode"] == mode])
                for field in ("switch_seconds", "switch_to_first_token_seconds")
            }
            for mode in ("weave", "dual")
        }
        result["passed"] = all(
            result["summaries"]["dual"][field][stat] < result["summaries"]["weave"][field][stat]
            for field in ("switch_seconds", "switch_to_first_token_seconds")
            for stat in ("mean_seconds", "median_seconds", "p95_seconds")
        )
        result["method"] = {
            "order": ["weave", "dual", "dual", "weave"],
            "warmup_per_block": args.warmup,
            "samples_per_block": args.samples_per_block,
            "shared_engine_processes": True,
            "layout": "Qwen3 BF16, TP=DP=PP=1, eager, max_model_len=512, max_num_seqs=8",
            "switch_boundary": "Before source sleep through completed destination restore/cache-reset/resume",
            "first_token_boundary": "Same start through verified next-task one-token generation response",
            "excluded": "Initialization, CPU image preparation, training, weight updates and scheduler queues",
            "correctness": "Two distinct full-weight images checked against HF CPU argmax after every activation",
            "limitations": "Single CUDA GPU and compatible architecture only; not end-to-end scheduler throughput",
        }
        result["expected_tokens"] = expected
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summaries"], indent=2), flush=True)
        if not result["passed"]:
            raise RuntimeError(
                "Dual Engine did not beat cached WEAVE on all mean/median/p95 switch and first-token metrics"
            )
    finally:
        if owner is not None:
            ray.get(owner.close.remote())
            ray.kill(owner, no_restart=True)
        if pool is not None:
            remove_placement_group(pool)
        ray.shutdown()


if __name__ == "__main__":
    main()
