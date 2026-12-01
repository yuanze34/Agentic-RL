"""Matched fixed-budget resident/WEAVE/serial comparison with real PPO workers."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled", PYTHONPATH=str(ROOT), DEVICE="gpu")
os.environ["PATH"] = str(Path(sys.executable).parent) + ":" + os.environ["PATH"]

import ray  # noqa: E402

from verl.experimental.elastic.storage import read_json, write_json  # noqa: E402
from verl.experimental.weave.planner import build_plan  # noqa: E402


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path)
parser.add_argument(
    "--modes",
    nargs="+",
    choices=(
        "resident",
        "weave",
        "serial",
        "resident_static",
        "resident_calibrate",
        "resident_benefit",
        "resident_phase",
        "resident_wait",
        "weave_arrival",
    ),
    default=["resident", "weave", "serial", "resident_static"],
)
parser.add_argument("--a-steps", type=int, default=16)
parser.add_argument("--b-steps", type=int, default=4)
parser.add_argument("--tasks", type=int, choices=(2, 4), default=2)
parser.add_argument("--profiles", type=Path, help="Measured G/T/sync profiles for cost-gated resident modes")
parser.add_argument("--arrival-seconds", type=float, default=60, help="B arrival after the shared ready epoch")
parser.add_argument("--verify-only", action="store_true", help="Revalidate existing resident outputs without GPU work")
parser.add_argument("--debug-memory", action="store_true", help="Log resident storage ownership at safe boundaries")
parser.add_argument("--manifest", type=Path, default=ROOT / "examples/elastic/resident_shared_jobs.json")
parser.add_argument("--model", help="Local model path or Hugging Face model ID")
parser.add_argument("--data-dir", type=Path, help="Directory containing train.parquet and test.parquet")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--gpu-memory-utilization", type=float, help="Identical per-Engine budget in every mode")
parser.add_argument("--num-cpus", type=int, default=64, help="CPU resources for the owned local Ray cluster")
parser.add_argument("--timeout", type=int, default=3600, help="Timeout seconds per launcher")
parser.add_argument("--smoke", action="store_true", help="Functional short test; does not require nonzero learning")
args = parser.parse_args()
if args.num_cpus < 1 or args.timeout < 1 or args.seed < 0:
    parser.error("num-cpus and timeout must be positive; seed must be nonnegative")
if args.gpu_memory_utilization is not None and not 0 < args.gpu_memory_utilization < 1:
    parser.error("gpu-memory-utilization must be between zero and one")
if "resident_calibrate" in args.modes and (
    args.modes != ["resident_calibrate"] or args.tasks != 2 or args.a_steps < 12 or args.smoke
):
    parser.error("Calibration requires only resident_calibrate, two tasks, A>=12 steps and no --smoke")
policy_modes = {"resident_benefit", "resident_phase", "resident_wait"}
cost_aware = bool(set(args.modes) & (policy_modes | {"weave_arrival"}))
if cost_aware and (not set(args.modes) <= policy_modes | {"weave_arrival"} or args.profiles is None):
    parser.error("Arrival comparison requires --profiles and only resident policy/weave_arrival modes")
if not math.isfinite(args.arrival_seconds) or args.arrival_seconds < 0:
    parser.error("arrival-seconds must be finite and nonnegative")
if min(args.a_steps, args.b_steps) < 1:
    parser.error("Both tasks require positive step counts")
if "resident" in args.modes and args.a_steps <= args.b_steps + 1:
    parser.error("A needs at least two more steps than B to exercise completion-triggered expansion")
output = args.output or ROOT / "outputs" / f"resident-comparison-{datetime.now():%Y%m%d-%H%M%S}"
output.mkdir(parents=True, exist_ok=True)
source = read_json(args.manifest)
replacements = {
    "actor_rollout_ref.actor.data_loader_seed": str(args.seed),
    "actor_rollout_ref.actor.fsdp_config.seed": str(args.seed),
    "actor_rollout_ref.rollout.seed": str(args.seed),
    "data.seed": str(args.seed),
}
if args.model:
    replacements["actor_rollout_ref.model.path"] = json.dumps(args.model)
if args.data_dir:
    data_dir = args.data_dir.expanduser().resolve()
    for split, key in (("train", "train_files"), ("test", "val_files")):
        path = data_dir / f"{split}.parquet"
        if not path.is_file():
            parser.error(f"Missing dataset: {path}")
        replacements[f"data.{key}"] = json.dumps([str(path)])
if args.gpu_memory_utilization is not None:
    replacements["actor_rollout_ref.rollout.gpu_memory_utilization"] = str(args.gpu_memory_utilization)
source["overrides"] = [
    item for item in source["overrides"] if item.lstrip("+").split("=", 1)[0] not in replacements
] + [f"{key}={value}" for key, value in replacements.items()]
if args.tasks == 4:
    source["max_group_size"] = 4
    for name, slot in (("C", 0), ("D", 1)):
        task = json.loads(json.dumps(source["jobs"][1]))
        task["job_name"] = name
        task["overrides"] = [
            f"trainer.v1.elastic.resident.train_slots=[{slot}]",
            f"trainer.v1.elastic.resident.rollout_slots=[{slot}]",
        ]
        source["jobs"].append(task)
    source["jobs"][0]["overrides"] = [
        arg.replace("expand_after=B", "expand_after=[B,C,D]") for arg in source["jobs"][0]["overrides"]
    ]
    source["overrides"] = [
        arg.replace("pinned_use_cuda_host_register:True", "pinned_use_cuda_host_register:False")
        for arg in source["overrides"]
    ]
    source["overrides"].extend(
        [
            "++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.rebuild_group=True",
        ]
    )
common = [item for item in source["overrides"] if not item.startswith("trainer.v1.elastic.")]
if "resident_calibrate" in args.modes:
    rebuild = "++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.rebuild_group=True"
    source["overrides"].append(rebuild)
    common.append(rebuild)
if cost_aware:
    measured = read_json(args.profiles)
    if "contract" in measured:
        if measured["contract"]["seed"] != args.seed or measured["contract"]["overrides"] != common:
            parser.error("Profile model/data/seed/runtime overrides differ; recalibrate with the same settings")
steps = {task["job_name"]: args.a_steps if task["job_name"] == "A" else args.b_steps for task in source["jobs"]}
contract = {
    "benchmark_kind": "functional_smoke" if args.smoke else "training_comparison",
    "seed": args.seed,
    "steps": steps,
    "arrivals": {name: 0 for name in steps},
    "command": source["command"],
    "overrides": common,
    "budget_gpus": 4,
    "accounting": "All four GPUs billed from fresh owned Ray startup through cleanup, including dormant slots.",
    "resident": "Shared resident pools; A DP1 slot0, B DP1 slot1; A truly expands to DP2 after B completes.",
    "resident_static": "Same resident architecture and dormant capacity, A/B fixed DP1; no expansion.",
    "weave": "Unmodified original offline planner and separated execution, A DP2 and B DP1; both initially available.",
    "serial": "A DP2 then B DP1, separate single-tenant Weave executions; both available at t0.",
    "architecture_ablation": (
        "Resident modes omit unused hybrid rollout engines; "
        "resident_static controls for this separately from expansion."
    ),
    "limitations": "Single short sequential trial, no randomized cache isolation; not a convergence experiment.",
}
if "resident_calibrate" in args.modes:
    contract["benchmark_kind"] = "hardware_calibration"
    contract["calibration"] = "A DP2->1->2 at one-third/two-thirds of its steps; profile only peer-free steady steps."
if cost_aware:
    for key in ("resident", "resident_static", "weave", "serial"):
        del contract[key]
    contract.update(
        arrivals={name: 0 if name == "A" else args.arrival_seconds for name in steps},
        arrival_epoch="After both predeclared tenants finish initialization; initialization remains fully billed.",
        profiles=read_json(args.profiles),
        resident_benefit="A initially DP2, B initially DP1 slot1; cost-gated shrink/admit and later expansion.",
        resident_phase="Identical architecture and initial DP; phase-sharing admission without DP changes.",
        resident_wait="Identical architecture and initial DP; B waits for A to complete, no DP changes.",
        weave_arrival=(
            "Original Weave planner and FCFS (generate ratio0.5), A DP2/B DP1; migration enabled. "
            "Benchmark-only initial GENERATE gate for matching logical arrivals."
        ),
        architecture_ablation=(
            "Resident controls share an execution architecture; weave_arrival retains original separated/hybrid "
            "initialization. Its difference is overall system performance, not pure elastic-policy benefit."
        ),
        limitations=(
            "Preinitialized task batch, not arbitrary online engine registration. "
            "This is an allocation-policy ablation, not the original Weave or SOW independent baseline. "
            "Single short sequential trial, no randomized cache isolation or convergence claim."
        ),
    )
if args.tasks == 4 and not cost_aware:
    contract.update(
        resident="Four predeclared tenants, A/C DP1 slot0, B/D DP1 slot1; A expands to DP2 only after B/C/D complete.",
        resident_static="Same four-tenant resident architecture and dormant capacity; fixed DP1 without expansion.",
        weave="Original offline planner and separated execution, A DP2 and B/C/D DP1; all available at t0.",
        serial="A DP2 then B/C/D DP1, four single-tenant Weave executions; all available at t0.",
    )
if args.tasks == 4 and cost_aware:
    contract.update(
        resident_benefit=(
            "Four predeclared tasks: A initially DP2, B/D DP1 slot1, C DP1 slot0. "
            "Each cost-gated donor decision forecasts every visible live task and complete slot memberships."
        ),
        resident_phase="Same four-task resident architecture and initial DP/slots; phase sharing without resizing.",
        resident_wait="Same four-task resident architecture and initial DP/slots; one task admitted at a time.",
        weave_arrival=(
            "Original four-task offline planner/FCFS ratio0.5, A DP2/B/C/D DP1; migration enabled. "
            "Only benchmark logical arrivals are gated after shared initialization."
        ),
    )
if (output / "contract.json").exists():
    recorded = read_json(output / "contract.json")
    if args.verify_only:
        for key in ("steps", "arrivals", "overrides", "budget_gpus", "profiles"):
            if recorded.get(key) != contract.get(key):
                parser.error(f"Verification settings differ from the saved experiment: {key}")
    else:
        assert recorded == contract
else:
    write_json(output / "contract.json", contract)
if not args.verify_only:
    write_json(
        output / "environment.json",
        {
            "recorded_at": datetime.now().astimezone().isoformat(),
            "python": sys.version,
            "executable": sys.executable,
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "vllm", "ray", "transformers", "transferqueue")
            },
            "gpu": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version", "--format=csv,noheader"],
                text=True,
            ).splitlines(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "num_cpus": args.num_cpus,
            "mode_order": args.modes,
            "script_sha256": {
                name: hashlib.sha256((ROOT / "examples/elastic" / name).read_bytes()).hexdigest()
                for name in ("benchmark.py", "compare_resident_shared.py")
            },
            "dataset_sha256": {split: file_sha256(data_dir / f"{split}.parquet") for split in ("train", "test")}
            if args.data_dir
            else {},
        },
    )
    if cost_aware and "environment" in measured:
        current = read_json(output / "environment.json")
        previous = measured["environment"]

        def gpu_shape(rows):
            return [
                tuple(part.strip() for index, part in enumerate(row.split(",")) if index not in (0, 2)) for row in rows
            ]

        if (
            gpu_shape(current["gpu"]) != gpu_shape(previous["gpu"])
            or current["packages"] != previous["packages"]
            or current["dataset_sha256"] != previous["dataset_sha256"]
        ):
            parser.error("Profile hardware/software/dataset differs; recalibrate on this environment")


def verify_steps(log, expected):
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text())
    observed = [int(value) for value in re.findall(r"(?:^|\n)(?:\([^\n]*?\)\s*)?step:(\d+) - ", text)]
    assert observed == list(range(1, expected + 1)), (log, observed)
    return text


def verify_training_updates(text, expected, changes, require_nonzero=True):
    rows = []
    for line in text.splitlines():
        if re.search(r"(?:^|\n)(?:\([^\n]*?\)\s*)?step:(\d+) - ", line):
            rows.append(
                {
                    key: float(value)
                    for key, value in re.findall(
                        r"(actor/(?:grad_norm|pg_loss|kl_loss)|critic/advantages/(?:min|max)):([\d.eE+-]+)", line
                    )
                }
            )
    assert len(rows) == expected
    zero_steps = []
    for step, row in enumerate(rows, 1):
        norm = row["actor/grad_norm"]
        assert math.isfinite(norm) and norm >= 0
        if norm == 0:
            assert all(
                row[key] == 0
                for key in ("critic/advantages/min", "critic/advantages/max", "actor/pg_loss", "actor/kl_loss")
            ), (step, row)
            zero_steps.append(step)
    boundaries = [0, *(change["completed_step"] for change in changes), expected]
    if require_nonzero:
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            assert any(row["actor/grad_norm"] > 0 for row in rows[start:end]), (start, end)
    return zero_steps


def training_workload(text, expected):
    tokens = [float(value) for value in re.findall(r"perf/total_num_tokens:([\d.eE+-]+)", text)]
    rewards = [float(value) for value in re.findall(r"critic/rewards/mean:([\d.eE+-]+)", text)]
    gradients = [float(value) for value in re.findall(r"actor/grad_norm:([\d.eE+-]+)", text)]
    if len(tokens) != expected or len(rewards) != expected or len(gradients) != expected:
        raise ValueError("Workload metrics do not cover every completed training step")
    if any(not math.isfinite(value) for value in tokens + rewards + gradients) or any(value <= 0 for value in tokens):
        raise ValueError("Invalid token/reward/gradient workload metrics")
    return {
        "completed_steps": expected,
        "prompt_plus_response_tokens": sum(tokens),
        "mean_reward": statistics.mean(rewards),
        "nonzero_gradient_steps": sum(value > 0 for value in gradients),
    }


def run_launcher(command, stream):
    with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True) as process:
        try:
            process.wait(timeout=args.timeout)
        except BaseException:
            if process.poll() is None:
                print(f"Stopping owned launcher PID {process.pid}", file=sys.stderr, flush=True)
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    print(f"Launcher PID {process.pid} did not clean up within 60 seconds; killing it", file=sys.stderr)
                    process.kill()
                    process.wait()
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)


def weave_run(names, directory, address, *, arrival=False):
    profiles = read_json(args.profiles)["profile"] if arrival else None
    jobs = [
        {
            "job_name": name,
            "rollout_workers": 2 if name == "A" else 1,
            "train_gpus": 2 if name == "A" else 1,
            "slo": 6,
            "rollout_seconds": profiles["rollout"]["seconds"]["2" if name == "A" else "1"]
            if arrival
            else (10 if name == "A" else 20),
            "train_seconds": profiles["train"]["seconds"]["2" if name == "A" else "1"] if arrival else 5,
            "command": source["command"],
            "overrides": [f"trainer.total_training_steps={steps[name]}"],
        }
        for name in names
    ]
    plan = build_plan(
        {
            "gpus_per_worker": 1,
            "gpus_per_node": 4,
            "num_gen_gpus": 2,
            "num_train_gpus": 2,
            "max_group_size": args.tasks,
            "simulate_steps": 30,
            "overrides": common,
            "jobs": jobs,
        }
    )
    if arrival:
        plan["benchmark_arrivals"] = contract["arrivals"]
    directory.mkdir()
    write_json(directory / "plan.json", plan)
    assert len(plan["groups"]) == 1
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with (directory / "launcher.log").open("w") as stream:
        run_launcher(
            [
                sys.executable,
                "-u",
                "-m",
                "verl.experimental.weave.launch",
                "--plan",
                str(directory / "plan.json"),
                "--output-dir",
                str(directory / "run"),
                "--base-port",
                str(port),
                "--ray-address",
                address,
            ],
            stream,
        )
    assert read_json(directory / "run/exit-codes.json") == {name: 0 for name in names}
    verification = {}
    for name in names:
        logs = list((directory / "run").glob(f"*/{name}.log"))
        assert len(logs) == 1, logs
        text = verify_steps(logs[0], steps[name])
        zeros = verify_training_updates(text, steps[name], [], require_nonzero=not args.smoke)
        verification[name] = {
            **training_workload(text, steps[name]),
            "zero_gradient_zero_advantage_steps": zeros,
            "migration_consolidations": text.count("WEAVE consolidated requests and released rollout workers"),
        }
        if arrival:
            command = read_json(directory / f"run/Group-0/{name}.command.json")
            assert "trainer.v1.weave.migration.enabled=true" in command
    if arrival:
        audits = [
            json.loads(line)
            for path in (directory / "run").glob("*/arrival-audit.jsonl")
            for line in path.read_text().splitlines()
        ]
        assert {row["job"] for row in audits} == set(names)
        assert all(row["admitted_unix"] >= row["ready_unix"] + row["logical_arrival_seconds"] for row in audits)
        write_json(directory / "verified.json", {"tasks": verification, "arrival_audit": audits})
    else:
        write_json(directory / "verified.json", {"tasks": verification})


def resident_run(mode, directory, address):
    manifest = json.loads(json.dumps(source))
    if args.debug_memory:
        manifest["overrides"].append("trainer.v1.elastic.resident.debug_memory=True")
    for task in manifest["jobs"]:
        task["total_steps"] = steps[task["job_name"]]
        if mode == "resident_static":
            task["overrides"] = [arg for arg in task["overrides"] if ".expand_after=" not in arg]
        if mode == "resident_calibrate":
            dp = 2 if task["job_name"] == "A" else 1
            slots = "[0,1]" if dp == 2 else "[1]"
            task["overrides"] = [
                f"trainer.v1.elastic.resident.train_dp={dp}",
                f"trainer.v1.elastic.resident.rollout_dp={dp}",
                f"trainer.v1.elastic.resident.train_slots={slots}",
                f"trainer.v1.elastic.resident.rollout_slots={slots}",
            ]
            if task["job_name"] == "A":
                schedule = [
                    {"completed_step": steps["A"] // 3, "train_dp": 1, "rollout_dp": 1},
                    {"completed_step": 2 * steps["A"] // 3, "train_dp": 2, "rollout_dp": 2},
                ]
                value = (
                    "["
                    + ",".join(
                        "{" + ",".join(f"{key}:{value}" for key, value in entry.items()) + "}" for entry in schedule
                    )
                    + "]"
                )
                task["overrides"].append(f"trainer.v1.elastic.resident.resize_schedule={value}")
        if cost_aware:
            name = task["job_name"]
            dp = 2 if name == "A" else 1
            slot = 0 if name == "C" else 1
            slots = "[0,1]" if name == "A" else f"[{slot}]"
            task["overrides"] = [
                f"trainer.v1.elastic.resident.train_dp={dp}",
                f"trainer.v1.elastic.resident.rollout_dp={dp}",
                f"trainer.v1.elastic.resident.train_slots={slots}",
                f"trainer.v1.elastic.resident.rollout_slots={slots}",
            ]
    if cost_aware:
        profiles = read_json(args.profiles)
        manifest["resident_scheduler"] = {
            "mode": mode.removeprefix("resident_"),
            "margin_seconds": profiles["margin_seconds"],
            "jobs": [
                {
                    **profiles["profile"],
                    "job_name": name,
                    "total_steps": steps[name],
                    "arrival_seconds": contract["arrivals"][name],
                }
                for name in steps
            ],
        }
    write_json(directory / "manifest.json", manifest)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with (directory / "launcher.log").open("w") as stream:
        run_launcher(
            [
                sys.executable,
                "-u",
                "-m",
                "verl.experimental.elastic.launch",
                "run",
                "--manifest",
                str(directory / "manifest.json"),
                "--output",
                str(directory / "run"),
                "--ray-address",
                address,
                "--base-port",
                str(port),
            ],
            stream,
        )
    verify_resident(mode, directory)


def verify_resident(mode, directory):
    generation = {}
    engine_pids = {}
    final_optimizers = {}
    nonzero_gradients = {}
    zero_advantage_steps = {}
    workloads = {}
    for name in steps:
        state = read_json(directory / f"run/control/{name}/state.json")
        resident = read_json(directory / f"run/control/{name}/resident.json")
        assert state["status"] == "completed" and state["completed_steps"] == steps[name], state
        logs = list((directory / "run/runs").glob(f"*/*/{name}.log"))
        assert len(logs) == 1, logs
        text = verify_steps(logs[0], steps[name])
        workloads[name] = training_workload(text, steps[name])
        engine_pids[name] = sorted(set(re.findall(r"EngineCore(?:_DP\d+)? pid=(\d+)", text)))
        assert len(engine_pids[name]) == 2, engine_pids
        final_optimizers[name] = [
            resident["training_workers"][index]["optimizer_steps"] for index in resident["train_slots"]
        ]
        assert final_optimizers[name] == [[steps[name]]] * resident["train_dp"], final_optimizers
        gradients = [float(value) for value in re.findall(r"actor/grad_norm:([\d.eE+-]+)", text)]
        assert gradients and all(math.isfinite(value) for value in gradients)
        nonzero_gradients[name] = sum(value > 0 for value in gradients)
        zero_advantage_steps[name] = verify_training_updates(
            text, steps[name], resident["resizes"], require_nonzero=not args.smoke
        )
        generation[name] = [
            (int(step), int(dp)) for step, dp in re.findall(r"RESIDENT generation step=(\d+) rollout_dp=(\d+)", text)
        ]
        assert [step for step, _ in generation[name]] == list(range(1, steps[name] + 1))
        if cost_aware or mode == "resident_calibrate":
            changes = resident["resizes"]
            if mode not in ("resident_benefit", "resident_calibrate"):
                assert changes == []
            if mode == "resident_calibrate":
                expected = [(steps["A"] // 3, 1, 1), (2 * steps["A"] // 3, 2, 2)] if name == "A" else []
                assert [(c["completed_step"], c["train_dp"], c["rollout_dp"]) for c in changes] == expected
            initial_dp = 2 if name == "A" else 1
            expected_generation = []
            for step in range(1, steps[name] + 1):
                prior = [change for change in changes if change["completed_step"] < step]
                expected_generation.append((step, prior[-1]["rollout_dp"] if prior else initial_dp))
            assert generation[name] == expected_generation
            for change in changes:
                assert [worker["pid"] for worker in change["before"]] == [worker["pid"] for worker in change["after"]]
                for slot in change["train_slots"]:
                    assert change["after"][slot]["world_size"] == change["train_dp"]
                    assert change["after"][slot]["optimizer_steps"] == [change["completed_step"]]
        elif name == "A" and mode == "resident":
            changes = resident["resizes"]
            assert len(changes) == 1 and changes[0]["train_dp"] == changes[0]["rollout_dp"] == 2, changes
            change = changes[0]
            assert [worker["pid"] for worker in change["before"]] == [worker["pid"] for worker in change["after"]]
            assert [worker["world_size"] for worker in change["after"]] == [2, 2]
            assert [worker["optimizer_steps"] for worker in change["after"]] == [[change["completed_step"]]] * 2
            assert generation[name] == [
                (step, 1 if step <= change["completed_step"] else 2) for step in range(1, steps[name] + 1)
            ]
        else:
            assert resident["resizes"] == []
            assert all(dp == 1 for _, dp in generation[name])
    if not args.smoke:
        assert nonzero_gradients["A"] > 0, "No nonzero training update was exercised"
    traces = list((directory / "run/runs").glob("*/*/resident-ownership.jsonl"))
    assert len(traces) == 1, traces
    overlap = False
    cross_phase_overlap = False
    observed_owners = set()
    handoff_times = []
    for line in traces[0].read_text().splitlines():
        event = json.loads(line)
        resources = event["resources"]
        cross_phase_overlap |= (
            len(
                (set(resources["train_resource_mapping"].values()) | set(resources["gen_resource_mapping"].values()))
                - {None}
            )
            > 1
        )
        for key in ("train_resource_mapping", "gen_resource_mapping"):
            owners = set(resources[key].values()) - {None}
            observed_owners.update(owners)
            if len(owners) > 1:
                overlap = True
        if {"job": "A", "phase": "generate"} in event["events"] and set(resources["gen_resource_mapping"].values()) == {
            "A"
        }:
            handoff_times.append(event["time"])
    if mode != "resident_wait":
        assert overlap or cross_phase_overlap, "No actual cross-task slot reuse/overlap was observed"
    assert observed_owners == set(steps), observed_owners
    if mode == "resident":
        completed_at = max(
            read_json(directory / f"run/control/{name}/state.json")["updated_at"] for name in steps if name != "A"
        )
        assert handoff_times and min(handoff_times) >= completed_at, (handoff_times, completed_at)
    write_json(
        directory / "verified.json",
        {
            "generation": generation,
            "disjoint_overlap": overlap,
            "cross_phase_overlap": cross_phase_overlap,
            "observed_resource_owners": sorted(observed_owners),
            "handoff_times": handoff_times,
            "vllm_engine_core_pids": engine_pids,
            "final_optimizer_steps": final_optimizers,
            "nonzero_gradient_observations": nonzero_gradients,
            "zero_gradient_zero_advantage_steps": zero_advantage_steps,
            "tasks": workloads,
        },
    )


def calibration_profile(directory):
    log = next((directory / "run/runs").glob("*/*/A.log"))
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text())
    peer_done = read_json(directory / "run/control/B/state.json")["updated_at"]
    generation = {
        int(step): (datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S,%f").timestamp(), int(dp))
        for stamp, step, dp in re.findall(
            r"INFO:(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}):RESIDENT generation step=(\d+) rollout_dp=(\d+)",
            text,
        )
    }
    samples = {"1": [], "2": []}
    boundaries = {1: steps["A"] // 3, 2: 2 * steps["A"] // 3}
    for line in text.splitlines():
        match = re.search(r"\bstep:(\d+) - ", line)
        if not match:
            continue
        step = int(match[1])
        started, dp = generation[step]
        if started <= peer_done or step <= boundaries[dp] + 1:
            continue
        metrics = {key: float(value) for key, value in re.findall(r"timing_s/(\w+):([\d.eE+-]+)", line)}
        row = {
            "step": step,
            "rollout_seconds": metrics["gen"],
            "train_seconds": sum(metrics[key] for key in ("old_log_prob", "ref", "update_actor")),
            "switch_seconds": metrics["update_weights"],
        }
        if not all(math.isfinite(row[key]) and row[key] > 0 for key in row if key != "step"):
            raise ValueError(f"Invalid calibration sample: {row}")
        samples[str(dp)].append(row)
    if any(len(rows) < 2 for rows in samples.values()):
        raise ValueError(f"Need at least two peer-free steady samples per DP, got {samples}")
    resident = read_json(directory / "run/control/A/resident.json")
    costs = [change["seconds"] for change in resident["resizes"]]
    profile = {
        "provenance": (
            "Local DP2->1->2 calibration. Excludes each post-resize first step and all steps before B completes."
        ),
        "environment": read_json(output / "environment.json"),
        "contract": contract,
        "samples": samples,
        "resize_seconds": costs,
        "margin_seconds": 10,
        "profile": {
            "rollout": {
                "request": 1,
                "limit": 2,
                "seconds": {
                    dp: statistics.median(row["rollout_seconds"] for row in rows) for dp, rows in samples.items()
                },
            },
            "train": {
                "request": 1,
                "limit": 2,
                "seconds": {
                    dp: statistics.median(row["train_seconds"] for row in rows) for dp, rows in samples.items()
                },
            },
            "slo": 6,
            "reconfigure_seconds": max(costs),
            "switch_seconds": statistics.median(row["switch_seconds"] for rows in samples.values() for row in rows),
        },
    }
    write_json(output / "profile.json", profile)


def run_mode(mode):
    directory = output / mode
    if directory.exists():
        raise ValueError(f"Mode already exists: {directory}")
    directory.mkdir()
    busy = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], check=True, capture_output=True, text=True
    ).stdout.strip()
    assert not busy, busy
    started = time.monotonic()
    info = ray.init(num_cpus=args.num_cpus, num_gpus=4, include_dashboard=False, log_to_driver=False)
    node = ray._private.worker._global_node
    address = info.address_info["gcs_address"]
    try:
        if mode.startswith("resident"):
            resident_run(mode, directory, address)
        elif mode in ("weave", "weave_arrival"):
            weave_run(list(steps), directory / "all", address, arrival=mode == "weave_arrival")
        elif mode == "serial":
            for name in steps:
                weave_run([name], directory / name, address)
        else:
            raise ValueError(mode)
    finally:
        ray.shutdown()
        node.kill_all_processes(check_alive=False, allow_graceful=True)
        deadline = time.monotonic() + 30
        while True:
            busy = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if not busy or time.monotonic() >= deadline:
                break
            time.sleep(1)
        write_json(directory / "cleanup.json", {"remaining_gpu_pids": busy})
        duration = time.monotonic() - started
        write_json(directory / "timing.json", {"wall_seconds": duration, "gpu_hours": duration * 4 / 3600})
        assert not busy, busy
    logical_latency = {}
    if mode == "weave_arrival":
        run = directory / "all/run"
        audit = read_json(directory / "all/verified.json")["arrival_audit"]
        ready_unix = min(row["ready_unix"] for row in audit)
        logical_latency = {
            name: completed - ready_unix - contract["arrivals"][name]
            for name, completed in read_json(run / "completion-unix.json").items()
        }
    elif cost_aware:
        run = directory / "run"
        decisions = [
            json.loads(line)
            for path in (run / "runs").glob("*/*/resident-decisions.jsonl")
            for line in path.read_text().splitlines()
        ]
        ready_unix = min(record["time"] for record in decisions if record["action"] == "admitted")
        controller_start = read_json(run / "controller.json")["started_unix"]
        logical_latency = {
            name: controller_start + record["completion_seconds"] - ready_unix - contract["arrivals"][name]
            for name, record in read_json(run / "result.json")["results"].items()
        }
    write_json(
        directory / "result.json",
        {
            "verified": True,
            "wall_seconds": duration,
            "gpu_hours": duration * 4 / 3600,
            "tasks": read_json(
                directory / "verified.json" if mode.startswith("resident") else directory / "all/verified.json"
            )["tasks"]
            if mode != "serial"
            else {name: read_json(directory / name / "verified.json")["tasks"][name] for name in steps},
            **(
                {
                    "logical_arrival_to_completion_seconds": logical_latency,
                    "mean_logical_arrival_to_completion_seconds": sum(logical_latency.values()) / len(logical_latency),
                }
                if cost_aware
                else {}
            ),
        },
    )
    print("RESULT", mode, read_json(directory / "result.json"), flush=True)
    if mode == "resident_calibrate":
        calibration_profile(directory)


if __name__ == "__main__":
    print("OUTPUT", output, flush=True)
    if args.verify_only:
        for mode in args.modes:
            if not mode.startswith("resident"):
                parser.error("--verify-only currently supports resident modes")
            verify_resident(mode, output / mode)
            print("VERIFIED", mode, flush=True)
        sys.exit(0)
    for mode in args.modes:
        run_mode(mode)
    results = {path.parent.name: read_json(path) for path in output.glob("*/result.json")}
    if "resident" in results:
        baseline = results["resident"]["wall_seconds"]
        ratios = {
            mode: {"resident_saving_percent": (result["wall_seconds"] - baseline) / result["wall_seconds"] * 100}
            for mode, result in results.items()
            if mode != "resident"
        }
    elif "resident_benefit" in results:
        baseline = results["resident_benefit"]["wall_seconds"]
        ratios = {
            mode: {"benefit_saving_percent": (result["wall_seconds"] - baseline) / result["wall_seconds"] * 100}
            for mode, result in results.items()
            if mode != "resident_benefit"
        }
    else:
        ratios = {}
    write_json(output / "comparison.json", {"contract": contract, "results": results, "ratios": ratios})
    print("COMPARISON", json.dumps(read_json(output / "comparison.json")), flush=True)
