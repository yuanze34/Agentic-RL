"""Reproducible entry point for resident scheduling and fixed dual-Engine benchmarks."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("smoke", "calibrate", "compare", "dual"))
    parser.add_argument("--model", required=True, help="Qwen3-0.6B local path or model ID")
    parser.add_argument("--data-dir", type=Path, help="Preprocessed GSM8K directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--profiles", type=Path, help="profile.json from this hardware's calibration suite")
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-cpus", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--a-steps", type=int, default=24)
    parser.add_argument("--b-steps", type=int, default=12)
    parser.add_argument("--arrival-seconds", type=float, default=60)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    directory = args.output.expanduser().resolve()
    if directory.exists():
        parser.error(f"Use a new output directory: {directory}")
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("gpu-memory-utilization must be between zero and one")
    if args.suite != "dual" and args.data_dir is None:
        parser.error("Training suites require --data-dir")
    if args.suite == "compare" and (args.profiles is None or not args.profiles.is_file()):
        parser.error("compare requires an existing --profiles calibration result")
    if args.suite == "compare":
        profile = json.loads(args.profiles.read_text())
        if not all(key in profile for key in ("environment", "contract", "samples", "resize_seconds")):
            parser.error("Use a hardware-local profile.json from the calibrate suite, not historical/dummy profiles")
    directory.mkdir(parents=True)
    environment = os.environ.copy()
    environment.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONPATH=str(root),
    )
    commands = []
    if args.suite == "dual":
        for script, name in (("validate_dual_engine.py", "oracle"), ("benchmark_engine_switch.py", "switch")):
            commands.append(
                [
                    sys.executable,
                    "-u",
                    str(root / "examples/elastic" / script),
                    "--model",
                    args.model,
                    "--output",
                    str(directory / name),
                    "--gpu-memory-utilization",
                    str(args.gpu_memory_utilization),
                ]
            )
    else:
        command = [
            sys.executable,
            "-u",
            str(root / "examples/elastic/compare_resident_shared.py"),
            "--model",
            args.model,
            "--data-dir",
            str(args.data_dir.expanduser().resolve()),
            "--output",
            str(directory / "training"),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--seed",
            str(args.seed),
            "--num-cpus",
            str(args.num_cpus),
            "--timeout",
            str(args.timeout),
        ]
        if args.suite == "smoke":
            command += [
                "--tasks",
                "4",
                "--modes",
                "weave",
                "resident_static",
                "resident",
                "--a-steps",
                "6",
                "--b-steps",
                "2",
                "--smoke",
            ]
        elif args.suite == "calibrate":
            command += ["--tasks", "2", "--modes", "resident_calibrate", "--a-steps", "12", "--b-steps", "2"]
        else:
            command += [
                "--tasks",
                "4",
                "--modes",
                "weave_arrival",
                "resident_phase",
                "resident_benefit",
                "--a-steps",
                str(args.a_steps),
                "--b-steps",
                str(args.b_steps),
                "--profiles",
                str(args.profiles.resolve()),
                "--arrival-seconds",
                str(args.arrival_seconds),
            ]
        commands.append(command)
    for index, command in enumerate(commands):
        print("RUN", command, flush=True)
        with (directory / f"runner-{index}.log").open("w") as stream:
            subprocess.run(command, cwd=root, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print(f"Completed {args.suite}; results in {directory}", flush=True)


if __name__ == "__main__":
    main()
