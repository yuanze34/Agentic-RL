# Reproducible scheduling and dual-Engine benchmarks

This is a project-specific benchmark protocol, not an industry-standard suite.
Use the same model, dataset, seed, batch/token budget and per-Engine memory
budget in every compared mode. Do not interpret a smoke test as a performance
or learning result. Single-run differences need repeated, interleaved trials
before being treated as stable conclusions.

## Prerequisites

- NVIDIA GPUs, working `nvidia-smi`, and the repository's training dependencies.
  The initial implementation was tested with Python 3.12, PyTorch 2.11/CUDA 13,
  vLLM 0.24, Ray 2.58, Transformers 5.9 and TransferQueue 0.1.8.
- Four idle GPUs for training suites; one idle GPU for the dual suite.
- Enough CPU RAM and `/dev/shm` for complete BF16 weights and CPU state transfer.
- Qwen3-0.6B (a local path or model ID) and preprocessed GSM8K for training.
  The dual suite does not use GSM8K and its weight-mutation oracle is
  Qwen3-specific, not a generic arbitrary-model validator.
- Run from the repository root with the intended Python environment active.
  Suites create and clean up their own Ray clusters. Do not run them concurrently.

Prepare the dataset using the existing repository script:

```bash
python examples/data_preprocess/gsm8k.py --local_save_dir /path/to/data/gsm8k
```

The commands below use a per-Engine memory fraction of `0.03` for a 96GB H20
and the small 0.6B model. This is **not** a universal default: choose a budget
that fits the full model, KV and runtime workspaces, while accounting for every
resident Engine sharing each GPU. A fraction tuned for a 10GB GPU can allocate
an unnecessarily large KV pool on H20. Keep the chosen fraction identical
across compared modes.

## One entry point

Use a new output directory for each invocation.

### 1. Four-task functional smoke

```bash
python examples/elastic/benchmark.py smoke \
  --model /path/to/Qwen3-0.6B --data-dir /path/to/data/gsm8k \
  --gpu-memory-utilization 0.03 --output outputs/h20-smoke-001
```

Sequentially runs original Weave, fixed-DP resident and resident expansion.
A runs six steps; B/C/D run two each. Validates completion, slot ownership,
worker identity, optimizer steps and actual DP expansion. Zero-gradient GRPO
steps are allowed only when advantages and policy/KL losses are also zero.
This tests wiring and resource lifetime, not effective learning or speedup.

### 2. Hardware-local calibration

```bash
python examples/elastic/benchmark.py calibrate \
  --model /path/to/Qwen3-0.6B --data-dir /path/to/data/gsm8k \
  --gpu-memory-utilization 0.03 --output outputs/h20-calibration-001
```

A runs twelve steps with real DP2->1 at step four and DP1->2 at step eight;
B runs two steps. The profile uses only steps beginning after B completed,
excluding the first step after each resize. It requires at least two steady
samples per DP and nonzero updates in each DP segment.

`training/profile.json` records the median generation, training and weight-sync
times and both measured resize costs (the policy uses their maximum). Training
time sums old-policy log probability, reference log probability and actor update.
Generation's usual timer includes TRAIN admission, so only peer-free samples
are eligible. Raw samples, environment and workload contract are retained.
Do not reuse the historical 3080 profile on H20 or silently use dummy timings.

### 3. One matched four-task performance comparison

```bash
python examples/elastic/benchmark.py compare \
  --model /path/to/Qwen3-0.6B --data-dir /path/to/data/gsm8k \
  --gpu-memory-utilization 0.03 \
  --profiles outputs/h20-calibration-001/training/profile.json \
  --a-steps 24 --b-steps 12 --arrival-seconds 60 \
  --output outputs/h20-comparison-001
```

Runs original Weave, fixed-DP resident phase sharing, then cost-gated elastic
resident. A runs 24 steps; B/C/D run 12 each and become eligible 60 seconds
after all tasks initialize. Tasks are predeclared/preinitialized, not newly
created online. Original Weave retains its planner, FCFS and request migration;
only initial GENERATE admission is delayed to match arrivals.

Results distinguish:

- Original Weave vs elastic: overall system difference, including architecture,
  initialization and scheduling.
- Fixed-DP resident vs elastic: same-architecture elasticity ablation.

All four GPUs are billed from each fresh Ray startup to final cleanup.
`training/comparison.json` records wall time, GPU-hours and logical task
latencies. `contract.json` fixes the workload; `environment.json` records
software, GPU/driver, Git revision, script hashes, dataset hashes and mode order.
Per-mode verification retains generation DP, optimizer progress, process IDs,
resource-owner traces and zero-gradient steps. `timing.json` is saved even if
later verification fails; failures must not be included as successful samples.

A changed profile workload/seed is rejected. Recalibrate after changing model,
batch/token limits, dataset, runtime settings or hardware. Generation tokens can
differ after stochastic training/reduction changes: inspect actual work and
reward/gradient coverage, not just elapsed time.

For repeated trials or reversed mode order, use the underlying comparison
script's `--modes` option with a fresh output directory; keep all other settings
identical. Three or more trials are recommended for reporting variability.

### 4. Dual-Engine correctness and matched switch microbenchmark

```bash
python examples/elastic/benchmark.py dual \
  --model /path/to/Qwen3-0.6B \
  --gpu-memory-utilization 0.03 --output outputs/h20-dual-001
```

First runs full-weight A/B/C/A correctness against HF CPU greedy outputs,
3072-token concurrent-preparation equivalence, stable two-worker identity,
all-pinned CPU images and NVML residency checks. Then reuses the same pair of
Engine processes within an ABBA Weave/dual/dual/Weave switch comparison:
four warm-ups and twelve measured switches per block, 24 samples per mode.

The switch interval includes source sleep through destination restore,
cache reset and generation resume. A second interval ends at the next
verified token response. Both exclude CPU preparation, initialization, training
and queues. Mean/median/P95 for both intervals are saved; the comparison exits
with failure if dual does not beat Weave on all six metrics. Such a failure is
an honest latency result, not permission to weaken correctness or timing.

This is not end-to-end RL throughput, a <=27B/NPU certification, heterogeneous
architecture support, or a proof that all preparations can always be hidden.
The dual trainer's supported path remains vLLM + FSDP1, full BF16 weights,
compatible model architecture, TP=DP=PP=1 per slot and eager execution.

## Included files

The entry point delegates to `compare_resident_shared.py`,
`validate_dual_engine.py` and `benchmark_engine_switch.py`. Training uses
`resident_shared_jobs.json` and the existing GRPO runner. `dual_engine_jobs.json`
is a separate two-task/two-step trainer-integration example; edit its model and
data paths before planning a run. Model weights, datasets and prior experiment
outputs are intentionally not committed.
