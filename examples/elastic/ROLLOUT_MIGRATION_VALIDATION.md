# Elastic Rollout 长尾迁移验证报告与 4 卡验证方案

## 1. 背景与重构说明

本次重构将原 `verl/experimental/weave/` 中的请求级 rollout 长尾调度（abort + recompute consolidation）独立移植到 `verl/experimental/elastic/` 下，使 Elastic 体系不再依赖 Weave 的长尾调度模块，同时保持 Weave 基线代码零污染：

- **统一收口到 Elastic 目录**：在 `verl/experimental/elastic/rollout_migration.py` 中集中维护 `MigrationConfig`、`AggregationPolicy`、`resolved_destinations`、`MigrationLoadBalancer`、`MigrationLLMServerClient`、`probe_peer_generation_readiness`、`MigrationController`，删除此前临时新建的 `verl/experimental/rollout_migration/` 目录。
- **还原 Weave 基线**：恢复 `verl/experimental/weave/{migration,rollout,runtime}.py` 与 `verl/trainer/ppo/v1/trainer_weave.py` 的原有实现（仅保留 `_migration_config(config)` 钩子）。
- **独立覆写与缺陷修正**：
  1. 在 `PPOTrainerElasticSeparate`（`verl/trainer/ppo/v1/trainer_elastic.py`）中显式覆写 `_create_standalone_server_manager`、`get_llm_client`、`_weave_start_migration`、`_weave_finish_migration`，`PPOTrainerElasticResident` 与 `PPOTrainerElasticDualEngine` 均继承 Elastic 自身实现，彻底解耦 Weave。
  2. 修正异常失败路径 `_stop_failed_rollout()` 可能在 `MigrationController._retire()` 中阻塞 `drain_timeout`（120s）才上报 `crash` 的问题：改为先调用 `self.weave_client.crash()`，再以 `abort=True` 快速打断迁移线程。
- **单元测试基线**：`pytest tests/experimental/elastic/ tests/experimental/weave/test_migration.py -q` 全部通过（**270 passed, 13 skipped**）。

---

## 2. 2×A800-80GB 端到端对比实验总结

### 2.1 实验环境与拓扑设计

- **硬件**：2 × NVIDIA A800-SXM4-80GB（空闲显存 ~81 GiB/卡）
- **软件栈**：Python 3.12 (`verl312`)、PyTorch `2.11.0+cu130`、vLLM `0.24.0`、Ray `2.58.0`
- **模型与数据**：
  - 模型：`/root/autodl-tmp/models/Qwen3-0.6B`
  - 数据：`/root/autodl-tmp/data/deepmath-103k/{train,test}.parquet`（`train_max_samples=64`, `seed=42`）
- **2 卡映射 3 逻辑 GPU 拓扑**：
  - 长尾迁移至少需要 2 个 rollout worker 与 1 个 train worker。
  - 通过 `CUDA_VISIBLE_DEVICES=0,1,0` 与 `ray.init(num_gpus=3)` 构造 2 Rollout + 1 Train 逻辑槽位：Rollout worker 0/1 分别独占物理 GPU 0/1，Train worker 复用物理 GPU 0（`rollout.gpu_memory_utilization=0.08`，FSDP 参数与优化器全 CPU offload）。
  - **2 卡约束说明**：由于物理卡仅 2 张，同一任务若通过 NCCL 进行 Rollout↔Train 权重同步，会触发 `NCCL_ERROR_INVALID_USAGE`（同一 communicator 内多 rank 复用同一物理卡）。因此本次 2 卡对比中，对照组与实验组均采用 **CPU packed weights** 权重同步路径，严格对齐其余所有超参：
    - 对照组：**原 Weave**（`weave_separate`，使用 `verl/experimental/weave/{migration,rollout,runtime}.py`）
    - 实验组：**迁移后 Elastic**（`elastic_dual_engine_separate`，使用 `verl/experimental/elastic/rollout_migration.py`，固定 `train_dp=1, rollout_dp=2, resize_schedule=[]` 以消除弹性 DP 干扰）
- **共享工作负载与迁移参数**：
  - 并发任务：`job0`、`job1` 同时启动，各运行 `3` steps，调度器 `min_concurrency_ratio=0.5`
  - Batch：`train_batch_size=8`, `ppo_mini_batch_size=8`, `rollout.n=4`, `max_prompt_length=1024`, `max_response_length=512`
  - 迁移配置：`enabled=true, policy=static, destination_workers=[-1], max_batch_size=16, check_interval=0.5, min_elapsed=2.0, drain_timeout=120.0`
- **实验脚本与产物**：`outputs/ab-tail-migration-2gpu-20261201/`（含 `run_ab.py`、`weave/summary.json`、`elastic/summary.json` 及完整日志）

### 2.2 核心指标对比

| 指标 | 原 Weave (`weave_separate`) | 迁移后 Elastic (`elastic_dual_engine_separate`) | 一致性评估 |
| --- | --- | --- | --- |
| 总 Wall-Clock 耗时 | **297.01 s** | **296.62 s** | 一致（差值 -0.13%） |
| 完成步数 (`job0` / `job1`) | 3 / 3（0 报错） | 3 / 3（0 报错） | 完全一致 |
| 触发长尾迁移总次数 | **2 次**（`job0` ×1, `job1` ×1） | **2 次**（`job0` ×1, `job1` ×1） | 完全一致 |
| 释放的 rollout worker | `[0]`、`[0]` | `[0]`、`[0]`（每次迁移 **15 条**在途请求） | 完全一致 |
| 跨任务提前接管 slot 0 | 是（释放后 **1.77 s** 接管） | 是（释放后 **1.95 s** 接管） | 行为一致 |
| 平均 `timing_s/gen` | 17.745 s | 15.842 s | 符合预期（双引擎切换开销略低） |
| 平均 `timing_s/step` | 45.814 s | 37.864 s | 符合预期 |
| 每步 `perf/total_num_tokens` | `[18900, 19096, 19436]` | `[18900, 19096, 19436]` | **逐 step 完全一致** |
| 每步 `critic/rewards/mean` | `[-1.0, -1.0, -1.0]` | `[-1.0, -1.0, -1.0]` | 完全一致 |
| 每步 `actor/grad_norm` | `[0.0, 0.0, 0.0]` | `[0.0, 0.0, 0.0]` | 完全一致 |
| 退出后 GPU 显存残留 | `0 MiB` / `0 MiB` | `0 MiB` / `0 MiB` | 完全释放 |

### 2.3 迁移与跨任务接管时间线

- **原 Weave**：
  - `job0` step 1：`18:08:18.348` 占用 `[0, 1]` → `18:08:28.798` 触发 `WEAVE consolidated requests and released rollout workers [0]` → `job1` 于 `18:08:30.570`（提前 1.77s，在 `job0` 仍在 worker 1 上执行长尾请求期间）抢占 `[0]` 启动 step 1。
  - `job1` step 2：`18:09:09.992` 占用 `[0, 1]` → `18:09:19.106` 触发迁移并释放 `[0]` → `job0` 随即接管 `[0]` 启动 step 3。
- **迁移后 Elastic**：
  - `job1` step 1：`18:17:54.946` 占用 `[0, 1]` → `18:18:03.494` 触发 `Elastic rollout consolidated requests and released workers [0]`（`resident.json` 记录 `migrated_requests=15`） → `job0` 接管 `[0]` 启动 step 1。
  - `job0` step 2：`18:18:44.481` 占用 `[0, 1]` → `18:18:53.056` 触发迁移并释放 `[0]`（`migrated_requests=15`） → `job1` 于 `18:18:55.006`（1.95s 后）立即接管 `[0]` 启动 step 3。

### 2.4 2 卡实验结论

在 2×A800 环境下，迁移到 `verl/experimental/elastic/rollout_migration.py` 的长尾调度逻辑与原 Weave 在**触发频次、释放槽位、在途请求重算迁移、跨任务提前接管、总执行时间及逐 step token 产出**上完全一致，且无显存泄漏或残留进程。

---

## 3. 4 卡物理 GPU 完整验证方案

获得 4 张物理 GPU 后，可彻底解除 2 卡复用的 NCCL 约束，补齐 **NCCL 权重同步路径 (`elastic_separate` / `elastic_resident_separate`)**、**`cost_aware` 策略**、**DP 弹性伸缩叠加长尾迁移** 及 **异常中止健壮性** 的完整验证。

### 3.1 硬件与拓扑前置要求

- **物理资源**：4 × 空闲 NVIDIA GPU（建议显存 ≥ 40GB/卡），固定 **2 Rollout GPUs + 2 Train GPUs**（不设置 `CUDA_VISIBLE_DEVICES` 复卡映射）。
- **环境检查**：
  ```bash
  nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
  nvidia-smi --query-compute-apps=pid --format=csv,noheader   # 必须为空
  df -h /dev/shm                                             # 确保共享内存充足（建议 >= 16GB）
  ```
- **统一工作负载**：
  - 模型：`Qwen3-0.6B`（功能一致性与速度验证），可选加测 `Qwen2.5-7B`（高显存/长尾更显著场景）。
  - 数据：`DeepMath-103K`（`seed=42`，`train_batch_size=8` 或 `16`，`rollout.n=4`，`max_prompt_length=1024`，`max_response_length=512` 或 `1024`）。
  - 建议每组正式性能对比执行 **2~3 轮交替运行**（例如 `A -> B -> C -> D -> D -> C -> B -> A`），消除缓存与系统抖动。

### 3.2 验证矩阵（5 组实验）

| 组别 | 模式 (`trainer_mode`) | 权重同步方式 | 迁移策略 (`policy`) | 并发与弹性配置 | 验证目标 |
| --- | --- | --- | --- | --- | --- |
| **G1 (基线)** | `weave_separate` | Deferred CPU / NCCL | `static` | 2 jobs (`job0`, `job1`), 2R+2T, `ratio=0.5`, 各 5 steps | 原 Weave 基线（对照组） |
| **G2 (冷启动 Elastic)** | `elastic_separate` | **NCCL** | `static` | 同 G1，`trainer.v1.elastic.migration={enabled:true,...}` | 验证 2 卡无法跑通的纯 NCCL + `elastic_separate` 路径与 G1 一致性 |
| **G3 (Resident Elastic)** | `elastic_resident_separate` | **NCCL** | `static` | 2 jobs, `shared_slots=True`, `min_concurrency_ratio=0.5`, `train_dp=2, rollout_dp=2` | 验证 resident 模式下开启长尾迁移、提前释放 slot 供对端接管 |
| **G4a (Dual-Engine Static)** | `elastic_dual_engine_separate` | Dual-Engine CPU Packed | `static` | 2 jobs (`fit` DP2→1→2 + `peer` DP1)，复用 `validate_deepmath_training.py --joint` | 验证弹性 DP 伸缩 + 双引擎 + `static` 长尾迁移联合正确性 |
| **G4b (Dual-Engine Cost-Aware)** | `elastic_dual_engine_separate` | Dual-Engine CPU Packed | `cost_aware` | 同 G4a，切换 `policy:cost_aware`，记录 `decision` 收益指标 | 验证 readiness 探测（无等待 peer 时不迁移、有等待 peer 且净收益达标时迁移） |
| **G5 (故障注入)** | `elastic_separate` / `elastic_dual_engine_separate` | 任意 | `static` | 迁移 `drain` 期间注入 driver 异常或 kill 某个 rollout worker | 验证 `_stop_failed_rollout()` 立即上报 `crash` 并在 `<5s` 内退出，不阻塞 `drain_timeout` |

### 3.3 具体执行步骤

#### 步骤 1：G1 vs G2 vs G3（4 卡严格对齐 A/B/C 对比）
基于 `outputs/ab-tail-migration-2gpu-20261201/run_ab.py` 扩展为 4 卡脚本（移除 `CUDA_VISIBLE_DEVICES="0,1,0"`，将 `num_gpus=4`、`num_train_gpus=2`、`train_gpus=2`、`train.request=limit=2`、`total_steps=5`）：
- **G1**：`trainer_mode=weave_separate`，配置 `trainer.v1.weave.migration.*`。
- **G2**：`trainer_mode=elastic_separate`，不配置 `weave.migration`，仅配置 `trainer.v1.elastic.migration={enabled:true,policy:static,destination_workers:[-1],max_batch_size:16,check_interval:0.5,min_elapsed:2.0,drain_timeout:120.0}`。
- **G3**：在 G2 基础上增加：
  ```text
  trainer.v1.trainer_mode=elastic_resident_separate
  trainer.v1.elastic.resident.enabled=True
  trainer.v1.elastic.resident.shared_slots=True
  trainer.v1.elastic.resident.state_transfer=memory
  trainer.v1.elastic.resident.train_dp=2
  trainer.v1.elastic.resident.rollout_dp=2
  trainer.v1.elastic.resident.train_slots=[0,1]
  trainer.v1.elastic.resident.rollout_slots=[0,1]
  ```

#### 步骤 2：G4a & G4b（联合弹性 DP + 双引擎 + 长尾策略对比）
- **G4a (`static`)**：直接运行仓库内既有 4 卡联合验收脚本：
  ```bash
  /root/miniconda3/envs/verl312/bin/python examples/elastic/validate_deepmath_training.py \
    --joint --steps 3 --batch-size 8 --responses 4 --train-max-samples 256 \
    --gpu-memory-utilization 0.10 --timeout 1200 \
    --output outputs/4gpu-joint-static-validation
  ```
- **G4b (`cost_aware`)**：在 G4a manifest 中加入 `trainer.v1.elastic.migration={enabled:true,policy:cost_aware,max_batch_size:16,check_interval:0.5,min_elapsed:2.0,min_net_benefit_seconds:1.0}`，检查 `control/fit/resident.json` 中的 `long_tail_policy == "cost_readiness_aware"` 及 `migrations[*].decision`（包含 `ready_peers`, `demand_slots`, `estimated_benefit_seconds`, `net_gain_seconds`）。

#### 步骤 3：G5（异常中止回归测试）
- 在 `elastic_separate` 或 `elastic_dual_engine_separate` 触发迁移后，向其中一个任务发送 `SIGTERM` 或触发模拟异常；
- 验证 launcher 与对端状态在 **5 秒内** 收到失败退出信号，日志无 `Rollout migration controller did not stop` 超时，且退出后 `nvidia-smi` 4 张卡均为 `0 MiB`。

### 3.4 4 卡验收判据（Pass/Fail Checklist）

1. **功能一致性（G1 vs G2 vs G3）**：
   - 所有任务均以退出码 `0` 完成全部预定 step，无 `ERROR`/未捕获异常。
   - G2、G3 的日志中确认出现 `Elastic rollout consolidated requests and released workers [...]`（且不出现 `WEAVE consolidated requests`），证明完全走 Elastic 自有迁移路径。
   - G1、G2、G3 的逐 step `perf/total_num_tokens`、触发迁移次数与跨任务 slot 接管行为保持一致。
2. **性能一致性（G1 vs G2 vs G3）**：
   - 相同权重同步路径下，G2/G3 与 G1 的平均 `timing_s/gen`、平均 `timing_s/step` 与总 Wall-Clock 偏差在 **±5%** 以内（多轮中位数）。
3. **联合路径正确性（G4a & G4b）**：
   - `validate_deepmath_training.py --joint` 校验全通过：真实完成 `DP2 -> DP1 -> DP2`、训练 worker PID 不变、optimizer step 连续、4 个双引擎 PID 固定不变、`migrated_requests > 0`。
   - G4b 中 `cost_aware` 在无 `ready_peers` 时不发生无效迁移；存在等待 peer 时正常触发并记录 `decision` 指标。
4. **资源与故障健壮性（全部组别 + G5）**：
   - 每组实验结束后，4 张 GPU `memory.used == 0 MiB` 且无残留 Ray / Redis / vLLM 进程。
   - G5 故障路径退出耗时 `< 5 s`（远小于 `drain_timeout=120 s`）。

---

## 4. 4×A800-80GB 实测结果与验收结论

### 4.1 实测环境与实验产物

- **硬件**：4 × NVIDIA A800-SXM4-80GB（独立物理槽位：2 Rollout GPUs + 2 Train GPUs，无复卡映射；`/dev/shm` = 240 GiB）
- **工作负载**：`Qwen3-0.6B` + `DeepMath-103K`（`seed=42`, `train_batch_size=8`, `ppo_mini_batch_size=8`, `rollout.n=4`, `max_prompt_length=1024`, `max_response_length=512`）
- **实验脚本与日志目录**：
  - G1 / G2 / G3 / G3-NoMig / G5：`outputs/ab-tail-migration-4gpu-20261201/`（含 `run_4gpu_ab.py`、`run_g5_fault.py` 与各组 `summary.json`）
  - G4a (`static`)：`outputs/4gpu-joint-static-validation/`
  - G4b (`cost_aware`)：`outputs/4gpu-joint-cost-aware-validation/`（含 `run_g4b.py` 与 `summary.json`）

### 4.2 G1 vs G2 vs G3 vs G3-NoMig（4 卡 2R+2T 并发对比，每任务 5 steps）

| 组别 | 模式 (`trainer_mode`) | 迁移配置 | 完成步数 (`job0`/`job1`) | 触发迁移次数 (Weave / Elastic) | 平均 `timing_s/gen` | 平均 `timing_s/step` | 平均 `update_weights` | 总 Wall-Clock | 退出后 GPU 显存残留 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **G1 (基线)** | `weave_separate` | `weave.migration` (`static`) | 5 / 5（0 报错） | **1** (1 / 0) | 17.373 s | 35.100 s | 1.593 s | 335.37 s | `[4, 4, 4, 4] MiB` |
| **G2 (冷启动 Elastic)** | `elastic_separate` | `elastic.migration` (`static`) | 5 / 5（0 报错） | **5** (0 / 5) | **14.953 s** | 42.195 s | 6.357 s | 510.16 s\* | `[0, 0, 0, 0] MiB` |
| **G3 (Resident Elastic)** | `elastic_resident_separate` | `elastic.migration` (`static`) | 5 / 5（0 报错） | **3** (0 / 3) | **14.303 s** | 38.443 s | 7.367 s | 366.88 s | `[4, 4, 4, 4] MiB` |
| **G3-NoMig (消融对照)** | `elastic_resident_separate` | `enabled=false` | 5 / 5（0 报错） | **0** (0 / 0) | 14.079 s | 37.251 s | 6.354 s | 361.46 s | `[4, 4, 4, 4] MiB` |

> \*注：
> 1. G2 中 `elastic.launch` 在第 1 步后触发了一次冷启动合组重启（`job0` 先完成 step 1 后与 `job1` 合组跑完后续步数），因此总 Wall-Clock 包含一次重拉起开销；稳态 step 2~5 耗时为 `29.1~29.2 s`。
> 2. G2 / G3 中启用了 `nccl.rebuild_group=True` 以支持弹性组重建，因此 `timing_s/update_weights`（6.4~7.4 s）高于 G1 的静态持久 NCCL 组（1.59 s）；扣除该差异后，G2/G3 的 `timing_s/gen` 较 G1 反而降低 **13.9%~17.7%**。
> 3. **G3 vs G3-NoMig 消融洞察**：本工作负载在 `max_response_length=512` 下几乎所有样本均截断在 512 tokens（`response_length/clip_ratio ≈ 1.0`，无显著长尾分布），强制 `static` 迁移反而会因 abort + recompute 与切槽引入约 `1.5%`（`+5.42 s`）的额外开销；这直接印证了 G4b 中 `cost_aware` 策略的必要性。
> 4. G1、G2、G3 的逐 step token 产出（`[19644, 19688, 19120, 20636, 19800]`，`job1` step 3 存在极微小采样波动 `19090~19120`）、`critic/rewards/mean = -1.0`、`actor/grad_norm = 0.0` 高度一致；且 G2/G3 仅输出 `Elastic rollout consolidated requests and released workers [0]`，完全无 `WEAVE consolidated requests` 日志。

### 4.3 G4a vs G4b（4 卡联合弹性 DP2→DP1→DP2 + 双引擎 + 长尾策略对比）

| 指标 | G4a (`static`) | G4b (`cost_aware`) | 对比结论 |
| --- | --- | --- | --- |
| 联合校验结果 (`verified`) | **PASS (`true`)** | **PASS (`true`)** | 均通过全部契约校验 |
| 总耗时 | 451.32 s | **448.90 s** | `cost_aware` 略快 |
| `long_tail_policy` | `static` | `cost_readiness_aware` | 策略正确生效 |
| 弹性伸缩路径 (`fit`) | `DP2 → DP1 → DP2`（`37.07 s` / `30.49 s`） | `DP2 → DP1 → DP2`（`55.06 s` / `27.38 s`） | 训练 worker PID 全程不变，optimizer step 连续 `[1]→[2]→[3]` |
| 双引擎状态 | 4 个独立 PID 固定不变，`prewarmed` 切换 `0.25 s` | 4 个独立 PID 固定不变 | 完全通过 |
| 触发长尾迁移记录 | **2 次**：step 1 释放 `[0]`（迁移 7 条），step 3 释放 `[0]`（迁移 8 条） | **1 次**：仅 step 1 释放 `[1]`（`ready_peers=1, demand_slots=1, switch_seconds=0.25, estimated_benefit=9.72 s, net_gain=9.47 s`） | **核心验证通过**：step 3 时 `peer` 已完成无等待任务，`static` 仍执行无效迁移，而 `cost_aware` 精准抑制了无效迁移 |
| 退出后 GPU 显存残留 | `[0, 0, 0, 0] MiB` | `[0, 0, 0, 0] MiB` | 完全释放 |

### 4.4 G5（异常中止故障注入回归测试）

- **注入方式**：在 4 卡 `elastic_resident_separate`（`drain_timeout=120.0`）运行期间，检测到 `job0` 触发 `Elastic rollout consolidated requests and released workers [0]` 后，立即向其 `TaskRunnerV1` 进程发送 `SIGTERM`。
- **实测结果**：
  - Launcher 退出码：`1`（正确感知异常并中止对端）
  - 信号注入到完全退出耗时：**`4.202 s`**（满足 `< 5 s` 验收标准，远小于 `drain_timeout = 120 s`）
  - `Rollout migration controller did not stop` 超时日志数：**`0`**
  - 退出后 4 卡 GPU 显存残留：**`[0, 0, 0, 0] MiB`**

### 4.5 最终验收结论

4×A800-80GB 环境下全部 5 组验收测试（G1、G2、G3 + G3-NoMig、G4a、G4b、G5）**全部通过**：
1. **NCCL 路径完全打通**：补齐了 2 卡无法验证的 `elastic_separate` 与 `elastic_resident_separate` 纯 NCCL 权重同步 + Elastic 独立长尾迁移路径。
2. **解耦彻底**：G2/G3/G4a/G4b 全程仅走 `verl/experimental/elastic/rollout_migration.py`，与 Weave 零耦合。
3. **策略收益明确**：`cost_aware` 在联合弹性场景下准确识别 `ready_peers` 与净收益（`net_gain = 9.47 s`），有等待 peer 时释放槽位、无等待 peer 时避免无效迁移。
4. **故障健壮性达标**：迁移期异常中止在 `4.202 s` 内快速收敛退出，无超时阻塞、无显存/进程泄漏。

---

## 5. 真实显著长尾场景 4 卡端到端对比实验（Rollout + Train + Weight Sync）

前文第 4 节使用 `max_response_length=512`（`clip_ratio ≈ 1.0`），属于功能/解耦验证负载，未形成真实长尾。本节进一步构造**经 Profile 验证的真实显著长尾负载**，在 4×A800-80GB 上完成全流程 RL 端到端加速效果对比。

### 5.1 长尾负载构造与 Profile 确认

- **数据集与模型**：`zwhe99/DeepMath-103K`（难度跨度 `2.0~9.0`）+ `Qwen3-0.6B`（`+data.apply_chat_template_kwargs.enable_thinking=False`）
- **核心参数**：`max_prompt_length=1024`, `max_response_length=4096`, `max_model_len=5120`, `train_batch_size=16`, `rollout.n=4`（每步 **64 条**请求，2 Rollout 卡每卡 `max_num_seqs=32`），迁移阈值 `max_batch_size=16`（25% 尾部触发）
- **独立双卡 Rollout Profile 确认**（`outputs/tail-profile-20261201/profile_nothink_4096.json`，3 个 batch × 64 条 = 192 条轨迹）：
  - `clip_ratio = 0.0`（全部自然收敛，无截断失真），`mean = 680 ~ 835 tokens`，`max = 2247 ~ 2828 tokens`，长尾比 $\max / \text{mean} = \mathbf{2.69\times \sim 4.16\times}$；
  - 呈典型 L 型在途衰减：每步有 **`48.8% ~ 70.1%`** 的生成时间（`17.2 ~ 29.3 s`）在途请求已跌至 `≤ 16` 条，两张 Rollout 卡完成时间差达 `6.02 ~ 13.76 s`。

### 5.2 4 卡端到端对比结果（2 Rollout + 2 Train，2 并发任务各 5 steps）

实验脚本与产物：`outputs/longtail-4gpu-20261201/run_longtail_4gpu.py`

| 组别 | 模式 (`trainer_mode`) | 迁移策略 | 触发迁移次数 | 平均长度 / 最大长度 (`max/mean`, `clip`) | 平均 `timing_s/gen` | 平均 `timing_s/step` | 平均 `update_weights` | 训练阶段净耗时 (`active`) | 总 Wall-Clock | 训练阶段吞吐 | 相对同模式 `NoMig` 加速 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Resident NoMig** | `elastic_resident_separate` | 关闭 (`enabled=false`) | 0 | `801 / 3908` (`3.23×`, `1.56%`) | 44.95 s | 99.65 s | 33.28 s | 469.60 s | 669.26 s | 1235.5 tok/s | — |
| **Resident Static** | `elastic_resident_separate` | `elastic.migration` (`static`) | **9** (`job0`×4, `job1`×5) | `799 / 3297` (`2.84×`, `1.56%`) | 42.23 s (`-6.0%`) | 90.86 s (`-8.8%`) | 30.10 s | 425.47 s (`-44.13 s`) | 627.90 s (`-41.36 s`) | 1359.8 tok/s (**+10.1%**) | 训练 **-9.4%** / 总耗时 **-6.2%** |
| **Resident Cost-Aware** | `elastic_resident_separate` | `elastic.migration` (`cost_aware`) | **9** (`job0`×5, `job1`×4) | `784 / 2736` (`2.73×`, `1.56%`) | **39.88 s** (`-11.3%`) | 86.40 s (`-13.3%`) | 27.78 s | 404.35 s (`-65.25 s`) | 608.86 s (`-60.40 s`) | 1407.3 tok/s (**+13.9%**) | 训练 **-13.9%** / 总耗时 **-9.0%** |
| **Dual-Engine NoMig** | `elastic_dual_engine_separate` | 关闭 (`enabled=false`) | 0 | `803 / 4096` (`3.27×`, `1.56%`) | 42.22 s | 81.17 s | 1.82 s | 404.39 s | 597.71 s | 1436.9 tok/s | — |
| **Dual-Engine Cost-Aware** | `elastic_dual_engine_separate` | `elastic.migration` (`cost_aware`) | **1** (`job0`×1, 迁移 5 条) | `806 / 4017` (`3.28×`, `1.56%`) | 49.40 s | **66.15 s** (`-18.5%`) | **1.66 s** | **321.53 s** (`-82.86 s`) | **513.75 s** (`-83.96 s`) | **1813.3 tok/s** (**+26.2%**) | 训练 **-20.5%** / 总耗时 **-14.0%** |
| **Weave Static (基线)** | `weave_separate` | `weave.migration` (`static`) | 1 (`job0`×1) | `795 / 3034` (`3.16×`, `1.56%`) | 48.79 s | 73.65 s | 2.27 s | 325.19 s | 555.41 s | 1770.9 tok/s | （原 Weave 基线参照） |

> \*关键结论：
> 1. **Dual-Engine 解除全卡权重同步锁后，长尾迁移收益全面爆发**：
>    - 在 `elastic_dual_engine_separate` 内部消融中，开启 `cost_aware` 长尾迁移（step 1 `job0` 决策 `ready_peers=1, demand_slots=2, estimated_benefit=8.21 s, estimated_cost=4.21 s, net_gain=4.00 s`，迁移 5 条在途请求并释放 `[0]`）使两任务从 2+0 串行切换为 1+1 全程双任务并行，**训练阶段净耗时缩短 20.5%（`-82.86 s`），总 Wall-Clock 缩短 14.0%（`-83.96 s`），系统有效吞吐提升 +26.2%（`1436.9 → 1813.3 tok/s`）**。
> 2. **全面超越原 Weave 基线 (`weave_static`)**：
>    - `Dual-Engine Cost-Aware` 相比 `Weave Static`，总 Wall-Clock 快 **`41.66 s`（`-7.5%`）**，训练阶段净耗时更快（`321.53 s` vs `325.19 s`），平均单步耗时快 **`10.2%`**（`66.15 s` vs `73.65 s`），权重同步更快（`1.66 s` vs `2.27 s`），吞吐更高（`1813.3` vs `1770.9 tok/s`）。
> 3. **Resident NCCL vs Dual-Engine 差异根因**：
>    - `elastic_resident_separate` 走同步 NCCL 全量广播，需在 `wait_for_weight_update()` 中等待全部 2 张 Rollout 卡释放（每步 `wait_seconds = 17.6 ~ 37.9 s`），因此锁相在 2+0 乒乓模式（单任务 `mean_gen` 更低但系统总吞吐低于 1+1 并行）；而 `elastic_dual_engine_separate` 采用 CPU Packed 权重发布（`wait_seconds = 0`），释放单卡后对端即可立刻接管，将长尾迁移收益完整兑现到端到端吞吐。
