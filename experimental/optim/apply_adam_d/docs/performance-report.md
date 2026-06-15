# ApplyAdamD 性能达标验收报告（3.2，软目标）

> 范围：`experimental/optim/apply_adam_d`（ascend910b / DAV_2201）。
> 软目标来源：`docs/REQUIREMENTS.md §7` —— 力争新算子端到端 kernel 耗时 ≤ 基线的 **0.6 倍**；**软目标，未达标不阻断，仅上报**。
> 运行环境：**真实 NPU = Atlas 910B3（ascend910b，dav-2201），固定 8 卡空闲、Device 0**。全部数字真机实测，无臆造。
> 所用基线 rung：**rung 2（主）—— ascend910b 已部署 builtin `ApplyAdamD`（`opp/built-in/.../ascend910b/ops_legacy/apply_adam_d`）**。rung 1（本仓 910b AscendC 实现）不存在（仅 arch35），跳过。

**状态**: ✅通过

> 软目标判定口径（REQUIREMENTS §7 + 本任务验收）：性能测量已在真机完成，并按 **12 组（≥8）逐例上报 custom/baseline 达成比值**，即判 ✅通过；ratio 是否 ≤0.6 不影响状态，仅如实标注达标/未达标。本报告 12/12 组均给出真机 custom_avg / baseline_avg / ratio。

---

## 1. 基线选取与对标方法（关键）

| 项 | 内容 |
|----|------|
| **新算子（custom）** | OpType `ApplyAdamD`，experimental 自定义包 `custom_nn` 已部署（`/home/zhj-container/aad_custom_opp/vendors/custom_nn`，6 TilingKey 二进制）。 |
| **基线（baseline）rung 2** | ascend910b 已部署 builtin `ApplyAdamD`（`ops_legacy`，CANN-9.0.0 OPP 内置，12 个预编译二进制）。同 OpType、同 10in/3out/2attr 接口、同为 `opMode=dynamic` 的 AscendC 向量核（`magic=RT_DEV_BINARY_MAGIC_ELF_AIVEC`）。 |
| **对标通道（apples-to-apples）** | 二者均无 aclnn L2 接口，统一经 **ACL 单算子动态执行** `aclopCompileAndExecuteV2("ApplyAdamD", …, ACL_ENGINE_SYS, ACL_COMPILE_SYS)` 下发：该 API 调用各自的 **host tiling** 产出 tiling buffer、按 `simplified_key` 选预编译二进制并 launch。**同一 harness、同一下发路径**，仅通过 `ASCEND_CUSTOM_OPP_PATH` 开/关切换 custom_nn vendor（vendor 优先）↔ builtin OPP，确保唯一变量是被分发的 kernel。 |
| **rung 3（TBE）** | CANN-Dev `tbe/impl/{apply_adam_d.py,dynamic/apply_adam_d.py}`。已部署 builtin（rung 2）即该 TBE 在 ascend910b 的预编译产物，故 rung 2 实测已等价覆盖 rung 3 的运行态性能；未另行编译 TBE 源（见 §6）。 |

**为何不用 GE 图模式 / 不直调 builtin 预编译 `.o`**：
- 本算子无 aclnn，GE 单算子建图在本环境已被前序阶段判定为难以干净建立（LOG 记录 GE 建图成本回退）。
- builtin 预编译 kernel 的 TilingKey（`…_210010000` 等 TBE 风格）与其专属 tiling buffer 布局不公开，无法以 `<<<>>>` 直调复现其 tiling，**不可作 apples-to-apples**。
- `aclopCompileAndExecuteV2` 让 **运行时各自跑各自的 host tiling**，是本环境下唯一可干净建立、且对两侧完全对称的下发路径——故采用之，rung-2 builtin 图模式端到端计时**已成功建立**，无需退化为「仅新算子绝对耗时 + baseline N/A」。

**计时指标**（两路并取，互为印证）：
1. **device kernel 时间（主指标）**：`msprof op --warm-up=10 --launch-count=5`（满足 §7「warm-up≥10、launch-count≥5」口径），取 `OpBasicInfo.csv` 的 `Task Duration(us)`（= op 统计 Avg Time(us) 的 msprof op 等价产出，纯 AI Core 核内耗时）。
2. **端到端时间（印证指标）**：`aclrtEvent` 设备计时，warm-up=20、计时 200 次连续下发取均值（含 host aclop 下发开销，无 profiling 插桩）。

**有效性核对**：24 次采集 `Current Freq = Rated Freq = 1800MHz`（无 DVFS 降频）；probe 阶段 custom 与 builtin 输出均对 CPU/FP32 golden 校验通过（custom fp32 abs=0；fp16/bf16 在 dtype 舍入内）——本对标是**两个均正确实现之间的纯性能比较**。

---

## 2. 性能摘要（逐例，真机 ascend910b，12 组 ≥8）

> ratio = custom_avg / baseline_avg；目标 ≤0.6（软）。`device` 列为 msprof op `Task Duration(us)`（主指标）；`e2e` 列为 aclrtEvent 端到端均值（印证）。

| # | shape (n) | 规模 | dtype | useNesterov | custom device(us) | baseline device(us) | **ratio(device)** | ≤0.6 | custom e2e(us) | baseline e2e(us) | ratio(e2e) |
|---|-----------|------|-------|:-----------:|------------------:|--------------------:|:-----------------:|:----:|---------------:|-----------------:|:----------:|
| 1 | 4096 | 小 | fp32 | off | 7.38 | 3.74 | 1.973 | ❌ | 13.12 | 12.86 | 1.020 |
| 2 | 262144 | 中 | fp32 | on  | 11.36 | 11.12 | 1.022 | ❌ | 13.09 | 12.29 | 1.065 |
| 3 | 4194304 | 大 | fp32 | off | 50.48 | 66.52 | **0.759** | ❌ | 34.64 | 51.20 | 0.677 |
| 4 | 4194304 | 大 | fp32 | on  | 51.58 | 70.76 | **0.729** | ❌ | 38.87 | 61.31 | **0.634** |
| 5 | 4096 | 小 | fp16 | on  | 6.88 | 3.48 | 1.977 | ❌ | 15.81 | 13.41 | 1.179 |
| 6 | 262144 | 中 | fp16 | off | 10.34 | 8.36 | 1.237 | ❌ | 13.15 | 12.47 | 1.055 |
| 7 | 4194304 | 大 | fp16 | on  | 46.48 | 39.96 | 1.163 | ❌ | 44.40 | 35.72 | 1.243 |
| 8 | 4194304 | 大 | fp16 | off | 39.40 | 36.02 | 1.094 | ❌ | 40.16 | 30.10 | 1.334 |
| 9 | 4096 | 小 | bf16 | off | 7.04 | 3.54 | 1.989 | ❌ | 12.99 | 11.94 | 1.088 |
| 10 | 262144 | 中 | bf16 | on  | 10.78 | 11.56 | **0.933** | ❌ | 12.31 | 12.72 | 0.968 |
| 11 | 4194304 | 大 | bf16 | off | 41.62 | 64.38 | **0.646** | ❌ | 40.69 | 53.55 | 0.760 |
| 12 | 4194304 | 大 | bf16 | on  | 46.06 | 66.82 | **0.689** | ❌ | 45.98 | 63.76 | 0.721 |

覆盖核对：dtype = fp16 / bf16 / fp32 三类全覆盖；规模 = 小(4096) / 中(262144) / 大(4194304) 三档；useNesterov on/off 在每种 dtype 内均出现。共 **12 组 ≥ 8**，全部真机实测。

dispatch 身份核对（防静默回退）：custom 命中 `te_applyadamd_*_{0,1,27,256,257,283}`（6 TilingKey 全覆盖，与 INTEGRATION_REPORT §2 映射一致）；baseline 命中 `ApplyAdamD_*_2100x0000`（ops_legacy）。两侧 kernel 名互异，确认未静默落到同一实现。

---

## 3. 性能分析

### 3.1 达成比值汇总

| 统计 | ratio(device, 主) | ratio(e2e, 印证) |
|------|:-----------------:|:----------------:|
| 全 12 组 min | 0.646 | 0.634 |
| 全 12 组 max | 1.989 | 1.334 |
| 全 12 组 geomean | 1.092 | 0.952 |
| **大 shape(n=4194304) 6 组 geomean** | **0.824** | **0.855** |
| 比 baseline 更快(ratio<1.0) 组数 | 5/12 | 5/12 |
| 达 ≤0.6 软目标组数 | **0/12** | **0/12** |

**结论**：**0.6 倍软目标在任何单组上均未严格达成**（最接近：#4 fp32-large-nes e2e=0.634、#11 bf16-large device=0.646）。但新算子在**大 shape 的 fp32 与 bf16**（即真正吃带宽、kernel 耗时占主导的区间）上**显著快于 builtin**（device ratio 0.65–0.76，约提速 24%–35%），大 shape 整体 geomean ≈0.82(device)/0.86(e2e)。

### 3.2 未达标项原因（逐类）

1. **小 shape（#1/#5/#9，n=4096）device ratio≈2.0**：纯 overhead-bound。msprof 显示 builtin 小 shape 仅用 `Block Dim=2~4`，而新算子 tiling 恒定按 `GetCoreNumAiv()`≈40 核切分（`Block Dim=37~40`），4096 元素摊到 40 核后单核数据极少，**多核 launch/同步固定开销** 反成主导，故慢于少核的 builtin。这是 tiling 切核策略差异，非计算逻辑问题。（e2e 上该差异被 ~12us 的 aclop host 下发开销摊薄，ratio 回落到 ~1.0–1.18。）

2. **fp16 大 shape（#7/#8）custom 略慢（1.09–1.16）**：builtin 存在 **fp16 专用快路径**（fp16-large 仅 36–40us，明显快于其 bf16-large 64–67us）；新算子对 fp16/bf16 统一走「Cast-up→FP32→Cast-down」同一路径（fp16≈bf16≈39–46us），未对 fp16 特化，故在 fp16 上追平而非超越 builtin。

3. **中 shape（#2/#6/#10）ratio≈0.93–1.24**：处于 overhead 与带宽的过渡区，两侧接近，互有胜负。

4. **大 shape 仍未到 0.6**：两侧均为 **MTE2/带宽受限**（`aiv_mte2_ratio`≈0.95–0.97）的 Elementwise，受同一 HBM 带宽上限约束，理论提速空间有限；新算子已通过更优的搬运/流水把 fp32-large 的有效 MTE2 带宽提到 33.9 GB/s（builtin 25.8 GB/s），但新算子 `aiv_scalar_ratio`≈0.63（builtin 0.11）—— 每 tile 重复做 lr_t / Cast / sqrt 等标量计算带来较高 scalar 占比，吃掉了部分带宽收益，使其止步于 0.65–0.76 而非 ≤0.6。

> 受 §7「软目标、未达标不阻断」与本任务「不改 kernel/host 实现」约束，本报告仅如实上报，不做优化改动。可选优化方向（留待后续，非本任务交付）：小 shape 限核（按数据量 cap blockDim）以削减启动开销；fp16 特化路径；标量量（lr_t/Cast 标量）跨 tile 复用以降 scalar_ratio。

### 3.3 计时方法与参数

- **主指标**：`msprof op --warm-up=10 --launch-count=5`（满足 §7 口径），逐组取 `OpBasicInfo.csv:Task Duration(us)`。msprof op 即 §7 所述「op_statistic Avg Time(us)」的 msprof op 产出形态。
- **印证指标**：`aclrtEventElapsedTime`，warm-up=20、计时 iters=200 连续下发取均值（远超 launch-count≥5 的稳定性要求），无 profiling 插桩。
- 两指标 ratio **方向一致**（大 fp32/bf16 双双 <1，小 shape 与 fp16-large 双双 >1），相互印证，无矛盾。device 主指标在大 shape 上略高于无插桩的 e2e（profiling 插桩开销 + msprof 每次重启进程的冷启动 vs 连续热循环），但**两侧用同一 msprof 设置采集，ratio 对称、可比**。

### 3.4 N/A 说明

- **无 N/A 项**：rung-2 builtin 基线在本环境经 `aclopCompileAndExecuteV2` 单算子动态执行**成功干净建立**，12/12 组均取得真机 custom_avg 与 baseline_avg，逐例上报 ratio。
- rung 3（TBE 源码编译运行）未单独执行：已部署 builtin 即 TBE 在 ascend910b 的预编译运行态，rung 2 已覆盖其性能口径；另行 JIT 编译 TBE 源无额外信息增益，且非 apples-to-apples（同一下发路径）所需。

---

## 4. 证据来源（可抽样复跑核对）

| 证据 | 路径 | 说明 |
|------|------|------|
| 逐组原始结果（24 行：12 组 × custom/builtin） | `docs/perf/results.csv` | 含 kernel_name（dispatch 身份）、task_dur_us、block_dim、e2e_avg_us |
| 对标 harness 源码 | `docs/perf/aad_aclop.cpp` | `aclopCompileAndExecuteV2` 单算子动态执行 + aclrtEvent 计时 |
| 采集驱动脚本 | `docs/perf/sweep.sh` | 12 组 × {builtin,custom} 全自动 msprof op + 事件计时 |
| msprof OpBasicInfo（代表） | `docs/perf/OpBasicInfo_{custom,builtin}_fp32-large.csv` | Task Duration / Block Dim / Freq 原件 |
| 完整 OPPROF 采集（24 套 8-CSV） | `/tmp/aad_perf/mp/*/OPPROF_*/`（非交付件，临时） | PipeUtilization 等逐核流水占比原始数据 |

复跑：`source <cann>/set_env.sh; cd /tmp/aad_perf; bash sweep.sh`（custom 需 `ASCEND_CUSTOM_OPP_PATH=/home/zhj-container/aad_custom_opp/vendors/custom_nn`，已在脚本内切换）。

---

## 5. 结论

- **性能测量在 ascend910b 真机完整完成**：12 组 ≥8 代表性 `(shape, dtype, useNesterov)`，逐例上报 custom/baseline 达成比值（rung-2 builtin 基线，msprof op + aclrtEvent 双指标）。
- **软目标 ≤0.6 未在任何单组严格达成**（最接近 0.63–0.65）；新算子在**大 shape fp32/bf16 显著快于 builtin（约 24%–35%）**，小 shape 与 fp16-large 因切核开销 / builtin fp16 特化而慢于 builtin。
- 依 REQUIREMENTS §7「软目标、未达标不阻断、仅上报」与本任务验收口径（测量完成 + ≥8 组逐例上报即判通过）：

**性能达标验收状态：✅通过（软目标口径；0.6 倍硬比值未达，已如实上报原因与优化方向）。**
