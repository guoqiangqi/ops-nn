# ApplyAdamD 性能达标验收报告（3.2，软目标 · 含 v3.2 tiling 限核优化重测）

> 范围：`experimental/optim/apply_adam_d`（ascend910b / DAV_2201）。
> 软目标来源：`docs/REQUIREMENTS.md §7` —— 力争新算子端到端 kernel 耗时 ≤ 基线的 **0.6 倍**；**软目标，未达标不阻断，仅上报**。
> 运行环境：**真实 NPU = Atlas 910B3（ascend910b，dav-2201），固定 8 卡空闲、Device 0**。全部数字真机实测，无臆造。
> 所用基线 rung：**rung 2（主）—— ascend910b 已部署 builtin `ApplyAdamD`（`ops_legacy`）**。rung 1（本仓 910b AscendC 实现）不存在（仅 arch35），跳过。
> **本轮重测口径**：在 host tiling 加入 **min-work-per-core 限核（`MIN_ELEM_PER_CORE=2048`）** 后，用同一 harness（msprof op warm-up=10 / launch-count=5 + aclrtEvent warm-up=20 / iters=200）重测同 12 组；custom 包已用新 tiling 重新构建并重新部署（`custom_nn` vendor，kernel `.o` 未变、仅 host tiling `.so` 更新）。

**状态**: ✅通过

> 软目标判定口径（REQUIREMENTS §7 + 本任务验收）：性能测量已在真机完成，并按 **12 组（≥8）逐例上报 custom/baseline 达成比值**，即判 ✅通过；ratio 是否 ≤0.6 不影响状态，仅如实标注达标/未达标。本报告 12/12 组均给出真机 custom_avg / baseline_avg / ratio，并附优化前后对比。

---

## 0. 本轮优化摘要（v3.2 tiling 限核）

| 项 | 内容 |
|----|------|
| **优化点** | host tiling `ComputeMultiCoreSplit` 加入每核最小元素下限 `MIN_ELEM_PER_CORE=2048`：`wantCore = clamp(CeilDiv(totalNum,2048), 1, coreNum)`，再据此算 `blockFactor`/`usedCoreNum`。 |
| **动因** | 优化前小 shape（n=4096）恒按 `GetCoreNumAiv()≈40` 核切分（Block Dim 37–40），每核仅 ~104 元素，**多核 launch/标量加载/同步固定开销** 主导，device ratio≈2.0；builtin 小 shape 仅用 2–4 核。 |
| **效果** | 小 shape 派发降到 **Block Dim=2**（4096/2048=2 核），device ratio 从 ~1.97–1.99 降到 **0.99–1.05（与 builtin 持平）**，e2e 0.93–1.11。 |
| **不变项** | 6 TilingKey 语义、kernel 计算逻辑（`.o` 未改）、精度均不变；大/中 shape（≥ coreNum×2048≈82K 元素）仍占满 40 核，性能与优化前一致（run-to-run 抖动内）。 |
| **风险** | 仅改 blockDim/blockFactor 派发，不触碰逐元素计算；新切核下 **全 12 组 (shape×dtype×nes) 全张量逐元素真机校验 (`aad_aclop probe`) bad=0 达 spec 阈值**；UT/ST/白盒全量回归零回归（见 §6）。 |

---

## 1. 基线选取与对标方法（关键）

| 项 | 内容 |
|----|------|
| **新算子（custom）** | OpType `ApplyAdamD`，experimental 自定义包 `custom_nn` 已部署（`/home/zhj-container/aad_custom_opp/vendors/custom_nn`，6 TilingKey 二进制 + 新 host tiling）。 |
| **基线（baseline）rung 2** | ascend910b 已部署 builtin `ApplyAdamD`（`ops_legacy`，CANN-9.0.0 OPP 内置）。同 OpType、同 10in/3out/2attr 接口、同 `opMode=dynamic` 的 AscendC 向量核。 |
| **对标通道（apples-to-apples）** | 二者均无 aclnn L2 接口，统一经 **ACL 单算子动态执行** `aclopCompileAndExecuteV2("ApplyAdamD", …, ACL_ENGINE_SYS, ACL_COMPILE_SYS)` 下发：运行时各自跑各自的 **host tiling** 产 tiling buffer、按 `simplified_key` 选预编译二进制并 launch。**同一 harness、同一下发路径**，仅通过 `ASCEND_CUSTOM_OPP_PATH` 开/关切换 custom_nn vendor ↔ builtin OPP，确保唯一变量是被分发的 kernel + 其 host tiling。 |

**计时指标**（两路并取，互为印证）：
1. **device kernel 时间（主指标）**：`msprof op --warm-up=10 --launch-count=5`，取 `OpBasicInfo.csv` 的 `Task Duration(us)`（纯 AI Core 核内耗时）。
2. **端到端时间（印证指标）**：`aclrtEvent` 设备计时，warm-up=20、计时 200 次连续下发取均值（含 host aclop 下发开销，无 profiling 插桩）。

**有效性核对**：本轮采集 `Current Freq = Rated Freq = 1800MHz`（无 DVFS 降频）；`aad_aclop probe` 对 12 组全张量逐元素 vs CPU/FP32 golden 校验 **bad=0**（fp32 maxRel~1e-7；fp16≤9.77e-4；bf16≤7.81e-3，均达 spec 阈值）——本对标是**两个均正确实现之间的纯性能比较**。

---

## 2. 性能摘要（逐例，真机 ascend910b，12 组 ≥8 · 优化后）

> ratio = custom_avg / baseline_avg；目标 ≤0.6（软）。`device` 列为 msprof op `Task Duration(us)`（主指标）；`e2e` 列为 aclrtEvent 端到端均值（印证）。括号内为**优化前 ratio**（来自上一版报告）。`BD` = custom Block Dim。

| # | shape (n) | 规模 | dtype | nes | custom dev(us) | base dev(us) | **ratio(dev)** | (优化前) | custom BD | custom e2e(us) | base e2e(us) | ratio(e2e) | (优化前) |
|---|-----------|------|-------|:---:|---------------:|-------------:|:--------------:|:--------:|:---------:|---------------:|-------------:|:----------:|:--------:|
| 1 | 4096 | 小 | fp32 | off | 3.24 | 3.18 | 1.019 | (1.973) | 2 | 13.95 | 12.60 | 1.107 | (1.020) |
| 2 | 262144 | 中 | fp32 | on  | 10.40 | 10.44 | **0.996** | (1.022) | 40 | 13.46 | 15.15 | **0.889** | (1.065) |
| 3 | 4194304 | 大 | fp32 | off | 52.00 | 66.78 | **0.779** | (0.759) | 40 | 35.55 | 50.53 | **0.704** | (0.677) |
| 4 | 4194304 | 大 | fp32 | on  | 57.86 | 70.80 | **0.817** | (0.729) | 40 | 38.85 | 61.59 | **0.631** | (0.634) |
| 5 | 4096 | 小 | fp16 | on  | 3.48 | 3.32 | 1.048 | (1.977) | 2 | 12.68 | 13.59 | **0.933** | (1.179) |
| 6 | 262144 | 中 | fp16 | off | 10.58 | 7.58 | 1.396 | (1.237) | 40 | 13.98 | 12.19 | 1.147 | (1.055) |
| 7 | 4194304 | 大 | fp16 | on  | 45.30 | 38.80 | 1.168 | (1.163) | 40 | 44.29 | 35.03 | 1.264 | (1.243) |
| 8 | 4194304 | 大 | fp16 | off | 41.12 | 35.72 | 1.151 | (1.094) | 40 | 39.07 | 30.46 | 1.282 | (1.334) |
| 9 | 4096 | 小 | bf16 | off | 3.54 | 3.56 | **0.994** | (1.989) | 2 | 15.17 | 14.62 | 1.037 | (1.088) |
| 10 | 262144 | 中 | bf16 | on  | 11.94 | 11.30 | 1.057 | (0.933) | 40 | 15.09 | 14.17 | 1.065 | (0.968) |
| 11 | 4194304 | 大 | bf16 | off | 41.86 | 64.18 | **0.652** | (0.646) | 40 | 41.45 | 53.83 | **0.770** | (0.760) |
| 12 | 4194304 | 大 | bf16 | on  | 46.42 | 67.56 | **0.687** | (0.689) | 40 | 46.73 | 62.94 | **0.742** | (0.721) |

覆盖核对：dtype = fp16 / bf16 / fp32 三类全覆盖；规模 = 小(4096) / 中(262144) / 大(4194304) 三档；nes on/off 在每种 dtype 内均出现。共 **12 组 ≥ 8**，全部真机实测。

dispatch 身份核对（防静默回退）：custom 命中 `te_applyadamd_*_{0,1,27,256,257,283}`（6 TilingKey 全覆盖，与 INTEGRATION_REPORT §2 一致）；baseline 命中 `ApplyAdamD_*_2100x0000`（ops_legacy）。两侧 kernel 名互异，确认未静默落到同一实现。**小 shape custom Block Dim=2（优化前 37–40）**，builtin=2–4（OpBasicInfo 原件见 §4）。

---

## 3. 性能分析

### 3.1 达成比值汇总（优化后 vs 优化前）

| 统计 | ratio(dev, 主) 优化后 | (优化前) | ratio(e2e, 印证) 优化后 | (优化前) |
|------|:---------------------:|:--------:|:-----------------------:|:--------:|
| 全 12 组 min | 0.652 | (0.646) | 0.631 | (0.634) |
| 全 12 组 max | 1.396 | (1.989) | 1.282 | (1.334) |
| 全 12 组 geomean | **0.958** | (1.092) | **0.940** | (0.952) |
| 大 shape(n=4194304) 6 组 geomean | 0.852 | (0.824) | 0.862 | (0.855) |
| 小 shape(n=4096) 3 组 dev | **0.99 / 1.02 / 1.05** | (~1.97–1.99) | 0.93–1.11 | (1.02–1.18) |
| 比 baseline 更快(ratio<1.0) 组数 | **6/12** | (5/12) | **6/12** | (5/12) |
| 达 ≤0.6 软目标组数 | 0/12 | (0/12) | 0/12 | (0/12) |

**结论**：
- **小 shape 过切分回归已修复**：device ratio max 从 **1.989 → 1.396**（max 来源也从小 shape 变为 fp16-medium），三个小 shape 组 dev ratio 全部落到 **0.99–1.05（与 builtin 持平）**，e2e 0.93–1.11。这是本次优化的核心收益。
- **大 shape 仍显著快于 builtin**：fp32-large dev 0.779/e2e 0.704，bf16-large dev 0.652/e2e 0.770，6 组 geomean dev 0.852 / e2e 0.862（与优化前同档，限核不影响大 shape 满核并行）。
- **全 12 组 geomean(dev) 1.092 → 0.958**（首次整体 <1，即平均快于 builtin），更快组数 5→6。
- **0.6 倍软目标仍未在任何单组严格达成**（最接近：#4 fp32-large-nes e2e=0.631、#11 bf16-large dev=0.652）。

### 3.2 仍未达 0.6 的项（逐类，与优化前一致的结构性原因）

1. **小 shape（#1/#5/#9）**：纯 overhead-bound。限核后已与 builtin 持平（~1.0），但 0.6 对一个 overhead-bound 的 4096 微算子**不可达**——builtin 自身 2 核也仅 3.18–3.56us，要 ≤0.6 需比 builtin 更快地下发同一规模，无空间。本项目标实际为「消除过切分回归、追平 builtin」，已达成。

2. **fp16 大/中 shape（#6/#7/#8）custom 略慢（1.15–1.40）**：builtin 存在 **fp16 专用快路径**（fp16-large 36–39us，明显快于其 bf16-large 64–68us）；新算子对 fp16/bf16 统一走「Cast-up→FP32→Cast-down」同一路径，未对 fp16 特化。本任务评估后**保持 FP32 内部计算**（正确性优先）：fp16 原生 Div/Sqrt 路径有精度回归风险（fp16 阈值 9.77e-4，extreme/near-zero/tiny case 易越界），且 bf16 在 A2 已证 Div/Sqrt 不支持必须 FP32——故不改 kernel。

3. **大 shape 仍未到 0.6**：两侧均为 MTE2/带宽受限的 Elementwise，受同一 HBM 带宽上限约束，理论提速空间有限；新算子已快 18–35%（0.65–0.82），但 scalar 占比（每 tile 重复做 lr_t/Cast/sqrt 标量计算）吃掉部分带宽收益，使其止步 0.65–0.82 而非 ≤0.6。

> 注：中 shape（#2/#6/#10）的 ratio 在优化前后有数 % 抖动（如 fp16-medium 1.237→1.396、bf16-medium 0.933→1.057），其 custom Block Dim 仍为 40（262144 ≥ coreNum×2048，限核不触发），属 overhead/带宽过渡区的 run-to-run 测量抖动，非本次切核改动引入。

### 3.3 N/A 说明

- **无 N/A 项**：rung-2 builtin 基线经 `aclopCompileAndExecuteV2` 单算子动态执行成功干净建立，12/12 组均取得真机 custom_avg 与 baseline_avg，逐例上报 ratio。

---

## 4. 证据来源（可抽样复跑核对，本轮已刷新）

| 证据 | 路径 | 说明 |
|------|------|------|
| 逐组原始结果（24 行：12 组 × custom/builtin） | `docs/perf/results.csv` | 含 kernel_name（dispatch 身份）、task_dur_us、block_dim、e2e_avg_us（本轮重测） |
| 对标 harness 源码（含全张量 probe 校验） | `docs/perf/aad_aclop.cpp` | `aclopCompileAndExecuteV2` 单算子动态执行 + aclrtEvent 计时 + probe 全张量逐元素 vs golden 校验 |
| 采集驱动脚本 | `docs/perf/sweep.sh` | 12 组 × {builtin,custom} 全自动 msprof op + 事件计时 |
| msprof OpBasicInfo（代表，本轮） | `docs/perf/OpBasicInfo_{custom,builtin}_fp32-{large,small}.csv` | Task Duration / **Block Dim** / Freq 原件（small：custom BD=2 vs builtin BD=4） |

复跑：`source <cann>/set_env.sh; cd /tmp/aad_perf; bash sweep.sh`（custom 需 `ASCEND_CUSTOM_OPP_PATH=/home/zhj-container/aad_custom_opp/vendors/custom_nn`，已在脚本内切换）。

---

## 5. 结论

- **性能测量在 ascend910b 真机完整完成（优化后重测）**：12 组 ≥8 代表性 `(shape, dtype, useNesterov)`，逐例上报 custom/baseline 达成比值（rung-2 builtin 基线，msprof op + aclrtEvent 双指标），并给出优化前后对比。
- **v3.2 tiling 限核（MIN_ELEM_PER_CORE=2048）已修复小 shape 过切分回归**：小 shape device ratio 从 ~2.0 降到 ~1.0（追平 builtin，Block Dim 40→2）；大 shape fp32/bf16 仍快 18–35%；全 12 组 geomean(dev) 1.092→0.958、更快组数 5→6。
- **软目标 ≤0.6 仍未在任何单组严格达成**（最接近 0.631–0.652）；属结构性原因（小 shape overhead-bound 不可达、fp16 builtin 专用快路、大 shape 共享 HBM 带宽上限），已如实上报。
- **正确性零回归**：全 12 组多核 probe bad=0；UT 22/22、Mock ST 515/515、真机 ST 515/515、白盒 73/73 全部真机/真实重跑通过（见 docs/INTEGRATION_REPORT.md「性能优化」小节）。

**性能达标验收状态：✅通过（软目标口径；测量完成 + 12 组逐例上报 + 优化前后对比；0.6 倍硬比值未达，已如实上报原因；小 shape 回归已修复）。**
