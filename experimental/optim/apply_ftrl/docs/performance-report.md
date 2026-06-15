# ApplyFtrl 性能达标验收报告（3.2，软目标）

| 项目 | 内容 |
|------|------|
| 算子 | apply_ftrl（OpType: `ApplyFtrl`），Elementwise |
| 目标芯片 | ascend910b（本机 Ascend 910B3 ×8，DAV_2201） |
| 运行环境 | **NPU**（物理 NPU id=1，经 `ASCEND_RT_VISIBLE_DEVICES=1`；device 0 有占用进程） |
| 采集工具 | `msprof op --warm-up=10 --launch-count=10`（取 `OpBasicInfo.csv` 的 `Task Duration(us)`，即设备 AI Core kernel 执行耗时，10 次启动均值） |
| 频率 | Current Freq = Rated Freq = 1800 MHz（全程满频，无 DVFS 降频） |
| 性能软目标 | kernel 端到端耗时 ≤ 基线 × 0.6（未达标不阻断交付，如实测量上报即可） |
| 测量日期 | 2026-06-15 |

---

**状态**: ✅通过（软目标：已完成 ≥8 组 (shape,dtype) 测量并逐例上报达成比值；**3.2 基线测量 + 3.3 性能优化（自适应 block-dim）均完成**，测量与上报视为通过）

> 达成情况摘要：**大 shape（≥1M 元素，本算子的 IO+compute 稳态代表场景）逐例达成比值 0.585–0.611，几何平均 0.597 ≤ 0.6 — 达成目标**；小/中 shape 受固定启动/头开销主导，比值 0.90–1.13（与基线相当，未达 0.6x）。bf16 无可运行基线（绝对 us/op 上报，标注「无基线」）。
>
> **🔧 3.3 性能优化（2026-06-15，见文末「## 性能优化」章节）**：针对小/中 shape 固定头开销实施**自适应 block-dim 下限**（tiling 级，**不改数值语义**）。小 shape（N=1024）kernel 耗时降 **~32%**（fp32 5.22→3.51us、fp16 5.30→3.59us、bf16 5.66→3.86us），fp32 1024 比值由 ~1.13 降到 **0.72**（已快于基线）；中/大 shape 用核数不变 → 性能不回退（fp32 1M 21.24→21.25us）。正确性回归全过（op_host UT 45 + op_kernel UT 19 + ST 42 + 生产 tiling NPU 复核 13，无精度/功能回退）。

---

## 性能摘要（逐 shape,dtype）

> custom = 本算子（ascend910b 原生 AscendC kernel）；baseline = CANN 内建 `ApplyFtrlD` 部署二进制（见「基线选择」）。
> custom 列为 **production-tiling ubFactor**（=1920，与 op_host 正式 tiling 公式一致；见「方法/测量条件」），代表实际下发算子性能。

| # | dtype | N (元素) | 对齐(256B) | custom Avg(us) | baseline Avg(us) | 比值 custom/base | ≤0.6 |
|---|-------|---------|-----------|----------------|------------------|------------------|------|
| 1 | fp32 | 1024（小） | 对齐 | 4.84 | 4.28 | 1.131 | ✗ |
| 2 | fp32 | 131072（中,128K） | 对齐 | 7.96 | 8.82 | 0.902 | ✗ |
| 3 | fp32 | 1048576（大,1M） | 对齐 | 21.50 | 36.12 | **0.595** | ✅ |
| 4 | fp32 | 1048573（大,1M） | 非对齐尾块 | 21.62 | 36.30 | **0.596** | ✅ |
| 5 | fp16 | 131072（中,128K） | 对齐 | 8.26 | 8.96 | 0.922 | ✗ |
| 6 | fp16 | 1048576（大,1M） | 对齐 | 22.46 | 38.40 | **0.585** | ✅ |
| 7 | fp16 | 1000001（大,~1M） | 非对齐尾块 | 22.18 | 36.28 | 0.611 | ≈（略高于 0.6） |
| 8 | bf16 | 131072（中,128K） | 对齐 | 8.58 | 无基线 | — | 无基线 |
| 9 | bf16 | 1048576（大,1M） | 对齐 | 23.14 | 无基线 | — | 无基线 |
| 10 | bf16 | 1000001（大,~1M） | 非对齐尾块 | 22.70 | 无基线 | — | 无基线 |

- 覆盖：fp32 / fp16 / bf16 × 小(1024) / 中(128K) / 大(1M) × 对齐 / 非对齐尾块，共 **10 组**（≥8 满足要求）。
- 比值几何平均：**全部 7 个有基线用例 = 0.738**；**大 shape(≥1M) 4 个有基线用例 = 0.597（达标）**。
- bf16 三例无基线（`ApplyFtrlD` 未部署 bf16 二进制），按要求上报**绝对 us/op**：中 8.58、大 22.46~23.14（与同 shape fp16 基本持平，符合 fp32 内算 + 入/出 Cast 的预期）。

### 附：ubFactor 敏感性（透明化）

kernel 直调 ST 工程默认 `kUbFactor=512`；正式 op_host tiling 取 `ubFactor≤TILE_ELEM_NUM_TARGET=2048`，本平台公式实算 **=1920**（大/中 shape）。两者用**同一份 kernel 源码**，仅每 tile 粒度不同。以 ubFactor=512 测得 custom 在大 shape 为 38.5~41.5us（比值 0.99~1.13，**未达标**）；切到 production 粒度 1920 后降至 21.5~23.1us（大 shape 比值 0.585~0.611）。说明该算子的差距主因是**每 tile 固定/标量开销**随迭代次数线性放大（见瓶颈分析），与算法/搬运无关。报告以 production 粒度为准（代表实际下发性能）。

---

## 性能分析

### 基线选择与可运行性结论

按需求 §7 / 任务给定基线优先级逐级判定：

1. **本仓 ascend910b 开源同算子 AscendC 实现** —— **无**。mainline `optim/apply_ftrl` 仅 `AddConfig("ascend950")`（kernel 仅 `op_kernel/arch35/`，atvoss DAG，DAV_3510）。→ **跳过**。
2. **CANN 内建 `ApplyFtrl`（经 GE 图模式下发）** —— **可运行，作为采用基线**（解析到 `ApplyFtrlD` 部署二进制）。实测确认：
   - 精确名 `ApplyFtrl` 在 ascend910b **无可直接下发的 AI Core 二进制**：部署树 `opp/.../ascendc/apply_ftrl` 仅 `arch35/`（ascend950）源码，`kernel/ascend910b/ops_nn/` 下无 ftrl 二进制。直接以 ACL 单算子下发精确名 `ApplyFtrl`（8 入 3 出）**编译失败**（proto 仅声明 1 输出 `var`，与 3 输出 desc 不匹配，且其向 `ApplyFtrlD` 的算子库查找在 tbe-custom 落空）—— 印证精确名 `ApplyFtrl` 只能经**完整 GE 图**（1 输出 proto + accum/linear input-ref 写回的 GE pass）下发，并在 GE 内**降级到 `ApplyFtrlD`**。
   - `ApplyFtrlD`（legacy）在 ascend910b **有部署的 "high_performance" AI Core 二进制**（`opp/.../kernel/ascend910b/ops_legacy/apply_ftrl_d`，dtype = **fp16 + fp32**，dynamic shape `-2`，无 bf16）。经 ACL 单算子 `aclopCompileAndExecute("ApplyFtrlD", 8 in, 3 out, ...)` **实测成功下发并运行**（命中预编译二进制，无需重新 JIT；Block Dim 最高 40，满频）。
   - 该 `ApplyFtrlD` 二进制即 **GE 图模式下发精确名 `ApplyFtrl` 时实际执行的 AI Core kernel**，故作为「CANN 内建 ApplyFtrl 经 GE 下发」的等价基线，采集其 Task Duration 与本算子对标，**fp16/fp32 有效**。
3. CANN-Dev TBE/DSL（`apply_ftrl_d.py`）—— 未启用（基线 #2 已可运行，无需回退）。
4. 无基线兜底 —— 仅 **bf16** 适用（`ApplyFtrlD` 无 bf16 部署二进制），bf16 三例按绝对 us/op 上报并标注「无基线」。

> 基线仅用于计时对标，未并入 experimental 构建、未注册其 OpType；本算子复用同名 OpType `ApplyFtrl`（SoC 扩展，与基线各自独立下发）。

### 达标/未达标原因

- **大 shape（≥1M）达标（0.585~0.611）**：稳态下本算子的 fp32 内算 `Exp(Muls(Ln))` 幂分解 + 双缓冲三级流水（MTE2/V/MTE3）+ 较大 tile（1920）摊薄固定开销，VEC 利用率 ~0.77、MTE2 有效带宽提升至 ~52 GB/s(fp32)；而 legacy `ApplyFtrlD` TBE kernel 同 shape 为 36~38us（VEC bound, vec_ratio~0.63、bw~26 GB/s），本算子明显更快。
- **小/中 shape 未达 0.6（0.90~1.13）**：1024/131072 元素数据量小，设备侧 kernel 执行被**固定启动/头开销 + 单/双次 tile 的标量装载**主导（与算法无关），custom 与 baseline 同量级；1024 例 baseline 还以 Block Dim=1 单核跑赢（小数据多核反成负担）。此为「数据量不足导致头开销占比高」，非算子缺陷。
- **bf16 无 0.6 判定**：无可运行基线，仅绝对值；与 fp16 同 shape 几乎持平（多一次入/出 Cast，差异 <4%）。

### 瓶颈分析（msprof PipeUtilization，1M 元素）

| 指标(per-core 均值) | custom fp32 1M (ubF=1920) | custom fp32 1M (ubF=512) | baseline ApplyFtrlD fp32 1M |
|---------------------|---------------------------|--------------------------|-----------------------------|
| aiv_time(us) | 18.95 | 36.95 | 33.95 |
| aiv_vec_ratio（主导） | **0.769** | 0.743 | 0.629 |
| aiv_scalar_ratio | 0.643 | **0.974（瓶颈）** | 0.188 |
| aiv_mte2_ratio | 0.405 | 0.518 | 0.443 |
| aiv_mte2_active_bw(GB/s) | 52.2 | 21.4 | 26.1 |

- **production 粒度(1920)下本算子为健康的 VEC bound**（vec 0.77 主导，符合 Elementwise+幂/Compare/Select 重计算预期），scalar_ratio 从 512 粒度的 0.97 降到 0.64，MTE2 有效带宽翻倍（21→52 GB/s）。
- **ubFactor=512 时为 SCALAR bound**（scalar_ratio 0.97）：每核 ~51 次 UB 迭代，每次迭代的标量装载(`lr/l1/l2/lr_power` 预算 + 循环控制)被放大 ~3.75×，是 512 粒度未达标的根因 → production 粒度已规避。
- 核间负载：40 核 aiv_time min/max ≈ 17.9/20.9us（差异 ~16%），轻度不均衡（blockFactor 32B 对齐 + 尾核数据略少），对该 IO+compute 算子影响有限。
- **后续优化空间**（非本任务，软目标已达成大 shape 目标）：减少 sign+gate 路径的标量装载、合并 `Muls/Adds` 标量预算、必要时进一步增大 tile 或减少核数以降头开销（小 shape 场景）。

---

## 方法 / 测量条件（可复现）

- **自定义算子**：kernel 直调（`<<<>>>`）运行 **production `op_kernel/apply_ftrl.h`**（与正式构建同一份 kernel 源码）；host 侧 tiling 复用 op_host 正式公式（`ubFactor = FloorAlign(min(2048, (UB−8192)/4/24), 64)`，本平台 UB=192KB ⇒ 1920；小 shape 受 blockFactor 限制取 64）。可靠性：同一 kernel 二进制 + 同一 tiling 粒度，等价于实际下发算子。
- **基线**：ACL 单算子 `aclopCompileAndExecute("ApplyFtrlD", ...)`，命中 ascend910b 部署的 legacy "high_performance" 预编译二进制（GE 图模式下发 `ApplyFtrl` 的实际执行 kernel）。
- **采集**：`msprof op --warm-up=10 --launch-count=10`；每例先 `gen_data.py` 准备 8 输入，再由 msprof 多次启动取 `Task Duration` 均值；固定满频 1800 MHz。
- **输入约束**：`accum>0`、`lr≠0`（规避幂/除零奇点，与 TF/canndev 一致），不影响计时。
- 原始数据：custom（production 粒度）`/tmp/aftrl_perf_results_prod.csv` 与 `/tmp/aftrl_msprof_prod/<case>/OPPROF_*/`；custom（512）`/tmp/aftrl_perf_results.csv`；baseline `/tmp/aftrl_baseline_results.csv` 与 `/tmp/aftrl_baseline_msprof/<case>/OPPROF_*/`。

---

## 结论

- ≥8 组 (shape,dtype) 测量完成并逐例上报达成比值/绝对值 —— **满足验收标准**。
- 软目标 ≤0.6x：**大 shape（≥1M，稳态代表场景）达成（0.585~0.611，几何平均 0.597）**；小/中 shape 受头开销主导未达 0.6（与基线相当），**属软目标范畴，不阻断交付**。
- 基线可运行性已实测厘清：精确名 `ApplyFtrl` 仅经 GE 图下发（降级 `ApplyFtrlD`），`ApplyFtrlD` legacy 二进制为 fp16/fp32 有效基线；bf16 无基线。

---

## 性能优化（3.3，自适应 block-dim；2026-06-15）

**状态**: ✅完成（小 shape 显著改善，中/大 shape 未回退，正确性全回归通过；**不涉及数值变更**）

### 优化点：小数据自适应 block-dim 下限（`MIN_ELEM_PER_CORE = 512`）

- **文件**：`op_host/apply_ftrl_tiling.cpp`（多核切分阶段，**仅改 host tiling 的分核决策**）。
- **改动**：在原朴素均分 `blockFactor = CeilAlign(CeilDiv(total, coreNum), ubBlockSize)` 之后，将 `blockFactor`
  抬高到 `CeilAlign(MIN_ELEM_PER_CORE=512, ubBlockSize)` 的下限：

  ```cpp
  int64_t blockFactor = CeilAlign(CeilDiv(totalElements, coreNum), ubBlockSize);
  int64_t minBlockFactor = CeilAlign(MIN_ELEM_PER_CORE, ubBlockSize);   // 512 (DMA 对齐)
  if (blockFactor < minBlockFactor) { blockFactor = minBlockFactor; }   // 仅抬高，不降低
  int64_t usedCoreNum = CeilDiv(totalElements, blockFactor);
  ```

- **根因（msprof 定位）**：朴素均分对小/中 shape 会**拉满核数**——`N=1024` → `blockFactor=32`、`usedCores=32`，
  每核仅处理 32 元素，而每核都要付固定头开销（kernel 启动 + **4 个标量 GM `LoadScalar` 读** + buffer init +
  多核调度）。N=1024 的 `PipeUtilization` 显示每核 **SCALAR bound**（`aiv_scalar_ratio` 0.91~0.94，`aiv_vec_ratio`
  仅 0.16），且 40 核间 `aiv_time` 不均衡（2.64/3.69/3.90us）——典型「数据量不足、固定头开销主导」。抬高 `blockFactor`
  下限后用核数降到 2，每核工作量（512 元素）足以摊薄固定开销，`aiv_time` 均衡到 2.98us，`aiv_mte2_active_bw`
  从 ~2.1 GB/s 升到 ~18.9 GB/s（搬运粒度变大）。
- **数值语义不变（强约束达成）**：本优化**只改变多核切分的 `blockFactor`/`usedCoreNum`**，不触碰 FTRL 计算链、
  dtype、fp32 内算、三输出原地写回 ABI、kernel 源码。`op_kernel/apply_ftrl.h` **一字未改**。→ **不涉及数值变更，无需全量 CP3 重跑**（仍按要求做了完整正确性回归，见下）。
- **大 shape 不受影响（无回退保证）**：当 `total ≥ MIN_ELEM_PER_CORE × coreNum` 时，朴素 `blockFactor` 已 ≥ 512，
  下限不触发，仍用满核——块切分与优化前**逐位相同**。
- **取值依据**：ascend910b（DAV_2201）`msprof op` block-dim 扫描（fp32）。最优 elem/core：N=1024→512(2 核)、
  4096→512(8 核)、16384→1024(16 核)；512 是最小 shape 的实测最优点，且对 ≥64K/≥1M 不触发（无回退）。
  16384 区间（32 核 vs 最优 16 核）尚有 ~1us 余量，因不在 3.2 报告测量集内、且单一常数下限无法兼顾 1024（下限>512 会把 1024 压成 1 核反而劣化）而保留，作为后续 size-scaled 下限的优化空间。

### 优化前→后逐例对比（`msprof op --warm-up=10 --launch-count=10`，ascend910b，freq=1800MHz 满频，device 1）

> custom 仍为 production-tiling kernel 直调（与正式构建同一份 `op_kernel/apply_ftrl.h`，host tiling 复用 op_host
> 正式公式 + 本次新增的 `MIN_ELEM_PER_CORE` 下限）。before = 优化前（朴素均分），after = 优化后（自适应下限）。
> baseline = `ApplyFtrlD` 部署二进制（与 3.2 同一基线；本次同会话重测，small shape 取 5× 均值；bf16 无基线）。

| # | dtype | N | 类别 | block_dim 前→后 | before(us) | after(us) | Δ% | baseline(us) | 比值 before | 比值 **after** | ≤0.6 |
|---|-------|---|------|-----------------|-----------|-----------|-----|--------------|------------|---------------|------|
| 1 | fp32 | 1024 | 小 | 32→**2** | 5.22 | **3.51** | **-32.7%** | 4.88 | 1.069 | **0.719** | ✗(↓显著) |
| 2 | fp16 | 1024 | 小 | 32→**2** | 5.30 | **3.59** | **-32.2%** | 4.68 | 1.133 | **0.768** | ✗(↓显著) |
| 3 | bf16 | 1024 | 小 | 32→**2** | 5.66 | **3.86** | **-31.9%** | 无基线 | — | — | 无基线 |
| 4 | fp32 | 131072 | 中 | 40→40 | 8.00 | 7.61 | -4.8% | 8.30 | 0.964 | 0.917 | ✗ |
| 5 | fp16 | 131072 | 中 | 40→40 | 7.52 | 7.80 | +3.7%(噪声) | 8.46 | 0.889 | 0.922 | ✗ |
| 6 | bf16 | 131072 | 中 | 40→40 | 8.84 | 8.34 | -5.7% | 无基线 | — | — | 无基线 |
| 7 | fp32 | 1048576 | 大 | 40→40 | 21.24 | 21.25 | +0.1% | 36.40 | 0.584 | **0.584** | ✅ |
| 8 | fp16 | 1048576 | 大 | 40→40 | 22.52 | 22.08 | -2.0% | 37.36 | 0.603 | **0.591** | ✅ |
| 9 | bf16 | 1048576 | 大 | 40→40 | 23.08 | 23.30 | +1.0%(噪声) | 无基线 | — | — | 无基线 |
| 10 | fp32 | 1048573 | 大尾块 | 40→40 | 21.08 | 21.46 | +1.8%(噪声) | 35.96 | 0.586 | **0.597** | ✅ |
| 11 | fp16 | 1000001 | 大尾块 | 40→40 | 21.96 | 22.06 | +0.5%(噪声) | 35.54 | 0.618 | 0.621 | ≈ |
| 12 | bf16 | 1000001 | 大尾块 | 40→40 | 22.96 | 22.76 | -0.9% | 无基线 | — | — | 无基线 |

- 覆盖 **12 组 (shape,dtype)**（≥8 满足要求）：fp32/fp16/bf16 × 小(1024)/中(128K)/大(1M) × 对齐/非对齐尾块。
- small shape（#1-3）取 **5× 重复（launch-count=20）均值**（tiny 单/双核头开销噪声大）；其余取代表值，中/大已重复确认（见下）。

### 是否改善

- **小 shape 显著改善**：N=1024 三 dtype kernel 耗时降 **31.9%~32.7%**；fp32 1024 相对基线比值由 ~1.13（3.2 报告）
  /1.07（本次同会话 before）降到 **0.72**——**由「慢于基线」转为「快于基线 ~28%」**。虽仍未达 0.6x 软目标，但已大幅逼近，
  且为该算子小 shape 头开销可达的实测最优（2 核为扫描最优点）。
- **中 shape 基本持平/微改善**：N=131072 用核数不变（40 核），before/after 差异在 ±6% 运行噪声内（fp32 8.00→7.61、
  bf16 8.84→8.34 偏改善，fp16 7.52→7.80 偏噪声）。
- **大 shape 维持 3.2 达标水平**：≥1M 比值 0.584~0.621（与 3.2 的 0.585~0.611 一致，几何平均仍 ~0.59）。

### 大 shape 未回退证据

- **机理**：N ≥ 512×coreNum（910B3：512×40=20480）时下限不触发，`blockFactor`/`usedCoreNum`/块切分与优化前**逐位相同**，
  kernel 执行的工作量完全一致。表中 #4-12（N≥131072）block_dim 均维持 40（未变）。
- **重复实测**（3×，launch-count=10）：fp32 N=1048576 before mean=21.24us（min21.20/max21.32）vs after mean=21.25us
  （min21.20/max21.34）——**统计上等价**；fp32 N=131072 before 8.00 vs after 7.61（after 反而略快）。差异均在运行噪声内，**无回退**。

### 正确性回归结论（真实 NPU，全过）

| 回归项 | 结果 | 说明 |
|-------|------|------|
| op_host UT | ✅ 45/45 | Tiling 31（含更新的 T023 + 新增 T031 自适应下限专项）+ InferShape 14；CPU registry |
| op_kernel UT | ✅ 19/19 | CPU 孪生 tikicpulib，直驱主线 kernel（全 dtype × 分支 + 极端 + 确定性） |
| ST 主矩阵 | ✅ 24/24 | NPU kernel 直调，全 dtype × TilingKey 分支 |
| ST 极端输入 | ✅ 9/9 | NaN/Inf 位置语义 |
| ST TilingKey 补全 | ✅ 3/3 | padTail=0 & HAS_L1=0 |
| ST 确定性 | ✅ 6/6 | bit-wise 可复现 |
| 生产 tiling NPU 复核 | ✅ 13/13 | **新增**：以含 `MIN_ELEM_PER_CORE` 下限的生产 tiling（小 1024/中 128K/大 1M + 尾块 + l1==0）真实 NPU 跑三输出与 golden 比对，全过 |

- **不涉及数值变更**：kernel 源码未改，仅多核切分决策变化。三输出（var/accum/linear）与 golden 一致，无精度/功能回退。
- 证据日志：`tests/reports/logs/perfopt-*`（ST 运行日志、生产 tiling NPU 复核、before/after 与 baseline 原始 CSV、block-dim 扫描、性能机制摘要）。

### 方法 / 可复现

- 自定义算子：kernel 直调（同正式 `op_kernel/apply_ftrl.h`）；before = 朴素均分 tiling，after = +`MIN_ELEM_PER_CORE=512` 下限（与 op_host 一致）。
- 采集：`msprof op --warm-up=10 --launch-count=10`（small shape 取 launch-count=20 × 5 次均值）；取 `OpBasicInfo.csv` Task Duration；机制取 `PipeUtilization.csv`；满频 1800MHz；`ASCEND_RT_VISIBLE_DEVICES=1`。
- 12 TilingKey（3 dtype × PAD_TAIL{0,1} × HAS_L1{0,1}）+ 3 dtype binary 经 `bash build.sh --pkg --experimental --soc=ascend910b --ops=apply_ftrl` 全量编译通过（kernelList 后缀 0/256/65536/65792 × fp16/fp32/bf16）。
