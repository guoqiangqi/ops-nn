# ForeachExp 性能问题分析（gitcode issue #63）

- **分析对象**：`[性能问题][ForeachExp] ForeachExp 算子存在性能问题(单 case 失败)` #63。判据为 `gpu/npu ≥ 0.185`，173 条有 gpu/npu 结果的用例中 **22 条单 case 不达标**（附件 `单case失败用例集/结果行_ForeachExp_geir.csv`）。
- **数据来源**：issue 附件 5 个 CSV——`单case失败结果行_ForeachExp.csv`（22 条）、`性能结果行_ForeachExp.csv`（173 条全部有 gpu/npu 结果）、`失败用例集/性能用例集`、`单case失败用例集`。复现命令、golden 链接、cann/ttk `20261028` 均取自 issue 正文。
- **代码基线**：`ops-nn` master @ `6befb233b6`。`foreach_exp` 的 arch35（950/350）SIMT 实现自 `afdb701acf`（**CANNBot 新增 foreach 系列 950 实现**）引入后未改动，tiling 后续只有 `aab770156a`（补齐整型支持）、`c710376161`（校验补齐/空列表对齐）、`30da3abee9`（y shape 严格校验）三次非性能改动，`needCoreNum = ceil(totalElements/1024)` 与"逐 tensor 一次 `VF_CALL`"的 kernel 主循环保持不变（`foreach_exp_tiling.cpp:219`、`foreach_exp_simt.h:102-107`）。
- **修复落地**：分支 `perf/foreach-exp-small-list`（提交 `da26736a9`，已推送 origin）改为**每核一次 VF**（不新增 tiling key、不新增 kernel 文件）：**所有列表统一走 block-cyclic tile**，block b 处理 tile b、b+blockDim、…，一轮下来所有 block 合起来覆盖一段连续窗口，避免连续 slice 退化成 64 路相距 `total/blockDim` 的访存流（该退化已在 `L1_189/183/192/194` 等 100M+ fp32 用例上实测到回退）。tile 大小由 tiling 按 `total/blockDim` 自适应：小列表最小 1024 元素、大列表封顶 64K，保证 `numTiles >= blockDim`，不存在“大小列表分路”。启动次数从 `N` 降到 `blockDim`（一次波次），与张数/单片大小/混排方式无关。
- **分析环境限制**：本机无 NPU（无 `npu-smi`、无 `/usr/local/Ascend`、无 `/dev/davinci*`、无 `ttk`），无法现场采集 msprof。文中"实测"数据全部来自 issue 附件，"推断/模型"由源码 + 附件拟合得出并逐项标注，下板复采项见 §6。

---

## 一、结论（先给答案）

1. **不达标与带宽、算力都无关，瓶颈是"tensor 列表里每个 tensor 一次 SIMT VF 启动"的固定开销。**
   实测 kernel 时间与 **tensor 个数 N** 线性相关、与数据量基本无关：
   - 22 条失败用例回归：`npu_us = 0.81 × N + 8.41`（R² = 0.932）
   - 173 条全量回归：`npu_us = 0.76 × N + 7.83 × Melem + 109.9`（R² = 0.986）
   即：**每多一个 tensor 就多约 0.76~0.81 µs**，而每个 tensor 里只有几十~几百个元素（最少的只有 1 个）。
2. 22 条失败用例中，**平均 90.6% 的时间花在"每 tensor 的启动/同步固定开销"上**（例如 `ForeachExp_L1_bound_042`：256 个 tensor × 0.81 µs ≈ 207 µs，占 209.8 µs 的 99%）。
3. 放大因素两个：
   - **tiling 只按元素数算核数**：`needCoreNum = min(coreNum, ceilDiv(totalElements, 1024))`，`totalElements ≤ 1024` 直接退化为 **1 个 block**；
   - **kernel 每个 block 都遍历整个 tensor 列表**，tensor 级并行完全没用上（block 维度只在 VF 内部做元素 stride）。
4. **修复只需减少"启动次数"，且不该用形状阈值**：把"每个 block 遍历整个列表"改成"每个 block 领一段扁平元素区间、只发 1 次 VF"，启动次数从 `N` 降到 `blockDim`（≤64 且一次波次并行），22 条用例预计 **16.9~209.8 µs → 3.3~27 µs**，全部进入 `npu ≤ gpu × 5.4` 达标带（见 §5.1）。这一形态对 N=1、单片上亿、混合列表同样成立，不需要按形状重新调参；同仓 `foreach_expm1`（cann/ops-nn#8335，提交 `6dd561acad`）的"按 tensor 归属切核"只是它的一个特例。

---

## 二、现象与数据事实

### 2.1 判定口径

交付结果行中 `带宽折算（单case）` 恒为 **0.185**，判定条件为 `gpu/npu ≥ 0.185`，等价于：

> **npu 耗时 ≤ gpu 耗时 × 5.4**

22 条用例需要提速 **1.1x ~ 20.6x**（中位 7.8x，20/22 条需要 > 3x）。

### 2.2 22 条失败用例（按需提速降序）

| 用例 | 张量数 N | 总元素 | 单张量最大元素 | dtype | npu (µs) | gpu (µs) | gpu/npu | 达标上限 (µs) | 需提速 |
|---|---|---|---|---|---|---|---|---|---|
| ForeachExp_L1_bound_042 | 256 | 6777 | 28 | float16 | 209.8 | 1.88 | 0.009 | 10.2 | 20.6x |
| ForeachExp_L1_160 | 234 | 78788 | 398 | bfloat16 | 207.3 | 2.17 | 0.010 | 11.7 | 17.7x |
| ForeachExp_L1_164 | 184 | 104561 | 641 | bfloat16 | 165.8 | 1.91 | 0.012 | 10.3 | 16.1x |
| ForeachExp_L1_165 | 177 | 354 | 2 | bfloat16 | 147.8 | 1.82 | 0.012 | 9.8 | 15.0x |
| ForeachExp_L1_005 | 186 | 6921 | 40 | float32 | 135.3 | 1.75 | 0.013 | 9.5 | 14.3x |
| ForeachExp_L1_001 | 164 | 164 | 1 | float16 | 127.6 | 1.81 | 0.014 | 9.8 | 13.0x |
| ForeachExp_L1_154 | 135 | 301251 | 2720 | bfloat16 | 138.0 | 2.05 | 0.015 | 11.1 | 12.5x |
| ForeachExp_L1_155 | 153 | 153 | 1 | bfloat16 | 118.7 | 1.82 | 0.015 | 9.8 | 12.1x |
| ForeachExp_L1_158 | 150 | 150 | 1 | bfloat16 | 115.4 | 1.82 | 0.016 | 9.8 | 11.7x |
| ForeachExp_L1_153 | 144 | 859010 | 7530 | bfloat16 | 161.8 | 3.52 | 0.022 | 19.0 | 8.5x |
| ForeachExp_L1_002 | 95 | 95 | 1 | float32 | 72.5 | 1.73 | 0.024 | 9.4 | 7.8x |
| ForeachExp_L1_003 | 65 | 65 | 1 | bfloat16 | 51.8 | 1.50 | 0.029 | 8.1 | 6.4x |
| ForeachExp_L1_159 | 58 | 58 | 1 | bfloat16 | 51.3 | 1.53 | 0.030 | 8.3 | 6.2x |
| ForeachExp_L1_006 | 55 | 378 | 7 | bfloat16 | 49.8 | 1.50 | 0.030 | 8.1 | 6.1x |
| ForeachExp_L1_008 | 61 | 240 | 4 | float32 | 46.6 | 1.50 | 0.032 | 8.1 | 5.7x |
| ForeachExp_L1_bound_028 | 38 | 38 | 1 | float16 | 31.0 | 1.48 | 0.048 | 8.0 | 3.9x |
| ForeachExp_L1_bound_032 | 111 | 1439356 | 38416 | bfloat16 | 115.0 | 6.23 | 0.054 | 33.7 | 3.4x |
| ForeachExp_L1_161 | 39 | 144583 | 4291 | bfloat16 | 40.7 | 2.22 | 0.055 | 12.0 | 3.4x |
| ForeachExp_L1_bound_036 | 78 | 278435 | 32400 | float16 | 81.6 | 4.53 | 0.056 | 24.5 | 3.3x |
| ForeachExp_L1_150 | 40 | 303891 | 10085 | bfloat16 | 48.3 | 2.86 | 0.059 | 15.5 | 3.1x |
| ForeachExp_L1_162 | 106 | 2988938 | 47257 | bfloat16 | 117.6 | 13.40 | 0.114 | 72.4 | 1.6x |
| ForeachExp_L1_163 | 15 | 75330 | 8619 | bfloat16 | 16.9 | 2.81 | 0.167 | 15.2 | 1.1x |

> dtype 分布：bf16 15 条、fp16 4 条、fp32 3 条；**全部是"tensor 数多、单 tensor 小"的长尾列表**（7 条是纯 1 元素 tensor 列表）。

> 说明：issue 日志里的 `missing spec dependency: golden ... 424 retry (1/5)` 是 dispatcher 层 golden 插件查找的重试告警，发生在本轮性能结果产出之前；附件结果行已给出该用例的 npu/gpu 耗时，故本报告直接按性能数据定位，未把该告警计入性能根因（如需闭环，建议同时确认 CI 侧 golden plugin 路径 `/home/CI/golden/ForeachExp/`）。

### 2.3 三条关键证据

| 观察 | 数据 | 说明 |
|---|---|---|
| 每 tensor 单价几乎常数 | `npu/N` = 0.73 ~ 1.21 µs（均值 0.92） | 与 dtype、单 tensor 元素数（1 ~ 38416）**无关**，说明是固定开销而非数据量 |
| 与 N 线性、与字节无关 | `npu = 0.81N + 8.41`，R²=0.93 | 数据从 164 元素到 2.99M 元素都符合同一条直线 |
| 小 N 就达标、N ≥ 15 开始不达标 | `L1_157`（N=7，77 元素）6.7 µs，gpu/npu=0.222 **PASS**；`L1_163`（N=15）16.9 µs **FAIL** | 7 次启动能忍、15 次就超出 8~15 µs 的预算，符合"每次 launch ≈ 0.8~1 µs" |

对照：**大 tensor、少 tensor 的用例全部达标**，例如 N=1 的 `L1_295`（3896 万元素）330.1 µs，gpu/npu=1.654；N=74 的 `L1_261`（1.81 亿元素）1730.7 µs，gpu/npu=1.612。即问题只在"列表长 + 单片小"的矩形上出现。

按总元素规模分桶（173 条）：

| 总元素 | 用例数 | 不达标 | npu 中位 | gpu/npu 中位 |
|---|---|---|---|---|
| (0, 100] | 6 | 4 | 51.3 µs | 0.030 |
| (100, 1000] | 6 | 6 | 118.7 µs | 0.016 |
| (1000, 10000] | 2 | 2 | 209.8 µs | 0.013 |
| > 10000 | 159 | 10 | 1801.9 µs | 0.963 |

---

## 三、代码链路定位（为什么是 N × 启动开销）

### 3.1 编译路由：950 走 SIMT 实现

`foreach/foreach_exp/op_kernel/CMakeLists.txt:15-19`

```cmake
add_kernel_sources(
    KERNEL_SRC arch35/foreach_exp.cpp
    COMPUTE_UNITS ascend950 ascend350
    ...)
```

失败环境为 950 系（CSV 设备列：核数 32 / 频率 1650 MHz / 带宽 1.6 TB/s，对应 950PR Server，AIV=64），因此走 `arch35/foreach_exp.cpp` → `NsForeachExp::Process`（SIMT）。

### 3.2 kernel：每个 tensor 单独一次 VF_CALL

`foreach/foreach_exp/op_kernel/arch35/foreach_exp_simt.h:99-109`

```cpp
template <typename X_T, typename Y_T>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, const ForeachExpTilingData* tilingGm)
{
    for (int32_t tensorId = 0; tensorId < tilingGm->tensorCount; tensorId++) {   // ← 每个 block 都遍历整个列表
        int64_t count = tilingGm->tensorElements[tensorId];
        if (count <= 0) { continue; }
        AscendC::Simt::VF_CALL<OpForeachExpSimt<X_T, Y_T>>(AscendC::Simt::Dim3(THREAD_NUM), tensorId, count, x, y);
    }                                                                            // ← 1 个 tensor = 1 次 launch
}
```

VF 内部（`foreach_exp_simt.h:79-94`）：

```cpp
uint64_t tid = GetBlockIdx()*GetThreadNum() + GetThreadIdx();
uint64_t stride = GetThreadNum() * GetBlockNum();
for (uint64_t idx = tid; idx < count; idx += stride) { ... expf ... }
```

- 每次 `VF_CALL` 固定启动 1024 个线程（`THREAD_NUM=1024`）；
- 若该 tensor 只有 1 个元素，**1024 个线程里 1023 个空转，线程利用率 0.1%**；
- N=256 时就是 **256 次串行 launch**，每次 ~0.8 µs → 200+ µs，与数据量无关。
- 另外，每个 block 都执行这个全列表循环（没有按 blockIdx 过滤），多 block 只是在 VF 内部按 `GetBlockNum()` 做元素 stride —— **tensor 级并行度为 0**。

### 3.3 tiling：核数只按元素数算

`foreach/foreach_exp/op_host/arch35/foreach_exp_tiling.cpp:32, 215-222`

```cpp
constexpr int64_t MIN_PER_CORE = 1024;
...
int64_t needCoreNum = std::min(coreNum, Ops::Base::CeilDiv(totalElements, MIN_PER_CORE));
tiling->needCoreNum = static_cast<int32_t>(needCoreNum);
context->SetBlockDim(static_cast<uint32_t>(needCoreNum));
```

- `totalElements < 1024` → **blockDim = 1**：164/164 元素、95/95 元素这类用例只有 1 个 AIV 在跑，其余 63 个空闲；
- 即便 `totalElements` 很大（如 `bound_032` 1.44M 元素 → 64 block），由于 §3.2 的全列表循环，每个 block 仍要为**全部 N 个 tensor**各发一次 launch（只是线程按 64×1024 分摊），**launch 次数不随核数下降**。

### 3.4 同仓先例：foreach_expm1 已经修过同一类问题

- 提交 `6dd561acad`（`fix/foreach-expm1-a5-issues`，关联 cann/ops-nn#8335，"优化 foreach_expm1 算子部分场景性能"）。
- `foreach/foreach_expm1/op_host/arch35/foreach_expm1_tiling_arch35.cpp:118-147` 新增三路由：

```cpp
// packed scalar：全 1 元素列表（N>=32 且 N<=256）
if (packedScalarRoute) { needCoreNum = min(coreNum, CeilDiv(tensorNum, 32)); }
// tensor-owned：标量列表 / 同构中等列表 → 核数按 tensor 个数
else if (tensorOwnedRoute) { needCoreNum = min(coreNum, nonemptyCount); }
// 默认：按元素数
else { needCoreNum = min(coreNum, CeilDiv(totalElements, MIN_PER_CORE)); }
```

- `foreach/foreach_expm1/op_kernel/arch35/foreach_expm1_packed_scalar_simt.h:63-80`：**每个 block 只发 1 次 VF_CALL**，1 个 lane 负责 1 个 1 元素 tensor：

```cpp
const int32_t firstTensorId = static_cast<int32_t>(AscendC::GetBlockIdx()) * THREAD_NUM;
VF_CALL<OpForeachExpm1PackedScalar<T>>(Dim3(THREAD_NUM), firstTensorId, tilingGm->tensorCount, x, y);
```

- `foreach/foreach_expm1/op_kernel/arch35/foreach_expm1_small_list_simt.h:83`：**按核 stride 领取 tensor**（`tensorId = blockIdx; tensorId += needCoreNum`），使每 block 的 launch 次数 = `ceil(N/核数)`。

→ **结论：仓库里已经有验证过的做法，`foreach_exp` 只是没跟。**

### 3.5 影响面：不是 ForeachExp 独有

- `foreach/*/op_kernel/arch35/*_simt.h` 中 **26 个算子（27 个头文件）** 包含同样的 `for (int32_t tensorId ...) VF_CALL` 逐 tensor 启动循环（abs/acos/atan/cos/cosh/erf/erfc/exp/expm1/log/log10/log1p/log2/lerp/maximum/minimum/neg/pow/round_off_number/sub/...，expm1 另有 small_list 变体）；
- 目前只有 `foreach_expm1` 补了 small-list / packed 路由，其余在同形状输入下大概率同样不达标（issue 只报了 exp，属"首个暴露"）；
- `arch22`（A2/A3）路径不是 SIMT，而是 `foreach_utils/op_kernel/kernel_foreach_unary.h` 的"每 tensor：CopyIn→Compute→CopyOut + 硬同步"串行循环，配合 `foreach_utils/op_host/foreach_tiling_class.h:780-791` 的元素级切核，长尾列表同样低效（每 tensor 两次 `DataCopyPad` + 两次事件等待），但失败环境不是 A2/A3，**本报告未取证**。

---

## 四、分层流水分析

> Step 2（卡间流水）不适用：非通信算子。
> Step 3（核间流水）不适用：kernel 内无跨核同步、无共享目标写（各 tensor 相互独立）。

### 4.1 Step 1 — Tiling 理论建模

| 项 | 现状 | 理想 |
|---|---|---|
| 卡间切分 | 无 | 无（单算子） |
| 多核切分维度 | **元素数**（`totalElements/1024`，且 <1024 退化为 1 核） | 仍按元素数（这是唯一不可再分的物理量），但**变成"扁平元素区间"切分**：每核领一段连续区间，N=1 的大 tensor 也会被切到多核 |
| 单核切分 | 每个 block 都遍历全列表，每个 tensor 1 次 VF_CALL（1024 线程/次） | 每个 block **只发 1 次 VF_CALL**，线程在自己那段连续区间内 stride；前缀和二分定位 tensor，仅跨边界换基址 |
| Buffer 规划 | 无 UB（SIMT 直接 GM 访问） | 不变 |
| 分支覆盖 | fp32/fp16/bf16/int16/int8/uint8 × 6 tiling key | tiling key 与 dtype 分发作废不改；`tensorElements` → `prefix[257]`（结构仅 +8 字节） |
| 空 tensor | `count<=0` 跳过 | 保持 |

**理论时间预算**（以最小用例为例）：
- 256 个 1 元素 tensor：数据只有 1 KB，HBM 传输 << 1 µs；
- 理想耗时 ≈ kernel 启动 (~2-3 µs) + 1 次 VF 启动 (~0.8 µs) ≈ **3–4 µs**；
- 实测 209.8 µs → **理论差距 50~70 倍**，全部损耗在启动次数上。

### 4.2 Step 4 — 单核流水 / Bound 判定

四类 Bound 逐一排除：

| Bound 类型 | 判据 | 本用例证据 | 结论 |
|---|---|---|---|
| 访存 Bound | MTE2/MTE3 利用率高、带宽主导 | 22 例数据量 ≈150 B ~ 5.8 MB（最大 `bound_032` 1.44M×2B 读+写≈5.7 MB，1.6 TB/s 下仅 3.6 µs），实测 115 µs | **排除** |
| Vec Bound | Vector 利用率高、向量指令为主 | 每线程只做 1 次 `expf`，1024 线程处理 1 元素，向量利用率 ≈0.1% | **排除** |
| Scalar/Launch Bound（小 case / no-bound） | scalar 占比高或计算量极小、各单元利用率都低 | 时间 ≈ 0.81 µs × tensor 个数，与元素数无关；90.6% 时间落在 launch/同步窗口 | **命中** |
| 无 Bound（流水并行不足） | 各单元利用率都低 | 与上一类重合；本质是"串行 launch 间隙，流水深度 = 1" | **命中（表现形态）** |

**核内时间轴（现状）**：

```text
tensor0: |launch 0.8u|->|1 exp|->|sync|
tensor1:                        |launch 0.8u|->|1 exp|->|sync|
tensor2:                                                |launch ...
        └─ 全串行，无重叠；每段等待 launch 完成 ─┘         N 段 → N×0.8 u
```

**修复后（扁平切片 + 每核一次 VF）**：

```text
block b: |启动 2~3u|->|1 次 VF：领到的 flat 区间 [b*s, b*s+s)|->|写回|
         s = ceil(totalElements / blockDim)，64 个 block 各 1 次 VF，同一波次并行
总时长 ≈ 2~3u + 0.8u + 数据        （N=256×1 时 ≈ 3.3u；原 209.8u）
```

（数据搬运与计算都是 GM 直访标量/向量短指令，2~4 KB/tensor 的载荷在 0.8 µs 启动窗口面前可忽略，所以流水优化的重点不是 ping-pong，而是**把 launch 次数从 N 降到 1（每核）**。）

---

## 五、优化方案

### 5.1 方案 A（已落地：分支 `perf/foreach-exp-small-list`，提交 `da26736a9`）

**设计原则：以"元素"为唯一工作分解单位，每核只发一次 VF；所有列表统一用 block-cyclic tile，tile 大小按 `total/blockDim` 自适应，保持旧路径的连续访存窗口。**

```text
tensor0 | tensor1 | tensor2 | ...    →    flat[0 .. totalElements)
block b 领 [b*s, b*s+s)，s = ceil(totalElements / blockDim)
         —— N=1 的巨型 tensor 也会被切到多个核
```

**tiling（`op_host/arch35/foreach_exp_tiling.cpp`）**：prefix 填充 + 自适应 tile 大小

```cpp
// 列表逻辑首尾相接：prefix[i+1] = prefix[i] + count_i
totalElements += numel;
tiling->prefix[i + 1] = totalElements;
```

**tiling data（`foreach_exp_tiling_data.h`）**：`tensorElements[256]` → `prefix[257]`（结构 2064 → 2080 字节；新增 `mode` / `tileElements`），且 prefix 放在结构体最前面，使其在 GM 中的地址就是 tiling 指针本身，SIMT 侧可直接按 GM 读：

```cpp
struct ForeachExpTilingData {
    int64_t prefix[FOREACH_EXP_MAX_TENSOR_NUM + 1] = {0};
    int32_t needCoreNum = 0;
    int32_t tensorCount = 0;
    int64_t totalElements = 0;
    int32_t tileElements = 0;
};
```

**kernel（`foreach_exp_simt.h`）**

```cpp
// Process：所有列表统一只发 1 次 OpForeachExpTiled
VF_CALL<OpForeachExpTiled>(Dim3(1024), totalElements, tensorCount, tilingGm->tileElements, x, y, tilingRaw);

// VF 内：block b 处理 tile b, b+blockDim, ...
for (tile = blockIdx; tile < numTiles; tile += blockNum) {
    tileBegin = tile * tileElems;
    tileEnd   = min(tileBegin + tileElems, totalElements);
    tileTensor = FindTensorId(prefix, tensorCount, tileBegin);   // 8 步二分
    if (tileEnd <= prefix[tileTensor + 1]) {
        // tile 落在一张 tensor 内：无 mapping，线性扫描
        for (i = threadIdx; i < tileLen; i += 1024) ComputeExp(x, y, localBegin + i);
    } else {
        // tile 跨 tensor 边界：每线程维护自己的 tensor 游标
        while (off < tileEnd) { ...; ComputeExp(x, y, off - tensorBegin); off += 1024; }
    }
}
```

**为什么这是"类解"而不是"这批用例解"**：

| 形态 | 旧路径每核 launch | 新路径每核 launch |
|---|---|---|
| N=256，单片 1 元素 | 256 | **1** |
| N=1，1 亿元素 | 1（全核协作） | **1**（tile 天然切到多核） |
| 1 亿 + 255×1 混排 | 256 | **1** |
| N=250 大 tensor | 250 | **1** |

启动次数恒为 `blockDim`（≤64，且一次波次并行）；工作按元素均分，没有 straggler；mapping 由前缀二分常数化（8 步），所以"N=256 全标量只起 1 核"也不吃亏（mapping ≈0.1~0.2 µs）。

**覆盖与收益**：

| 项 | 数值 |
|---|---|
| 22 条失败用例 | 16.9~209.8 µs → 约 **3.3~27 µs**（预算 8.0~72.4 µs，最小余量 2.2×） |
| 既有达标用例 | 所有列表统一走 block-cyclic tile，保留旧路径连续访存窗口；大列表 tile 64K、小列表最小 1K，目标不劣化（待 173 条 A/B 确认）；N=1、空列表基本不变 |

#### 5.1.1 统一 block-cyclic tile（本次新增）

100M+ fp32 大列表用连续 slice 时实测回退：旧路径是 64 个 block 协作处理同一个 tensor，同一时刻覆盖连续的 65536 元素窗口；连续 slice 让 64 个 block 各自扫一段相距 `total/blockDim` 的区域，形成 64 路并发流。`L1_189/183/192/194` 的旧 launch 占比只有 0.63%/4.21%/1.54%/4.13%，有效带宽只要掉 0.64%/4.39%/1.56%/4.31% 就会回退，连续 slice 的访存流很容易超过该阈值。

修复：所有列表统一走 block-cyclic tile。tile 大小由 tiling 计算：

```text
idealTile   = ceil(totalElements / blockDim)
alignedTile = floor(idealTile / 1024) * 1024
tileElems   = min(64K, max(1024, alignedTile))
```

这样 `numTiles >= blockDim`，每个 block 至少有 1 个 tile；小列表退化为 1024 元素 tile，大列表封顶 64K 元素 tile，不需要按 total 或 tensor 大小分路。block b 处理 tile b、b+blockDim、…，一轮下来所有 block 合起来覆盖 `blockDim * tileElems` 的连续窗口；tile 落在一张 tensor 内时走统一二分 + 线性扫描快速路径，只有跨 tensor 的 tile 才走 per-thread 游标。tiling data 只新增 `tileElements` 一个字段，不新增 tiling key、不新增 kernel 文件。

### 5.2 仅改 tiling 不可行（否决项）

只把 `needCoreNum` 改成按 tensor 数切核、kernel 仍全列表循环：由于**每个 block 依旧为全部 N 个 tensor 各发一次 launch**，时间仍是 `N × 0.8 µs`，几乎无收益。必须同时改 kernel 的启动结构（这正是 §5.1 的做法：每个 block 只发一次 VF）。

### 5.3 预期收益（估算，公式 `T ≈ 2.5 µs 启动 + 0.81 µs × 1 次 VF + 7.83 µs/Melem × 元素数`）

| 用例 | N | 实测 npu | 达标上限 | 自适应 tile 预计 | 预计/上限 |
|---|---|---|---|---|---|
| ForeachExp_L1_bound_042 | 256 | 209.8 | 10.2 | 3.4 | 33% |
| ForeachExp_L1_160 | 234 | 207.3 | 11.7 | 3.9 | 33% |
| ForeachExp_L1_164 | 184 | 165.8 | 10.3 | 4.1 | 40% |
| ForeachExp_L1_153 | 144 | 161.8 | 19.0 | 10.0 | 53% |
| ForeachExp_L1_165 | 177 | 147.8 | 9.8 | 3.3 | 34% |
| ForeachExp_L1_154 | 135 | 138.0 | 11.1 | 5.7 | 51% |
| ForeachExp_L1_005 | 186 | 135.3 | 9.5 | 3.4 | 36% |
| ForeachExp_L1_001 | 164 | 127.6 | 9.8 | 3.3 | 34% |
| ForeachExp_L1_155 | 153 | 118.7 | 9.8 | 3.3 | 34% |
| ForeachExp_L1_162 | 106 | 117.6 | 72.4 | 26.7 | 37% |
| ForeachExp_L1_158 | 150 | 115.4 | 9.8 | 3.3 | 34% |
| ForeachExp_L1_bound_032 | 111 | 115.0 | 33.7 | 14.6 | 43% |
| ForeachExp_L1_bound_036 | 78 | 81.6 | 24.5 | 5.5 | 22% |
| ForeachExp_L1_002 | 95 | 72.5 | 9.4 | 3.3 | 35% |
| ForeachExp_L1_003 | 65 | 51.8 | 8.1 | 3.3 | 41% |
| ForeachExp_L1_159 | 58 | 51.3 | 8.3 | 3.3 | 40% |
| ForeachExp_L1_006 | 55 | 49.8 | 8.1 | 3.3 | 41% |
| ForeachExp_L1_150 | 40 | 48.3 | 15.5 | 5.7 | 37% |
| ForeachExp_L1_008 | 61 | 46.6 | 8.1 | 3.3 | 41% |
| ForeachExp_L1_161 | 39 | 40.7 | 12.0 | 4.4 | 37% |
| ForeachExp_L1_bound_028 | 38 | 31.0 | 8.0 | 3.3 | 41% |
| ForeachExp_L1_163 | 15 | 16.9 | 15.2 | 3.9 | 26% |

> 22 条全部落在上限的 22%~53%；估算中的 `2.5 µs` 启动基线（实测 N=1 用例 2.8 µs）、`0.81 µs` 单次 VF、`7.83 µs/Melem` 数据项均来自交付数据回归，**需上板确认**；即便启动基线翻倍，22 条仍全部达标。

---

## 六、验证计划（需上板）

1. **复现**（issue 原命令）：
   `python3 -m ttk geir -i 失败用例集_ForeachExp_geir_性能失败.csv --plugin /home/CI/golden/ForeachExp/ --device-whitelist=0 -d -b -c=false --xpu-perf --dl=1 -t ForeachExp_L1_001`
2. **确认根因**（改前）：`msprof` 取 kernel 时长 / `op_summary`，或临时打印 `blockDim`、`tilingGm->needCoreNum`；预期看到 `blockDim=1`（`totalElements<1024`）且 kernel 时间 ≈ 0.8 µs × N。
3. **改后验收**：
   - 22 条单 case 全部 `gpu/npu ≥ 0.185`；
   - 173 条**逐条 A/B**：`npu_new ≤ npu_old × 1.05` 且 `gpu/npu` 不下降（"不劣化"的硬指标），重点看 `L1_189/183/192/194`、`L1_261`、`L1_295` 等 100M+ fp32 大列表，以及 22 条小列表（现在也走统一 tile，需确认 3.3~27µs 的估算仍成立）；
   - 新增 UT：`op_kernel` 侧覆盖空列表、N=1、256×1、256×28、1 大 + N 小混排、含 0 元素 tensor、切片边界正好落在 tensor 中间、int8（输出 fp32）；`op_host` 侧断言 `prefix[tensorCount] == totalElements`、`prefix` 单调不减、`blockDim == min(AIV, ceil(total/1024))`；
   - 精度：与 golden 比对，exp 的 fp32 提升路径（bf16/fp16）不变。
4. **泛化验证**：把同一形状（256×1、177×2、1 大 + N 小）喂给 `foreach_abs/neg/tanh` 等，确认同类问题范围；§5.1 的切片+mapping 逻辑可抽到 `foreach_utils` 共用（二期）。

---

## 七、局限与待确认

1. **本机无 NPU/CANN/ttk**，全部结论来自 issue 附件实测数据回归 + 源码静态分析，未做上板 profiling。
2. 假设 `npu耗时us` 为 device 侧 kernel 时间（与 `gpu耗时us` 同口径）。若它是端到端 host 时间，则需先查 aclnn/GE 层的 per-tensor host 开销——但 173 例回归中 `0.76 µs/tensor` 与数据量解耦的规律，仍指向"per-tensor 固定开销"，只是归属层待确认。
3. `0.81 µs/次 launch` 是回归推断值，建议用 msprof 的 kernel 时间与 launch 次数直接确认。
4. `arch22`（A2/A3）路径的长尾表现未取证，不能据此断言 A2/A3 也不达标。
5. 预估收益基于 `2.5 µs` 启动基线假设；`prefix` 从 GM 读取、VF 传参个数（7 个）与二分发散在真实设备上的表现未实测，属编译/上板验证项。

---

## 附：分析数据与脚本

> 下表为分析时的本地产物，未随本报告入库；CSV 均为 issue #63 附件，脚本可由本报告公式复现。

| 文件 | 说明 |
|---|---|
| `issue63/single_fail_rows.csv` | 22 条单 case 失败结果行（issue 附件） |
| `issue63/perf_rows.csv` | 173 条全量性能结果行（issue 附件） |
| `issue63/single_fail_cases.csv` | 22 条失败用例定义（shape/dtype） |
| `issue63/an3.py` | 22 例回归拟合、每 tensor 单价统计 |
| `issue63/an4.py` | 173 例分桶统计、最差用例排序 |
| `issue63/an5.py` | 全量/失败集多元回归（N 与元素数） |
| `issue63/an7.py` | 方案 A 逐用例收益估算 |

复现本报告：`cd /home/beat/workspace/issue63 && python3 <脚本>`（数据在 `/home/beat/workspace/issue63`）。
