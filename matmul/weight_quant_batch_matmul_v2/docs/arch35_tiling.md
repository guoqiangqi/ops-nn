# arch35 Tiling 详细介绍

> 本文档详细介绍了 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上的 Tiling（切分）机制，包括分发流程、Tiling 层级、五种 Tiling 模板、TilingKey/TilingData 结构、内存层级与流水线、以及 ND/NZ/MX 三种格式的差异。
>
> 相关源码位置：
> - 内核侧（Kernel）：`op_kernel/arch35/`
> - Host 侧 Tiling：`op_host/op_tiling/arch35/`
> - 公共 Tiling 基础设施：`op_host/op_tiling/`、`op_kernel/`

---

## 1. 概述

### 1.1 arch35 是什么

arch35 对应 `NpuArch::DAV_3510` 硬件架构（产品上对应 Ascend 950PR / Ascend 950DT，工程内亦称 V100）。它在 `WeightQuantBatchMatmulV2` 算子中的判定方式是：

```cpp
auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510) { ... }
```

注意：**判定走的是 `NpuArch` 而不是 `SocVersion::ASCEND950`**。arch35 还存在一个能力分支——是否支持 `Intrinsic_mmad` 中的 `s8s4`（int8×int4 立方体乘加），这决定了走哪条 Tiling 注册表（详见 §3.2）。

### 1.2 arch35 的两条计算路径

| 路径 | 触发条件 | 算法大类 | 反量化方式 |
|---|---|---|---|
| **基础 DAV_3510** | `DAV_3510` 且 **不支持** s8s4 mmad | `VECTOR_ANTIQUANT` | 矢量核（AIV）在 UB 内做反量化（cast + scale + offset） |
| **DAV_3510 + s8s4** | `DAV_3510` 且支持 s8s4 mmad | `FIXPIPE_ANTIQUANT` | FixPipe 硬件反量化（`SetQuantScalar/Vector`） |

### 1.3 计算公式回顾

```
y = x @ ANTIQUANT(weight) + bias
ANTIQUANT(weight) = (weight + antiquantOffset) * antiquantScale
```

- `x`：FP16 / BF16，ND 格式
- `weight`：INT8 / INT4 / FP4 / FP8 / HiFloat8 / INT32，ND 或 FRACTAL_NZ 格式
- `antiquantScale`：FP16 / BF16 / UINT64 / INT64 / FP8_E8M0（MX 场景）
- 反量化类型（`antiQuantType`）：`PER_TENSOR` / `PER_CHANNEL` / `PER_GROUP` / `MX`

arch35 的 Tiling 本质上就是：**如何在「矢量核反量化 weight → 立方体核做矩阵乘」这条 VCV（Vector-Cube-Vector）流水线上，把 (M, N, K) 问题切成能在 L1/UB/寄存器里放下的块，并把它均衡地分到多个核上。**

---

## 2. 硬件与内存层级背景

arch35（V100）的关键硬件参数（定义于 `tool_arch35.h`、`reg_base_tiling.cpp` 等）：

| 参数 | 值 | 说明 |
|---|---|---|
| `L1_SIZE` | 512 KB | 每核 L1（TSCM），放 A、B（反量化后的 F16）、bias（`tool_arch35.h`） |
| `L0A_SIZE_V100` / `L0B_SIZE_V100` | 64 KB | L0A / L0B（`PlatformParam.l0bSize` 直接复用 `L0A_SIZE_V100`，二者等值） |
| `L0C_SIZE_V100` | 256 KB | L0C，累加器；`L0C_SIZE_256K` |
| `UB_SIZE_V100` | 248 KB | UB（框架实际暴露约 240 KB），矢量核专用 |
| `BLOCK_CUBE` | 16 | NZ 格式的 C0（FP16/BF16/INT8），定义于公共头 |
| `BLOCK_CUBE_INT4` | 8 | 4-bit 类型的 C0（= `BLOCK_CUBE >> 1`），定义于 `reg_base_common.h:442`，**非** `tool_arch35.h` |
| `C0_SIZE_B8` | 32 | int8 立方体路径（S8S4/KCG）的 C0，定义于 `tool_arch35.h:51`；用于 `vec_compute.h` 中 `IsSameType<xType,int8_t>` 分支 |
| `VECTOR_REG_WIDTH` | 256 B | 矢量寄存器宽度；`VEC_MAX_ELEM_B16 = 128` |
| `BLOCK_NUM` / `BLK_NUM_V100` | 32 | 假设的立方体核数（用于表生成） |
| `FREQUENCY_v100` | 1.6 GHz | 运行期 `PlatformParam` 建模值（`reg_base_tiling.cpp`/`adaptive_split_tiling.cpp`）。注意 `basic_block_table.h:59` 另定义 `FREQUENCY_v100 = 0.0016` 供编译期表生成（`CalcMinMte2Bw` 内含 `*0.001` 缩放），二者数值一致仅量纲不同 |
| `HBM_BW_V100` | 1.6 TB/s | HBM 带宽建模值 |
| `L2_BW_V100` | 5.4 TB/s | L2 带宽建模值 |
| `CACHE_LINE_V100` | 256 B | Cache line |
| `MIN_CACHE_LINE_V100` | 128 B | 最小 cache line |
| `MX_GROUPSIZE` | 32 | Microscaling 的固定 group size |

**核类型**：arch35 上一个"立方体核"通常是 `MIX_AIC_1_2`，即 1 个 AIC（立方体）+ 2 个 AIV（矢量）子核（`SUB_BLOCK_NUM = 2`）。立方体负责 MMAD，矢量负责反量化与（可选的）输出量化。

**跨核同步标志**（`tool_arch35.h`）：

```cpp
constexpr uint64_t SYNC_AIV_AIC_FLAG          = 8;  // AIV MTE3 -> AIC MTE1（weight tile 就绪）
constexpr uint64_t SYNC_AIC_AIV_FLAG          = 9;  // AIC MTE1 -> AIV MTE3（weight tile 消费完）
constexpr uint64_t SYNC_AIC_FIX_AIV_VF_FLAG   = 3;  // AIC FIX -> AIV V（int32 C 所有权移交矢量）
constexpr uint64_t SYNC_AIV_MTE3_AIC_FIX_FLAG = 4;  // AIV MTE3 -> AIC FIX（上一块 C 已消费）
constexpr uint64_t SYNC_MODE4                 = 4;  // 同步模式
constexpr uint64_t FLAG_ID_MAX                = 16; // ping/pong 偏移基准
```

---

## 3. Tiling 分发机制

### 3.1 整体分发流程

框架入口在 `weight_quant_batch_matmul_v2_tiling_registry.cpp`：

```
框架 → IMPL_OP_OPTILING(WeightQuantBatchMatmulV2).Tiling = WeightQuantBatchMatmulV2TilingFunc
                                                                          │
                    ┌─────────────────────────────────────────────────────┘
                    ▼
  WeightQuantBatchMatmulV2TilingFunc(context)
  1. 读取 socVersion 与 supportMmadS8S4（来自 compileInfo 或实时查询）
  2. 分支：
     ┌─ socVersion == ASCEND310P
     │     → TilingRegistry.DoTilingImpl(context, {WEIGHT_NZ_PRIORITY})
     │
     ├─ supportMmadS8S4 == true（含 DAV_3510+s8s4）
     │     → WeightQuantBatchMatmulV2Checker4MmadS8S4.Check()
     │     → TilingRegistry.DoTilingImpl(context, {ITERBATCH_PRIORITY, ASW_PRIORITY})
     │
     └─ supportMmadS8S4 == false → ArchNotSupportMmadS8S4(context, socVersion)
           ├─ CheckPara()（仅 DAV_3510 会额外跑 CheckTempLimit）
           ├─ GetCurNpuArch() == DAV_3510   ◄── arch35 基础路径
           │     → TilingRegistryArch.DoTilingImpl(context)
           ├─ socVersion ∈ {ASCEND910B, ASCEND910_93}
           │     → TilingRegistry.DoTilingImpl(context)（全部通用模板）
           └─ 其它
                 → TilingRegistry.DoTilingImpl(context, {ADAPTIVE_SPLIT, ANTI_REG})
```

### 3.2 两张注册表

arch35 的模板分别注册到两张表：

| 注册表 | 宏 | 适用 | arch35 模板 |
|---|---|---|---|
| `TilingRegistryArch` | `REGISTER_TILING_TEMPLATE_WITH_ARCH(..., DAV_3510, prio)` | 仅 DAV_3510（基础路径，无 s8s4） | RegBase、AdaptiveSplit、BackwardCompatible |
| `TilingRegistry` | `REGISTER_TILING_TEMPLATE(...)` | 通用（含 DAV_3510+s8s4） | ASW、IterBatch |

> 这种拆分是刻意的：RegBase/AS 依赖 `Intrinsic_data_move_l12bt bf16`（L1→BT 的 BF16 搬移），只在基础 DAV_3510 上跑；ASW/IterBatch 依赖 s8s4 mmad + FixPipe 反量化，走 s8s4 路径。

### 3.3 优先级与能力探测（IsCapable）

注册表内按 **优先级从高到低** 依次调用每个模板的 `IsCapable()`，第一个返回 `true` 的胜出：

| 优先级 | 模板 | 算法/子算法 | 适用场景（IsCapable 要点） |
|---|---|---|---|
| 10 | **ASW**（Adaptive Sliding Window） | `FIXPIPE_ANTIQUANT` / `ASW` | FixPipe 反量化路径；滑动窗口遍历 (M,N) 基本块 |
| 9 | **IterBatch**（继承 ASW） | `FIXPIPE_ANTIQUANT` / `ITERATE_BATCH[_NO_BATCH_OUT]` | 批量场景，能用 `IterateBatch` 折叠多 batch |
| 8 | **RegBase**（Anti-Reg SCSC） | `VECTOR_ANTIQUANT` / `ANTI_REG_SCSC` | DAV_3510 专属；拒绝 `ASCEND910_55`；NZ 要求 `c0Size==16`；仅 `PER_GROUP`；weight ∈ {INT4, FP4, INT8}；`cDtype ≠ INT8`；拒绝 `antiQuantScaleDtype==UINT64` |
| 7 | **Adaptive Split**（N-first） | `VECTOR_ANTIQUANT` / `N_FIRST_TAIL_RESPLIT` 或 `N_FIRST_BASIC_BLOCK` | DAV_3510 专属；拒绝 `antiQuantScaleDtype==UINT64`；INT4+NZ 且 transA/transB 拒绝；NZ weight `c0Size != 16` 拒绝；PER_GROUP 仅支持 INT4+NZ 且 groupSize ∈ {32,64,128,256} |
| 11 | **BackwardCompatible** | `CUSTOM_BACKWARD_COMPATIBLE` | DAV_3510 旧算子兼容；仅 A16W8 NZ（`c0Size==32`）；详见 §4.8 |

> `WeightQuantBatchMatmulV2BasicBlockTiling`（基本块求解器）**不是注册模板**，而是 RegBase 内部调用的库代码（见 §4.5）。

每个模板继承公共基类 `WeightQuantBatchMatmulV2Tiling`，复用其 `GetPlatformInfo()`、`GetShapeAttrsInfo()`、`SetCommonTilingKeyElement()`、`CheckPara()`、`CheckTempLimit()`、`CheckDav3510NzSupported()` 等公共逻辑。

### 3.4 公共校验中的 arch35 分支

`weight_quant_batch_matmul_v2_tiling.cpp` 中的 arch35 专属校验：

- **`CheckShapeDims`**：对非 DAV_3510 平台始终要求 K/N ≤ 65535；对 DAV_3510 **除 INT8+NZ 外**放宽该限制（即 INT8+NZ 仍受 65535 约束，其余 dtype/组合可超）。M 上限对 DAV_3510 完全跳过（非 DAV_3510 仍受 `transA ? 65535 : INT32_MAX` 约束）。代码原文：`(npuArch != DAV_3510 || (bDtype==INT8 && bFormat==NZ)) && (kSize>65535 || nSize>65535)` 报错。
- **`CheckBiasDtype`**：DAV_3510 + BF16 x + INT8 NZ weight → bias 必须 FP32；DAV_3510 + BF16 x + FP4/FP8/HiFloat8 weight → bias 必须与 x 同 dtype（BF16）；DAV_3510 + BF16 x + 其它（INT4/INT8-ND 等）→ bias 可 FP32 或 BF16。FP16 x → bias 必须 FP16。
- **`CheckNzSupportedScenarios`**：DAV_3510 走 `CheckDav3510NzSupported` 白名单——禁止 transA、INT8 输出（C8）、PER_TENSOR；INT8 PER_CHANNEL NZ **允许 transB**；INT8 PER_GROUP NZ 禁止 transB；INT4/INT32 PER_GROUP/PER_CHANNEL NZ 禁止 transB；FP4 MX/PER_GROUP NZ 禁止 transB。
- **`CheckTempLimit`**（仅 DAV_3510 调用）：先经 `CheckCoreNum` 要求 `aivNum == 2·aicNum`（核比 1:2，`CORE_RATIO=2`）；禁止 transA、禁止 INT8 输出；A16F8（FP8_E4M3FN/HiFloat8，非 INT8）仅支持 PER_CHANNEL，或 `PER_TENSOR && nSize==1`；A16F4（FP4/FLOAT）仅支持 MX/PER_GROUP（禁 PER_TENSOR/PER_CHANNEL）；A16FP4 PER_GROUP 的 groupSize 必须 ∈ {32,64,128,256}（`GROUP_SIZE_LIST`）。

---

## 4. Tiling 层级与五种模板

### 4.1 三级 Tiling 层级（通用骨架）

所有 arch35 模板都遵循三级切分：

```
Level 1  核间切分（Core Grid）：cubeNumBlocksM × cubeNumBlocksN
          └─ 每个 AIC 核拿到一条 M 带状区 + 一组 N 块
Level 2  L1 切分（Basic Block）：baseM × baseN × baseK
          └─ stepKa/stepKb 控制 K 方向在 L1 内的多缓冲；depthA1/B1 = bufferNum × stepK
Level 3  UB 切分（Vector Tile）：nBubSize × kBubSize
          └─ 矢量核每次反量化这么大的 weight 块，再 MTE3 搬到 L1
```

- **K 方向在核间不做切分**（`kDim = 1`）。K 只在核内通过 `baseK`（L0 级）与 `stepKa/stepKb/depthA1/B1`（L1 级）分块。
- **M/N 核间切分**统一为 2-D `(cubeNumBlocksM × cubeNumBlocksN)`，最终 `SetBlockDim(cubeNumBlocksM * cubeNumBlocksN)`。

### 4.2 模板一：ASW（Adaptive Sliding Window，自适应滑窗）

**文件**：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.{h,cpp}`、`op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`、`op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h`

**适用**：FixPipe 反量化路径（s8s4 mmad），优先级最高（10）。立方体硬件原生支持反量化（`mm_.SetQuantScalar/SetQuantVector`），无需单独的矢量反量化步骤。

**基本块计算**（`CalcBasicBlock`）：

```cpp
baseM = min(mSize, 128);  baseM = transA ? CeilAlign(baseM, shapeWithDtype(32, aDtype)) : CeilAlign(baseM, 16);
baseN = min(nSize, 128);  baseN = transB ? CeilAlign(baseN, 16) : CeilAlign(baseN, shapeWithDtype(32, bDtype));
baseK = CeilAlign(min(shapeWithDtype(128,aDtype), shapeWithDtype(128,bDtype), kSize),
                  max(shapeWithDtype(32,aDtype), shapeWithDtype(32,bDtype)));
```
其中 `shapeWithDtype(32, dtype)` 把字节对齐换算成元素数（4-bit 类型 ×2，其它 ÷sizeof）。

**滑窗分析**（`AnalyseSlidingWinInfo`）：

```cpp
mBlockCnt = CeilDiv(mSize, baseM);
nBlockCnt = CeilDiv(nSize, baseN);
totalBlockCnt = mBlockCnt * nBlockCnt;
totalWinCnt = CeilDiv(totalBlockCnt, aicNum);     // 每核处理 totalWinCnt 个块
tailWinBlockCnt = totalBlockCnt % aicNum;          // 最后一窗的块数
mTail = mSize - (mBlockCnt-1)*baseM;
nTail = nSize - (nBlockCnt-1)*baseN;
if (useTailWinLogic) CalcTailBasicBlock();         // 末尾窗再切分
```

**末尾窗再切分**（`CalcTailBasicBlock`）：当最后一窗的块数少于核数时，贪心地把 `(mTail, nTail)` 沿较大的一轴用 `mTailTile × nTailTile` 再切，让更多核参与最后一块的计算（`CalUsedCoreNum` 限定 ≤ aicNum）。NZ weight 要求切后 `tailN = baseN/splitCnt` 仍 32B 对齐。

**蛇形遍历**（`UpdateBasicIndex`）：

```cpp
rowIdx = index / nCnt / mCoreNum;   // mCoreNum = Min(WINDOW_LEN=4, mCnt)
if (rowIdx & 1) nIndex = nCnt - 1 - nIndex;   // 奇数行 N 方向反转
```
相邻 M 行反向遍历 N，使得同一批 B 列能命中 L2 cache——这是"滑窗"得名的由来。窗口宽度 `WINDOW_LEN = 4`。

**L1 切分**（`CalL1Tiling`）：
- `dbL0c = 2` 当 `baseM·baseN·4·2 ≤ l0cSize` 且 `baseN ≤ 256`（DB）或 `≤ 512`（单 buffer）。
- L1 先预留 bias（`baseN·biasDtypeSize`）与 per-channel scale（`baseN·scaleDtypeSize`），剩余均分给 A 和 B：
  ```
  depthA1 = leftL1 / 2 / GetSizeWithDtype(baseM·baseK, aDtype);
  depthB1 = leftL1 / 2 / GetSizeWithDtype(baseN·baseK, bDtype);
  stepKa = depthA1/2;  stepKb = depthB1/2;   // 双缓冲
  ```
  并强制 `stepKa`、`stepKb` 互为因数，最终 `depthA1 = stepKa·2`、`depthB1 = stepKb·2`。

**TilingKey**：`socVersionType = WQBMMV2_SOC_SUPPORT_MMAD_S8S4`；`algorithm = FIXPIPE_ANTIQUANT`；`subAlgorithm = ASW`；`templateCustom = MTE2_INNER_SIZE_512_BUF_NUM_2`；`isWeightNz = false`（硬编码）。

### 4.3 模板二：IterBatch（批量折叠）

**文件**：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.{h,cpp}`、`op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h`、`op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h`

**适用**：FixPipe 路径，优先级 9。继承 ASW，复用其基本块/L1 数学，但在 batch 维度做折叠：当单 batch 的 (M,N,K) 块放进 L1 后还有余量，就把多个 batch 索引折叠进一次立方体调用（`mm_.IterateBatch`），分摊 MTE2 开销。

**IsCapable 要点**：`!transA && batchWeight == 1` 拒绝；`batchX == 1 && batchWeight == 1` 拒绝；A、B 不能同时广播；最多一个 batch 轴广播；`iterBatch ≤ 1` 拒绝。

**iterBatch 计算**（`CalcIterBatch`）：

```cpp
leftL1Size_ = l1Size - biasSize - scaleSize;
alignM/N/K = CeilAlign(mSize/nSize/kSize, alignNum);
iterBatch = FloorDiv(leftL1Size_,
                     GetSizeWithDtype(alignM·alignK, aDtype) + GetSizeWithDtype(alignK·alignN, bDtype));
perCoreBatch = CeilDiv(batchY, aicNum);
iterBatch = clamp(iterBatch, 1, perCoreBatch);
// 广播场景：iterBatch = gcd(innerBatchNum, iterBatch)，避免跨越广播边界
```

**NBatchOut 开启条件**（决定 TilingKey 子算法）：

```cpp
enableBatchOut = baseM >= singleCoreM && baseN >= singleCoreN && CeilDiv(nSize, 16) % 2 == 0;
// enableBatchOut=true  → subAlgorithm = ITERATE_BATCH
// enableBatchOut=false → subAlgorithm = ITERATE_BATCH_NO_BATCH_OUT
```

**核内调度**（`iterbatch_block.h`）：
- `nBatchOutNum = Min(L0C_SIZE_256K / (baseM·baseN·dbL0C·sizeof(int32_t)), BatchNum)`：L0C 能放下的最大 batch 数。
- `loopTimes = CeilDiv(calcBatchNum, mainLoopPerCoreBatchNum · useCoreNum)`。
- 广播检测（`UpdateBatchInfo`）：比较 `batchA1..4` vs `batchB1..4`，找出首个不同轴，置 `broadcastFlag = A_NEED_BROADCAST` 或 `B_NEED_BROADCAST`。
- `CalcMmWithBatch`：`mm_.SetBatchNum(batchANum, batchBNum)` + `mm_.IterateBatch(cGlobal[offsetC], ...)`。

### 4.4 模板三：RegBase（Anti-Reg SCSC，矢量反量化主路径）

**文件**：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.{h,cpp}`、`op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h`、`op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`、`op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h`

**适用**：DAV_3510 基础路径（无 s8s4），优先级 8。**仅 PER_GROUP** 反量化；weight ∈ {INT4, FP4, INT8}；cDtype ≠ INT8。这是 arch35 上最复杂、最典型的 VCV 流水线路径。

**核心思想**：AIC（立方体）做 MMAD，AIV（矢量）在 UB 内把低比特 weight 反量化成 FP16/BF16，再 MTE3 搬到 L1 供立方体消费。两者通过 ping-pong 缓冲与跨核标志并行。

**Host 侧流程**（`DoOpTiling`）：
1. 填充 `PlatformParam`（V100 常量）。
2. 调用 **基本块求解器** `tilingSolver_.GetBasicBlockTiling()`（见 §4.5）求出 `(baseM, baseN, baseK, mDim, nDim, stepKa, stepKb, A1BufferNum, B1BufferNum)`。
3. `SetMatmulTiling()` 翻译成 `TCubeTiling`：
   - `cubeNumBlocksM = mDim`，`cubeNumBlocksN = nDim`；
   - `dbL0A = dbL0B = 2`；`dbL0C = 2` 当 `baseM·baseN·4·2 ≤ L0C_SIZE_V100` 否则 1；
   - `depthA1 = A1BufferNum · stepM · stepKa`，`depthB1 = B1BufferNum · stepN · stepKb`；
   - `AL1Pingpong = A1BufferNum`，`BL1Pingpong = B1BufferNum`。
4. `SetBubTiling()` 计算 UB（BUB）子块尺寸（见下）。
5. `SetAdditionalParam()`：当 BL1 单缓冲且 BUB 切分恰好覆盖 singleK/singleN 时，置 `vecCoreParallel = 1`（矢量与立方体完全并行）。

**BUB 子切分**（`SetBubTiling`，按 dtype/布局分派到三个函数 `GetBubTilingA16W8NDPerGroup`/`GetBubTilingA16W4NZ`/`GetBubTilingA16W4ND`）：

| 场景 | nBub | kBub |
|---|---|---|
| A16W8 ND per-group, transB | `CeilDiv(nBl1, 2)` | `CeilAlign(kBl1, blockAlign(bDtype))` |
| A16W8 ND per-group, !transB | `CeilAlign(nBl1, blockAlign)` | kBl1>gs: `CeilDiv(kBl1/gs, 2)·gs`；否则 `CeilDiv(kBl1, 2)` |
| A16W4 NZ, nBl1>16 | `CeilAlign(CeilDiv(nBl1, 2), 16)` | `kBl1` |
| A16W4 NZ, nBl1≤16 | `nBl1` | kBl1>gs: `CeilDiv(CeilDiv(kBl1,gs),2)·gs`；否则 `CeilDiv(kBl1/32,2)·32` |
| A16W4 ND, transB | `CeilDiv(nBl1, 2)`（同 W8 transB） | `CeilAlign(kBl1, blockAlign)`；当 `gs>64 && gs%64>0 && kBub>gs` 时 `kBub = max(kBub, gs+96)`（跨组计算长度） |
| A16W4 ND, !transB | `CeilAlign(nBl1, blockAlign)`（同 W8 !transB） | 同 A16W8 ND !transB 行 |

> 其中 `gs = groupSize`，`blockAlign = GetBlockAlignSizeByDataType(bDtype)`，`GROUP_ALIGN_SIZE=32`。A16W4 ND 的两个分支与 A16W8 ND 同形，区别仅在 transB 时多一条 `gs+96` 的跨组保护。

**Kernel 侧主循环**（`WeightQuantBatchMatmulV2RegBaseKernel::Process`，`reg_base.h`）：

```cpp
while (IterMatmulOut()) {                       // 遍历 baseM × baseN 块
    for (kFactorIdx = 0; kFactorIdx < kSingleCoreIterNum_; kFactorIdx++) {
        GetAL1(kFactorIdx, ...);                // AIC: GM → L1（ND2NZ）
        GetBL1(kFactorIdx);                     // AIV: UB 反量化 → L1；AIC: 等矢量
        GetBiasL1(kFactorIdx, ...);
        IterateMatmul(kFactorIdx);              // AIC: 立方体 MMAD
        PostProcess(kFactorIdx, ...);           // 推进 ping-pong，通知矢量
    }
    GetTensorC();                               // AIC: L0C → GM
}
EndSync(...);
```

**VCV 数据流**（`reg_base_common.h`）：

```
AIV: MTE2(GM 低比特 weight → UB) ──► V(反量化: cast + Add(offset) + Mul(scale)) ──► MTE3(UB → L1 BL1) ──► [flag→AIC]
AIC: MTE2(GM A → L1 AL1, ND2NZ) ──► [wait AIV] ──► MTE1(L1 → L0) ──► MMAD ──► FIXP ──► [flag→AIV] ──► GM(C)
```

**L1 多缓冲布局**（`InitL1Buffer`，A16W4 NZ 4-buffer 为例）：

```
L1 (0~256KB):   BL1_P0 | BL1_P2 | AL1_P1 | AL1_P3 | BIAS_P1
L1 (257~512KB): BL1_P1 | BL1_P3 | AL1_P0 | AL1_P2 | BIAS_P0
```
BL1 与 AL1 的 ping/pong 交错放置在两个 256KB 半区，便于重叠。

**反量化微核**（`vf.h`）：按 groupSize 常量特化：
- `AntiquantW8PerGroupNK`：W8 NK 布局，`groupNum × nBub × vlNum` 三层循环。
- `AntiquantW4Pergroup{32/64/128/256}NK`：W4 按 groupSize 常量特化，`DIST_UNPACK4_B8` 解 4-bit 包，`castTraitNorm`/`castTrait`（vf.h 内定义）转换，再 `Add`+`Mul`。
- `AntiquantW4PergroupGt128NKCase1/2`：groupSize > 128 通用分支。

> 注：`CAST_S4_TO_F16_TRAIT` / `CAST_FP4_TO_BF16_TRAIT` 这两个具名 trait 定义在 `reg_base_common.h`（`AntiQuantComputeKNGroupWeightNz`，行 1028/1038），而非 `vf.h`；`vf.h` 用本地 `castTrait`/`castTraitNorm`。

通用反量化模式：

```cpp
DataCopy<XType, DIST_BRC_B16>(scale, scaleBaseAddr, ...);          // 广播加载 scale
DataCopy<WTypeReg, DIST_UNPACK_B8>(weightIn, weightInBaseAddr,...);// 解包 int8/int4
Cast<XType, WTypeReg, castTraitNorm>(weightOut, weightIn, mask);   // 低比特 → FP16/BF16
if (hasAntiquantOffset) Add(weightOut, weightOut, offset, mask);
Mul(weightOut, weightOut, scale, mask);                            // (w + offset) * scale
DataCopy<XType, DATA_BLOCK_COPY, POST_MODE_UPDATE>(weightOutBaseAddr, weightOut, ...);
```

### 4.5 基本块求解器：BasicBlockTiling（RegBase 的库代码）

**文件**：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}`、`weight_quant_batch_matmul_v2_basic_block_table.h`

**不是注册模板**，而是 RegBase 内部调用的 M/N/K + L1/L0 求解器。

**预计算表**（`basic_block_table.h`）：编译期 `constexpr` 生成 V100 平台的基本块候选表 `(baseM, baseN, baseK, mte2BW, mte2MinBW, mte2BWRatio, mte2TailBWRatio)`。两张表：A16W8（`baseM` 起 96）与 A16W4（`baseM` 起 48，因为 4-bit weight 占用减半）。

- 表按 6 行组织，每行对应 `mDim ∈ {1,2,4,8,16,32}`（`nDim = 32/mDim`）。
- 只保留 `bwRatio = mte2Bw / minMte2Bw > 1.0` 的块（即理论上方能打满立方体的块）。
- `baseK = FloorAlign(BASE_MK_LIMIT(16384) / max(baseM,baseN), 16)`。

**BW 模型**：
- `GetMinMte2BW`（立方体饱和所需）：`16³ · freq · 0.001 · mDim·nDim · (aByte/baseN + bByte/baseM)`。
- `GetMte2BW`（估计实际）：HBM 项 + L2 复用项，按 `(mDim·nDim)/blockNum` 归一化。

**主决策函数** `GetBasicBlockTiling()`：

```cpp
1. 枚举全核切分 mDim ∈ {1,2,4,8,16,32}, nDim = 32/mDim
2. 对每个 (mDim, nDim)，调 SingleShapeTiling() 遍历表，分类：
     - cube-bound（无尾块 / M 尾 / N 尾 / L 形尾）→ cubeBoundResults_
3. GetFinalResult():
     - 若有 cube-bound：按 CompareCubeBoundResult 排序（核多 > 无尾 > 高 BW 比例）
       → 对胜者跑 DoL1Tiling 枚举 (stepKa, stepKb)，产出 mte2BoundResults_
     - 按 CompareMTE2BoundResult（dtype 分派）排序 mte2BoundResults_，取首
4. 若全核枚举失败 → GetDefaultBasicBlockTiling()：从最大 mDim 向下枚举，
   一旦有解就剪枝掉用核 < 0.8·blockNum 的切分
```

**L1 切分** `DoL1Tiling`：对固定 `(baseM,baseN,baseK,mDim,nDim)`，二重循环枚举 `(stepKa, stepKb)`，每个候选经 `GetInvalidFlag*` 校验、`GetL1Param` 给缓冲数、`UpdateMte2DataSize` 算 MTE2 开销后入 `mte2BoundResults_`。

**缓冲数规则**（`GetL1Param`）：
- per-group：`A1BufferNum ≤ 4`（仅 NZ W4）或 `≤ 2`；`B1BufferNum ≤ 4`。
- 当 `singleM/baseM == 1` 且 `stepKMax ≤ bufMax`：`A1BufferNum = 1`，强制 `stepKa = stepKMax`（A 全加载）。
- cube-bound ND per-group transB 且 `kSize < 1024` 时：强制 `stepKbTmp = stepKMax`（小 K 全加载）。
- 3 缓冲不使用：`a1BufferNum==3 → 2` 且 `b1BufferNum==3 → 2`（两者均处理）。

**校验规则**（`GetInvalidFlag*`）：
- L1 加载量超 `l1Size`；
- per-group 的 `stepKb·baseK` 既非 groupSize 倍数也非因数；
- per-group ND 非转置要求 `stepKb·baseK` 是 groupSize 偶倍数；
- `stepKa`、`stepKb`（均 < stepKMax）必须互为因数；
- A16W4 NZ：4-buffer BL1 ≤ `A16W4_MAX_BL1_SIZE_NZ`(96KB)；A16W4 ND：UB 加载 ≤ `ubSize` 且最小 cache line 对齐。

**解的排序比较器链**（dtype 分派）：
- A16W4 PriorB（ND）：B 内轴 cache line 对齐 → per-group NK 全加载偏好 → 更大 `bL1LoadSize` → A 内轴对齐 → 更高 `mte2BWRatio` → 更大 `al1LoadSize`。
- A16W4 PriorB（NZ）：用 `bubLoadSize`（含 `CeilAlign(nBl1Tail/2,16)`）替代 `bL1LoadSize`。
- A16W4 PriorA：A 对齐 → 全 K 加载偏好 → `al1LoadSize` 阈值（`MIN_A1_MTE2_LOAD_SIZE*8`）→ B 对齐 → `mte2BWRatio` → `bL1LoadSize`。
- A16W8：类似但更简单。

### 4.6 模板四：Adaptive Split（N-first 尾块再切分）

**文件**：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.{h,cpp}`、`op_kernel/arch35/cmct_convertor.h`、`op_kernel/arch35/n_first/`

**适用**：DAV_3510 基础路径，优先级 7。算法 `VECTOR_ANTIQUANT`，子算法 `N_FIRST_TAIL_RESPLIT`（高性能）或 `N_FIRST_BASIC_BLOCK`（基础）。底层走 **CMCT**（CANN Matmul Compute Template）库的 `KernelMatmulAPrefetchBAntiquant`。

**IsCapable 要点**：拒绝 `antiQuantScaleDtype == UINT64`；INT4+NZ 且 transA/transB 拒绝；NZ weight `c0Size != 16` 拒绝；PER_GROUP 仅支持 INT4+NZ 且 groupSize ∈ {32,64,128,256}。

**高性能场景判定**（`CheckHighPerfScene`）：

```cpp
// 仅当：!transA && cDtype != INT8 && socVersion != ASCEND910_55 &&
//   ( (transB && PER_CHANNEL)                  // A16W8 / A16W4 ND
//  || (weightMxFp4 && transB && bFormat != NZ) // A16MxFp4 ND
//  || IsWeight4Nz() )                          // A16W4/A16MxFp4 NZ, !transB
```

**默认 matmul tiling**（`SetDefaultMatmulTiling`）：

```cpp
singleCoreM = hasBias ? 240 : 256;     // M_MAX_SIZE_WITH_BIAS_QUANT / M_MAX_SIZE
singleCoreN = l1NMaxSize_;             // 950: 256；910_55 transB: 128
baseM = singleCoreM; baseN = singleCoreN;
baseK = (l0aSize/2) / aDtypeSize / singleCoreN;   // 启用 L0A 双缓冲
dbL0A = dbL0B = 2; dbL0C = 1;
stepKa = CeilDiv(256, baseK); depthA1 = stepKa*2; stepKb = stepKa;
```

**多核切分**：
- 非高性能：`cubeNumBlocksN = min(aicNum, CeilDiv(nSize, l1NMaxSize_))`；`cubeNumBlocksM = min(CeilDiv(mSize, 256), aicNum/cubeNumBlocksN)`。
- 高性能小 M（`mSize ≤ 256`）：枚举所有 `(mBlkNum, nBlkNum)`，最小化 `mte2Cost = aDtypeSize·mSize·nBlkNum + bDtypeSize·nSize·mBlkNum`；4-bit weight 时 `mte2Cost /= BIT4_CORRECTION_FACTOR(=2)` 修正（占用减半）。
- 高性能大 M：`cubeNumBlocksM ≤ min(aicNum, 4)`，倾向 4:8 切分。

**N 轴三段切分**（`ComputeTailResplitTiling` → `ResplitTail`）：把 N 轴分成三段以均衡负载：

```
mainBlockCount      × mainBlockL1Size       （主块，每块满 L1）
firstTailBlockCount × firstTailBlockL1Size  （一段尾）
secondTailBlockCount× secondTailBlockL1Size （二段尾，更小）
```
所有核要么做 1 轮（单尾块），要么做 2 轮（主+尾），保证每轮 ≤ 基本块上限。

**Mte2Configuration 选择**（`SetInnerSize`，按 `weightL1K = baseK·stepKb`）：

| 场景 | Mte2Configuration |
|---|---|
| W4 NZ per-group | `MTE2_INNER_SIZE_512_BUF_NUM_4` |
| MxFp4 NZ, weightL1K ≥ 512 | `…512_BUF_NUM_4` |
| MxFp4 NZ, weightL1K < 512 | `…256_BUF_NUM_4` |
| MxFp4 ND | `…1024_BUF_NUM_2` |
| weightL1K ≥ 1024 | `…1024_BUF_NUM_2` |
| weightL1K ≥ 512 | `…512_BUF_NUM_4` |
| 小 K（≤ 256·4） | `…256_BUF_NUM_4` |
| 大块 L1 > l1NMaxSize/2 | `…512_BUF_NUM_2` |
| 中等 K | `…512_BUF_NUM_4` |
| 其它 | `…1024_BUF_NUM_2` |

**A 预加载**（`SetPreLoad`）：

```cpp
if (mSize < 512 && aSize < cubeNumBlocksM·cubeNumBlocksN·aL1MaxSize)
    aPreloadSize = CeilAlign(CeilDiv(mSize·kSize, cubeNumBlocksM·cubeNumBlocksN), 64);
```

**CMCT 桥接**（`cmct_convertor.h`）：把 `WeightQuantBatchMatmulV2ASTilingDataParams` 翻译成 CMCT 的 `Arguments`，组装 `KernelMatmulAPrefetchBAntiquant<ProblemShape, BlockMmad, BlockPrologue, BlockSchedulerTailResplitExpanded>`。其中：
- `BlockPrologue`：矢量反量化（AIV 把低比特 weight 转 F16/BF16 送 L1）。
- `BlockMmad`：立方体 MMAD。
- `BlockSchedulerTailResplitExpanded`：N-first 尾块再切分调度器。

**`InvokeKernel`** 把 `TEMPLATE_CUSTOM` 映射到 `UB_MTE2_INNER_SIZE` / `UB_MTE2_BUF_NUM`：

```cpp
UB_MTE2_INNER_SIZE = (TC==0||1||4) ? 512 : (TC==2||6) ? 1024 : 256;
UB_MTE2_BUF_NUM    = (TC==0||2||(4&&B8)||5) ? 2 : 4;
```

### 4.7 n_first 子目录：BasicBlock 控制器与立方体/矢量计算

**目录**：`op_kernel/arch35/n_first/`。这是 Adaptive Split 路径在设备侧的实现（也被 910_55 的 `BasicBlockController` 路径复用）。

**`weight_quant_batch_matmul_v2_basic_block_controller.h`** — 顶层驱动，每个立方体核一个。负责把全局 M×N 映射到 `cubeNumBlocksM × cubeNumBlocksN` 网格（**N 是快轴**：`nDimIdx_ = curBlockIdx_ % cubeNumBlocksN`），然后按三段 N 切分驱动基本块：

```cpp
for (mInnerOffset = 0; mInnerOffset < singleCoreRealM; mInnerOffset += baseM) {
    // (1) 主块：跨 cubeNumBlocksN 核 round-robin
    for (idx = nDimIdx_; idx < mainBlockCount; idx += cubeNumBlocksN) { ... }
    // (2) 一段尾块
    for (idx = nDimIdx_; idx < firstTailBlockCount; idx += cubeNumBlocksN) { ... }
    // (3) 二段尾块
    for (; idx < totalTailBlockCount; idx += cubeNumBlocksN) { ... }
}
wqmmBasicBlock_.End();
```

**`weight_quant_batch_matmul_v2_basic_block.h`** — 每个基本块的 AIV/AIC 协调层。实例化 `cubeCompute_`（AIC）与 `vectorCompute_`（AIV），通过跨核标志形成 L1 weight tile 的生产者/消费者流水线。`cvLoopIdx_` 在 K 方向步进时切换 L1 weight 的 ping/pong 槽。

**`weight_quant_batch_matmul_v2_cube_compute.h`** — 立方体引擎，封装 `MatmulImpl`。L1 内存布局（512KB 内）：

```
(1) y=int8（预留 per-channel quantScale）:
   ① 有 bias:   WeightL1_P0(128) | Bias_P0(4) | AL1_P0(120) | AL1_P1(120) | Bias_P1(4) | WeightL1_P1(128) | quantScale(8)
   ② 无 bias:   WeightL1_P0(128) | AL1_P0(124) | AL1_P1(124) | WeightL1_P1(128) | quantScale(8)
(2) 有 bias, y!=int8:
   WeightL1_P0(128) | Bias_P0(4) | AL1_P0(124) | AL1_P1(124) | Bias_P1(4) | WeightL1_P1(128)
(3) 其它:
   WeightL1_P0(128) | AL1_P0(128) | AL1_P1(128) | WeightL1_P1(128)
```

A 缓冲模式：`stepKa > stepKb`（M 小 K 大）→ 单缓冲全加载；否则双缓冲。`LaunchMatmul` 调 `mmObj_.SetTensorA/B`、`SetTail`、`SetQuantScalar/Vector`（int8 输出时）、`Iterate(accumulate)`。

**`weight_quant_batch_matmul_v2_vec_compute.h`** — 矢量引擎 `BasicBlockLibVectorAntiQuantCompute`。UB 分区（非 MX ND 为例）：

```
[0 .. 174KB)        ubWeightInputLowBitTotalBuffer_  （低比特 weight，双缓冲）
[174KB .. 240KB)    ubHighBitTotalBuffer_            （F16 weight 输出，双缓冲）
[240KB .. 244KB)    ubAntiQuantScaleTotalBuffer_
[244KB .. 248KB)    ubAntiQuantOffsetTotalBuffer_
```

核心驱动循环 `WeightAntiQuantCompute`：按 VF 标准单元 `(vfNStandardLen, vfKStandardLen)` 遍历 L1 所需的 (N, K) 矩形，每个单元做 `WeightAntiQuantProcess` → `SetFlag<V_MTE3>` → `WeightHighBitUbToL1`（UB→L1）。`ubComputeLoopIdx_` 在 UB 输出缓冲间轮转。

**`basic_block_config.h`** — UB 缓冲布局与 VF 标准单元尺寸的编译期配置。5 个变体：

| 变体 | 低比特输入 | 高比特输出 | scale(原始) | scale(cast 后) | offset | 高比特 bufNum |
|---|---|---|---|---|---|---|
| `GetNzBufferInfo`（half x NZ） | 112KB int8 | 128KB half | 4KB half | 0 | 4KB half | 4 |
| `GetS8S4NzBufferInfo`（int8 x NZ） | 96KB int8 | 128KB int8 | 12KB half | 0 | 0（含 32B mask） | 4 |
| `GetNdBufferInfo`（half x ND） | 174KB int8 | 66KB half | 4KB half | 0 | 4KB half | 2 |
| `GetMxFp4NdBufferInfo`（MX ND） | 128KB int8 | 66KB half | 8KB int8(E8M0) | 32KB half | 0 | 2 |
| `GetMxFp4NzBufferInfo`（MX NZ） | 64KB int8 | 128KB half | 8KB int8 | 16KB half | 0 | 4 |

> MX 路径需先把 E8M0 scale 转成 F16/BF16（见 §8.3），故额外分配 `antiQuantScaleAfterCastUbTotalSize`（ND 32KB / NZ 16KB）；非 MX 路径该字段为 0。

VF 标准单元（`GetVfConfig`）：
- ND + bTrans：`vfN=64, vfK=256`
- ND + !bTrans：`vfN=256, vfK=64`
- NZ + !bTrans (half)：`vfN=64, vfK=256`
- NZ + !bTrans (S8)：`vfN=64, vfK=512`
- NZ + !bTrans (MX)：`vfN = (32·KB_UNIT)/ubMte2InnerSize, vfK = ubMte2InnerSize`

**`basic_block_vf_nd.h` / `basic_block_vf_nz.h` / `basic_block_vf_mx.h`** — 三种格式的反量化微核（详见 §8）。

**`weight_quant_batch_matmul_v2_vcv_basic_block.h`** — VCV（Vector-Cube-Vector）流水线，用于 `xType == int8_t`（KCG 路径）。立方体产出 int32 部分和写入 UB（`VECIN`，而非 GM），第二个矢量阶段再做 Y 反量化（`y = int32(C) × cScale[n] × kScale[m] + bias`）。用 **四个**跨核标志（见 §2）实现"立方体算当前块 C"与"矢量反量化上一块 Y"的重叠。

**`anti_quant_y_vf.h`** — Y 输出反量化微核：

```cpp
Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, mask);  // int32 → fp32
Mul(yVreg, yVreg, antiQuantCScaleVreg, mask);   // × per-channel scale
Mul(yVreg, yVreg, antiQuantKScaleVreg, mask);   // × per-token scale
if (hasBias) Add(yVreg, yVreg, biasVreg, mask);
Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, mask);
DataCopy<yType, DIST_PACK_B32>(yPhyAddr, yF16Vreg, yResultMask);  // 4 个 F16 打包进 1 个 int32 槽
```

### 4.8 模板五：BackwardCompatible（旧算子兼容）

**文件**：`op_host/op_tiling/arch35/backward_compatible/weight_quant_batch_matmul_v2_tiling_custom_backward_compatible.{h,cpp}`；kernel 侧走公共的 `op_kernel/weight_quant_batch_matmul_v2_custom_weight_nz.h`。

**适用**：DAV_3510 基础路径，优先级 11（最低，仅作回退）。当 RegBase/AdaptiveSplit 均不匹配时，对旧版 A16W8 NZ 算子做兼容。算法 `VECTOR_ANTIQUANT`，子算法 `CUSTOM_BACKWARD_COMPATIBLE`(=7)。

**IsCapable 要点**（与 RegBase/AS 的关键差异）：
- **`c0Size == 32`**（`SUPPORT_C0_SIZE=32`）——这与 RegBase/AS 要求的 `c0Size==16` **相反**，是旧算子的特征。
- 仅 A16W8 NZ：`aDtype ∈ {FP16, BF16}`、`bDtype == INT8`、`bFormat == NZ`。
- 禁止 `transA`；`kSize, nSize ≤ 65535`。
- `antiQuantType ∈ {PER_CHANNEL, PER_GROUP}`；PER_GROUP 时 `groupSize ∈ {64, 128}`、`kSize % groupSize == 0`、`kSize % 64 == 0 && nSize % 64 == 0`、禁止 `transB`。

**TilingKey 特殊点**：`GetTilingKey` 中 `hasBias` 与 `isBiasFp32` 均**硬编码为 `false`**（cpp 行 84–85）——即兼容路径 kernel **不支持 bias**。特化表（`tiling_key.h` 行 414–443）也只含 `HAS_BIAS=0` 条目。`socVersionType = SUPPORT_L1_TO_BT_BF16`，`templateCustom = 0`，`isWeightNz = true`。

**TilingData**：使用最大的 `WeightQuantBatchMatmulV2TilingData` 结构（约 60 字段，见 §6.4），含 `vecBlockDimN/K`、`cubeBlockDimN/M/K`、`vecSingleK/N`、`vec2SingleM`、`vecCubeNRatio`、`cubeSingleNLoop`、各 queue size、L1/UB size 等。

---

## 5. TilingKey 组成

### 5.1 公共 TilingKey（`TilingKeyConfigure::GenTilingKey`）

用于非 arch35 的通用模板。十进制位拼接（大端）：

```
socVersionType(2位) | quantizationScenario(2位) | algorithm(2位，大类+小类)
| templateCustom(4位) | apiConstexpr(4位) | transposeSituation(1位)
| antiquantType(1位) | quantType(1位) | optionInputSituation(1位) | weightFormat(1位)
```

```cpp
uint64_t GenTilingKey() const {
    uint64_t k = socVersionType;
    k = k*100 + quantizationScenario;
    k = k*100 + algorithm;
    k = k*10000 + templateCustom;
    k = k*10000 + apiConstexpr;
    k = k*10 + transposeSituation;
    k = k*10 + antiquantType;
    k = k*10 + quantType;
    k = k*10 + optionInputSituation;
    k = k*10 + weightFormat;
    return k;
}
```

### 5.2 arch35 模板 TilingKey（`GET_TPL_TILING_KEY`）

arch35 模板用 `GET_TPL_TILING_KEY(...)` 宏生成（参数布局镜像 `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`）。共 **15 个字段**（总计 36 bit）：

| # | 字段 | 位宽 | 说明 |
|---|---|---|---|
| 1 | `SOC_VERSION_TYPE` | 4 | 平台大类：`SOC_RESERVERD=0`、`SUPPORT_L0C_TO_OUT=1`、`SUPPORT_L1_TO_BT_BF16=2`、`SUPPORT_MMAD_S8S4=3`、`PLACEHOLDER_4=4`、`ASCEND910_55=5` |
| 2 | `SUB_SOC_VERSION_TYPE` | 2 | 平台小类 |
| 3 | `ANTIQUANT_SCENARIO` | 2 | 伪量化场景 |
| 4 | `ALGORITHM` | 4 | 算法大类：`VECTOR_ANTIQUANT=0`、`MULTI_SCALE_DEQUANT=1`、`FIXPIPE_ANTIQUANT=2` |
| 5 | `SUB_ALGORITHM` | 4 | 算法子类：`N_FIRST_TAIL_RESPLIT=2`、`N_FIRST_BASIC_BLOCK=3`、`ASW=4`、`ANTI_REG_SCSC=5`、`ITERATE_BATCH=6`、`CUSTOM_BACKWARD_COMPATIBLE=7`、`ITERATE_BATCH_NO_BATCH_OUT=8` |
| 6 | `TEMPLATE_CUSTOM` | 4 | Mte2Configuration（MTE2 内尺寸 × buf 数组合） |
| 7 | `API_CONSTEXPR` | 2 | API 常量化保留 |
| 8 | `TRANS_A` | 1 | A 是否转置 |
| 9 | `TRANS_B` | 1 | B 是否转置 |
| 10 | `ANTIQUANT_TYPE` | 4 | `NONE/PER_TENSOR/PER_CHANNEL/PER_GROUP/MX = 0..4` |
| 11 | `QUANT_TYPE` | 4 | 同上 |
| 12 | `HAS_ANTIQUANT_OFFSET` | 1 | 是否有反量化 offset |
| 13 | `HAS_BIAS` | 1 | 是否有 bias |
| 14 | `IS_BIAS_FP32` | 1 | bias 是否 FP32 |
| 15 | `IS_WEIGHT_NZ` | 1 | weight 是否 NZ 格式 |

`TEMPLATE_CUSTOM`（`Mte2Configuration`）取值：

```cpp
MTE2_INNER_SIZE_512_BUF_NUM_2        = 0
MTE2_INNER_SIZE_512_BUF_NUM_4        = 1
MTE2_INNER_SIZE_1024_BUF_NUM_2       = 2
MTE2_INNER_SIZE_256_BUF_NUM_4        = 3
MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT  = 4
MTE2_INNER_SIZE_256_BUF_NUM_2        = 5
MTE2_INNER_SIZE_1024_BUF_NUM_4       = 6
```

### 5.3 编译期类型守卫

`weight_quant_batch_matmul_v2_arch35_tiling_key.h` 还定义了编译期类型判定：`A16`（x 为 bf16/fp16）、`WQBMMV2_S4`（int4 weight）、`WQBMMV2_S8`（int8 weight）、`F4`（fp4）、`MICROSCALING`（fp8_e8m0 scale）、`WEIGHT_ND`/NZ 格式检测。`ASCENDC_TPL_SEL(...)` 由 **25 个 `ASCENDC_TPL_ARGS_SEL` 块**组成（含 BF16 段与 `__CUBE_S8S4_S4S4__` 段），展开为约 27 个有效特化。每条 `ASCENDC_TPL_ARGS_SEL` 绑定一个 TilingData 结构（如 `ANTI_REG_SCSC` 绑 `RegBaseTilingDataParams`，`N_FIRST_*` 绑 `ASTilingDataParams`，`ASW`/`ITERATE_BATCH` 绑 `ASWTilingDataParams`，`CUSTOM_BACKWARD_COMPATIBLE` 绑 `WeightQuantBatchMatmulV2TilingData`）。注意：`VECTOR_ANTIQUANT` 路径用 `ASCENDC_TPL_MIX_AIC_1_2`（1 立方体 + 2 矢量），而 `FIXPIPE_ANTIQUANT`（s8s4 段）用 `ASCENDC_TPL_AIC_ONLY`（仅立方体，矢量不参与）。

> Tiling Key 的字段语义、Host 侧注册表/IsCapable 派发、Kernel 侧 25 个特化块逐条速查、编译期类型守卫裁剪机制、端到端派发流程图与常见派发场景示例，详见专题文档 [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)。

---

## 6. TilingData 结构

arch35 的 TilingData 定义在 `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`（`namespace wqbmmv2_tiling`，8 字节对齐）。

### 6.1 `WeightQuantBatchMatmulV2RegBaseTilingDataParams`（RegBase/VCV）

```cpp
uint8_t  cubeNumBlocksN, cubeNumBlocksM;   // 立方体核网格
uint8_t  vecCoreParallel;                  // 矢量核是否并行
uint8_t  reserve1;                         // 预留对齐字段
uint16_t AL1Pingpong, BL1Pingpong;         // L1 ping-pong 缓冲数
uint64_t kSize, nSize, groupSize, mSize;   // 全问题维度 + group size
uint64_t nBubSize, kBubSize;               // UB 内 weight tile 的 N/K 尺寸
TCubeTiling matmulTiling;                  // 标准 AscendC 立方体 tiling
```

### 6.2 `WeightQuantBatchMatmulV2ASTilingDataParams`（N-first / AdaptiveSplit / CMCT）

```cpp
uint32_t cubeNumBlocksM, cubeNumBlocksN;
uint32_t hasBias, firstTailBlockCount, secondTailBlockCount;  // N 三段切分
uint32_t weightL2Cacheable;
uint32_t mainBlockL1Size, firstTailBlockL1Size, secondTailBlockL1Size;  // 各段 L1 尺寸
uint32_t aPreloadSize;                    // A 预加载（CMCT）
uint64_t groupSize, mainBlockCount;
uint64_t mSize, kSize, nSize;
TCubeTiling matmulTiling;
```

### 6.3 `WeightQuantBatchMatmulV2ASWTilingDataParams`（ASW / IterBatch）

```cpp
uint32_t hasBias, mTailTile, nTailTile;    // 末尾窗再切分；hasBias 当前为预留（不支持 bias）
uint32_t reserved1;                        // 预留对齐字段
TCubeTiling matmulTiling;
WeightQuantBatchMatmulV2BatchParams params; // batch 广播参数
```

`WeightQuantBatchMatmulV2BatchParams`：4 级 batch 分解（`batchA1..4`、`batchB1..4`、`batchC1..4`、`batchA/B/C`、`biasWithBatch`）。

### 6.4 `WeightQuantBatchMatmulV2TilingData`（兼容路径）

最大的结构（约 60 字段），用于 `CUSTOM_BACKWARD_COMPATIBLE`。包含 `vecBlockDimN/K`、`cubeBlockDimN/M/K`、`vecSingleK/N`、`vec2SingleM`、`vecCubeNRatio`、`cubeSingleNLoop`、各 queue size（`wInQueueSize` 等）、L1/UB size（`mAubSize`、`nBubSize`、`mAL1Size`、`nBL1Size` 等）、`kAlign`、`nAlign` 等。

---

## 7. 内存层级与 Ping-Pong 缓冲

### 7.1 三级迭代

```
Level 1  控制器（多核）：M 轴 baseM 步进 × N 轴三段 round-robin（跨 cubeNumBlocksN 核）
Level 2  基本块（立方体↔矢量 ping-pong）：K 轴 kbL1Size 步进，cvLoopIdx_ 切换 L1 weight ping/pong
Level 3  VF（矢量内）：(vfNStandardLen, vfKStandardLen) 标准单元 tile L1 所需 (N,K) 矩形，
                       ubComputeLoopIdx_ 切换 UB 输出缓冲
```

### 7.2 Ping-Pong 缓冲数

| 缓冲 | RegBase 路径 | 决定因素 |
|---|---|---|
| AL1（A in L1） | 1/2/4（`AL1Pingpong`） | `GetMaxAL1BufNum`：w4-NZ → 4，其它 → 2 |
| BL1（B in L1） | 1/2/4（`BL1Pingpong`） | `GetMaxBubOutBufNum` |
| BUB（B in UB） | = `BL1Pingpong` | 同 BL1 |
| Bias L1 | 1/2 | `Min(nIter_, 2)` |

N-first/CMCT 路径用 `QUADRUPLE_BUFFER_NUM=4` / `DOUBLE_BUFFER_NUM=2`，由 `GetNzBufferInfo`/`GetNdBufferInfo`/`GetMxFp4NdBufferInfo` 决定。

### 7.3 跨核同步模型

arch35 上存在**两套**跨核同步常量，分别用于不同路径，使用时需注意区分：

**A. `tool_arch35.h` 全局常量**（用于 `n_first/` 基本块路径与 VCV 路径）：
`SYNC_AIV_AIC_FLAG=8`（AIV MTE3→AIC MTE1，weight tile 就绪）、`SYNC_AIC_AIV_FLAG=9`（AIC MTE1→AIV MTE3，weight tile 消费完）。`basic_block.h` 中 `SetAivToAic` 在 MTE3 上 set flag 9，`SetAicToAiv` 在 MTE1 上 set flag 8(+FLAG_ID_MAX 表 pong)。

**B. `reg_base_common.h:438` 局部重定义**（仅 RegBase 路径，**覆盖**全局值）：
```cpp
static constexpr uint64_t SYNC_AIV_AIC_FLAG = 2;  // 注意：此处覆盖了 tool_arch35.h 的 8
```
RegBase 路径实际使用 **flag 1 与 flag 2** 两条标志线：
- **flag 1（AIV→AIC）**：`NotifyCube()`（AIV 侧，MTE3 上 `CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(1)`）通知立方体 weight 已就绪；`WaitForVector()`（AIC 侧，MTE1 上 `CrossCoreWaitFlag<...>(1)` 或 `1+FLAG_ID_MAX` 表 pong）等待矢量。
- **flag 2（AIC→AIV）**：`NotifyVector()`（AIC 侧，MTE1 上 set `SYNC_AIV_AIC_FLAG(=2)` 或 `+FLAG_ID_MAX`）通知矢量 weight 已消费完；`WaitForCube()`（AIV 侧，MTE3 上 wait `SYNC_AIV_AIC_FLAG(=2)`）等待立方体。

即 `NotifyVector`/`WaitForCube` 成对使用 flag 2，`NotifyCube`/`WaitForVector` 成对使用 flag 1，`FLAG_ID_MAX=16` 偏移区分 ping/pong。

VCV 路径（int8 立方体 + Y 反量化）额外用 `SYNC_AIC_FIX_AIV_VF_FLAG`(3) 与 `SYNC_AIV_MTE3_AIC_FIX_FLAG`(4) 实现 int32 C 所有权在立方体与矢量间的移交。

---

## 8. ND / NZ / MX 三种格式差异

| 维度 | ND | NZ | MX |
|---|---|---|---|
| weight GM 布局 | 行主序 `[K,N]` 或 `[N,K]` | 4D `[N/16, K/16, 16, 16]`（B8）或 `C0=32`（B4） | FP4 打包的 NZ 或 ND |
| UB 低比特缓冲 | 双缓冲（174/128 KB） | 4 缓冲（112/96/64 KB） | 双缓冲(ND)/4缓冲(NZ) |
| UB F16 输出缓冲 | 双缓冲（66 KB） | 4 缓冲（128 KB） | 同 ND/NZ |
| VF 标准单元 | `(64,256)` 或 `(256,64)` | `(64,256)`/`(64,512)` | NK: 128 基；KN: 256 基 |
| scale 类型 | F16/BF16（per-tensor/channel/group） | F16/BF16 或 int8 mask-select（S8S4 group） | E8M0 → F16/BF16 |
| weight cast | S8/S4/FP8 → F16/BF16 | S4 → F16 → S8（A8W4 重量化为 int8） | FP4 → BF16 → F16 |
| group 轴 | K（per-group） | K，相邻 group 间 mask-select | K，`MX_GROUPSIZE=32` |
| VCV（int8 立方体） | 不适用 | 是（NzKn 路径） | 不适用 |

### 8.1 ND 反量化微核（`basic_block_vf_nd.h`）

按 weight 类型分派：
- `fp8_e4m3fn_t`：FP8→FP32（`FP8_TO_FP32_TRAIT_0/_2`，奇偶 lane 分开）→ FP32→F16 → Or-merge → +offset → ×scale。
- `int8_t` / `hifloat8_t`：`S8_TO_FP16_TRAIT_ODD`（S8→F16，若 xType 是 BF16 则再 F16→BF16）→ +offset → ×scale。
- `int4b_t`：`DIST_UNPACK4_B8` 解 4-bit 包 → 本地 `castS4ToF16Trait`（`CastTrait` 常量）→ +offset → ×scale。

> 注：各微核文件均本地定义 `CastTrait` 常量（如 `castS4ToF16Trait`、`S8_TO_FP16_TRAIT_ODD`）；具名宏 `CAST_S4_TO_F16_TRAIT`/`CAST_FP4_TO_BF16_TRAIT` 仅见于 `reg_base_common.h`。

存储用 `WEIGHT_F16_UB_NZ_STRIDE = 65`（避免 bank conflict 的 NZ stride）。

### 8.2 NZ 反量化微核（`basic_block_vf_nz.h`）

NZ 布局下 weight 存为 `[CeilDiv(N,16), CeilDiv(K,16), 16, 16]`（B8）或 4-bit 类型的 `C0=32`（32 个 4-bit 元素 = 16B = 1 block）。注意：`C0_SIZE_B8=32` 这个常量名虽含 "B8"，但实际用于 `vec_compute.h` 的 int8 立方体路径（`IsSameType<xType,int8_t>` 分支），并非 4-bit weight 的存储 C0；4-bit weight 的 C0=32 来自 `BLOCK_CUBE_INT4=8` 的对称扩展或直接硬编码。VF 核遍历 4D 形状：
- `AntiQuantInt4NzKnVf`（per-tensor/per-channel，无 group）：`loopN1 × loopInnerNum`，32B scale 块广播到 256B。
- `AntiQuantS8S4NzKnGroupVf`（per-group，S8S4 路径）：增加 `loopGroupNum` 轴，用 **mask 选择 scale**（加载相邻两个 16 元素 scale 块，`MicroAPI::Select` 按 `antiQuantScaleMaskPhyAddr` 选择），weight 经 S4→F16→×scale→F16→**S8**（重量化为 int8），立方体做 int8×int8 矩阵乘。

### 8.3 MX 反量化微核（`basic_block_vf_mx.h`）

MX 路径分两阶段：

**阶段 1 — scale 转换（E8M0 → F16/BF16），`MxScaleVf` 的关键技巧**：

```cpp
RegTensor<uint8_t> zeroVreg; Duplicate(zeroVreg, 0);
// E8M0 与 0 交错：s1 0 s2 0 ...（2 倍上采样）
Interleave(scaleE8m0_0, scaleE8m0_1, zeroVreg, scaleE8m0_0);
// 逻辑右移 1：把 [exp8, 0] 变成 BF16{S1E8M7}
ShiftRights((RegTensor<uint16_t>&)scaleF16_0,
            (RegTensor<uint16_t>&)scaleE8m0_0, SHIFT_FOR_BF16, mask);
// 若 xType 是 FP16，再额外 BF16→FP16 cast
```
巧妙地把 E8M0 字节 `[s e7 e6 e5 e4 e3 e2 e1]` 放进 BF16 高字节，重解释为 2 的幂 scale `{sign=0, exp=s+127, mantissa=0}`，无需查找表。

**阶段 2 — weight**：FP4 经 `DIST_UNPACK4_B8` 解包，`CastFp4ToF16`（若 xType 是 FP16 则经 BF16 中转），×scale，存储。

---

## 9. 端到端流程图

```
Host Tiling
   │  计算 TilingKey + 填充 TilingData 结构（RegBase/AS/ASW）
   ▼
weight_quant_batch_matmul_v2.cpp（kernel 入口）
   │  if constexpr (SUB_ALGORITHM == ...) 分派
   ├──► RegBase (ANTI_REG_SCSC):
   │      RegBaseTilingDataParams → RegBaseCommonKernel.Process()
   │        while IterMatmulOut(): for kFactor: GetAL1→GetBL1→IterateMatmul→PostProcess→GetTensorC
   │        AIV: CopyInWeight→CopyInScaleOffset→VectorRegCompute(vf.h)→CopyVecOut2L1
   │        AIC: CopyND2NZ(A)→MatmulImpl.Iterate→GetTensorC
   │
   ├──► CMCT N-first (N_FIRST_TAIL_RESPLIT / N_FIRST_BASIC_BLOCK):
   │      ASTilingDataParams → ScmcKernel (cmct_convertor.h)
   │        KernelMatmulAPrefetchBAntiquant + BlockSchedulerTailResplitExpanded
   │        3 段 N：main / firstTail / secondTail
   │
   ├──► BasicBlockController (DAV_310R6 / ASCEND910_55):
   │      ASTilingDataParams → BasicBlockController → WeightQuantMatmulBasicBlock
   │        AIV: BasicBlockLibVectorAntiQuantCompute；AIC: CubeCompute
   │
   ├──► ASW (ASW, fixpipe):
   │      ASWTilingDataParams → ASWKernel → ComputeBasicOptiLoop/ComputeBmmOptiLoop
   │        滑窗(WINDOW_LEN=4) + 蛇形 N 序 + 末尾窗再切分
   │        mm_.SetQuantScalar/Vector + Iterate（硬件反量化）
   │
   ├──► IterateBatch (ITERATE_BATCH[_NO_BATCH_OUT]):
   │      ASWTilingDataParams → IterBatchKernel → CalcMmWithBatch
   │        4 级 batch 广播，L0C 感知的 nBatchOutNum
   │        mm_.SetBatchNum + IterateBatch
   │
   └──► BackwardCompatible (CUSTOM_BACKWARD_COMPATIBLE):
          WeightQuantBatchMatmulV2TilingData → WeightQuantBatchMatmulV2CustomWeightNzKernel
            A16W8 NZ 旧路径（c0Size=32，无 bias），priority 11 兜底
```

---

## 10. 关键调优参数速查

### 10.1 基本块范围

| 参数 | 值 | 来源 |
|---|---|---|
| `BASE_BLOCK_MIN` / `BASE_BLOCK_MAX` | 96 / 512 | `basic_block_table.h` |
| `BASE_MN_LIMIT` / `BASE_MK_LIMIT` | 65536 / 16384 | `basic_block_table.h` |
| `M_MAX_SIZE` / `M_MAX_SIZE_WITH_BIAS_QUANT` | 256 / 240 | `adaptive_split_tiling.cpp` |
| `l1NMaxSize_` | 950: 256；910_55 transB: 128 | `adaptive_split_tiling.cpp` |
| `A_L1_MAX_SIZE` | 256 KB（240 KB 有 bias/INT8 输出） | `adaptive_split_tiling.cpp` |
| `L1_MAX_SIZE` | 512 KB（496 KB 有 bias/INT8 输出） | `adaptive_split_tiling.cpp` |
| `MIN_CORE_DIM` | 28 | `basic_block_tiling.cpp`（A16W4 比较器） |
| `MIN_A1_MTE2_LOAD_SIZE` | 32 KB | `basic_block_tiling.cpp`（A 优先比较器） |
| `A16W4_MAX_BL1_SIZE_NZ` | 96 KB | `basic_block_tiling.cpp`（W4 NZ 校验） |
| `A16W4_MAX_BUB_ELEM_SIZE_NZ` / `_ND` | 24 KB / 32 KB | `basic_block_tiling.cpp`（GetBaseK per-group） |
| `NK_ALIGN_SIZE` | 64 | `reg_base_tiling.cpp`（B 对齐） |
| `SUPPORTED_GROUP_SIZE` | {32,64,128,256} | `adaptive_split_tiling.cpp`（PER_GROUP NZ INT4） |
| `BASE_K_LIST` | {256,128,64,32,16} | `basic_block_tiling.cpp` |

### 10.2 优先级

| 优先级常量 | 值 | 模板 |
|---|---|---|
| `ASW_PRIORITY` | 10 | ASW |
| `ITERBATCH_PRIORITY` | 9 | IterBatch |
| `ANTI_REG_PRIORITY` | 8 | RegBase |
| `ADAPTIVE_SPLIT_PRIORITY` | 7 | Adaptive Split |
| `CUSTOM_DEPRECATED_PRIORITY` | 11 | BackwardCompatible |

### 10.3 Workspace

所有模板申请单个 16 MB workspace（ASC 最小值）；RegBase 额外加 `cubeNumBlocksN * cubeNumBlocksM * sizeof(uintptr_t)` 用于每核指针存储。

---

## 11. 附录：arch35 文件索引

### 11.1 Host 侧 Tiling（`op_host/op_tiling/arch35/`）

| 文件 | 作用 |
|---|---|
| `weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}` | 基本块求解器（RegBase 库代码） |
| `weight_quant_batch_matmul_v2_basic_block_table.h` | V100 预计算基本块表（constexpr） |
| `weight_quant_batch_matmul_v2_adaptive_split_tiling.{h,cpp}` | Adaptive Split 模板（N-first） |
| `weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.{h,cpp}` | ASW 模板 |
| `weight_quant_batch_matmul_v2_iterbatch_tiling.{h,cpp}` | IterBatch 模板 |
| `weight_quant_batch_matmul_v2_reg_base_tiling.{h,cpp}` | RegBase 模板 |
| `backward_compatible/weight_quant_batch_matmul_v2_tiling_custom_backward_compatible.{h,cpp}` | 旧算子兼容模板（A16W8 NZ，c0Size=32，详见 §4.8） |

### 11.2 Kernel 侧（`op_kernel/arch35/`）

| 文件 | 作用 |
|---|---|
| `weight_quant_batch_matmul_v2.cpp` | kernel 入口，按 SUB_ALGORITHM 分派 |
| `weight_quant_batch_matmul_v2_arch35_tiling_data.h` | arch35 TilingData 结构 |
| `weight_quant_batch_matmul_v2_arch35_tiling_key.h` | arch35 TilingKey 字段与特化表 |
| `tool_arch35.h` | 共享常量与工具（对齐、2D 拷贝、同步标志） |
| `weight_quant_batch_matmul_v2_reg_base.h` | RegBase kernel（Process 主循环） |
| `weight_quant_batch_matmul_v2_reg_base_common.h` | RegBase 完整实现（L1/UB 管理、VCV 流水线） |
| `weight_quant_batch_matmul_v2_vf.h` | 矢量反量化微核（按 groupSize 特化） |
| `weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | ASW kernel |
| `weight_quant_batch_matmul_v2_asw_block.h` | ASW 块调度器（滑窗 + 蛇形 + 末尾再切） |
| `weight_quant_batch_matmul_v2_iterbatch.h` | IterBatch kernel |
| `weight_quant_batch_matmul_v2_iterbatch_block.h` | IterBatch 块调度器（4 级 batch 广播） |
| `cmct_convertor.h` | CMCT 桥接（N-first 路径） |

### 11.3 n_first 子目录（`op_kernel/arch35/n_first/`）

| 文件 | 作用 |
|---|---|
| `basic_block_config.h` | UB 布局与 VF 标准单元编译期配置 |
| `weight_quant_batch_matmul_v2_basic_block_controller.h` | 多核驱动（三段 N 切分） |
| `weight_quant_batch_matmul_v2_basic_block.h` | AIV/AIC 协调层 |
| `weight_quant_batch_matmul_v2_cube_compute.h` | 立方体引擎（MatmulImpl 封装） |
| `weight_quant_batch_matmul_v2_vec_compute.h` | 矢量引擎（反量化 + UB→L1） |
| `basic_block_vf_nd.h` | ND 格式反量化微核 |
| `basic_block_vf_nz.h` | NZ 格式反量化微核 |
| `basic_block_vf_mx.h` | MX（FP4+E8M0）反量化微核 |
| `weight_quant_batch_matmul_v2_vcv_basic_block.h` | VCV 流水线（int8 立方体 + Y 反量化） |
| `anti_quant_y_vf.h` | Y 输出反量化微核 |

---

## 12. 总结

arch35 的 Tiling 是一套**多策略、优先级有序的分派系统**：

1. **分派**：先按 `supportMmadS8S4` 二分（FixPipe 反量化 vs 矢量反量化），再按 `NpuArch::DAV_3510` 选注册表，最后按优先级 + `IsCapable` 选模板。
2. **核间切分**：统一 2-D `(cubeNumBlocksM × cubeNumBlocksN)`，K 不在核间切分。基本块求解器枚举 2 的幂全核切分，失败则回退非全核（0.8× 剪枝）。
3. **核内切分**：三级——核网格 → L1 基本块 (`baseM×baseN×baseK` + `stepKa/stepKb` 多缓冲) → UB 矢量 tile (`nBub×kBub` / VF 标准单元)。
4. **Cube-bound vs MTE2-bound**：基本块求解器的核心二分。cube-bound 解（无尾或高 BW 比例尾）优先；若无有效 L1 切分，则按 6 级 dtype 特化比较器链排序 MTE2-bound 解。
5. **ND vs NZ vs MX**：贯穿所有决策——UB 加载核算、BL1/BUB 尺寸、尾切有效性、比较器选择（ND 用 `bL1LoadSize`，NZ 用 `bubLoadSize`）、N 轴切分粒度（NZ 按 `n/16`）。
6. **VCV 流水线**：AIV 反量化 weight → L1，AIC 立方体 MMAD → L0C/GM，ping-pong 缓冲 + 跨核标志并行。int8 输出路径增加第二矢量阶段做 Y 反量化。
7. **TilingKey**：15 字段、36 bit，编码完整 (socVersion, algorithm, subAlgorithm, Mte2Configuration, transpose, antiquantType, dtypes) 元组，供构建系统实例化匹配的 kernel 特化（约 27 个有效特化）。
8. **两套同步常量**：`tool_arch35.h` 的全局 `SYNC_AIV_AIC_FLAG=8/SYNC_AIC_AIV_FLAG=9` 用于 `n_first/` 与 VCV 路径；`reg_base_common.h` 局部重定义 `SYNC_AIV_AIC_FLAG=2` 并用 flag 1/2 区分方向（详见 §7.3）。
9. **BackwardCompatible 兜底**：优先级 11 最低，仅 A16W8 NZ + `c0Size=32` + 无 bias，对旧算子做兼容。
