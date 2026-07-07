# arch35 平台 RegBase 基线（Anti-Reg SCSC）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上的 **RegBase 基线路径**（Tiling Key 子算法 `WQBMMV2_SUB_ALGO_ANTI_REG_SCSC = 5`）。RegBase 是 arch35 上**完全自管 L0/L1 驱动**的矢量核软件反量化路径，是 PerGroup 反量化场景的主路径，也是理解「AIV 反量化 → AIC 矩阵乘」协同流水线的最典型范例。
>
> 相关源码位置：
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h`：RegBase 主循环 `Process`
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 完整实现（L1/UB 管理、反量化流水、跨核同步，2296 行）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h`：RegBase PerGroup 反量化 9 个微核
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：`WeightQuantBatchMatmulV2RegBaseTilingDataParams` 结构
> - `op_kernel/arch35/tool_arch35.h`：平台常量与工具函数
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.{h,cpp}`：Host 侧 tiling 求解与注册

---

## 1. 路径定位与设计目标

### 1.1 路径概览

RegBase（`ANTI_REG_SCSC`）是 arch35 上五条 Tiling 路径之一，属于**矢量核软件反量化**算法族（`WQBMMV2_ALGO_VECTOR_ANTIQUANT`）。其核心思想是：AIV（矢量核）在 UB 内把低比特 weight 反量化为 FP16/BF16，再经 MTE3 搬到 L1，供 AIC（立方体核）消费做 FP16×FP16→FP32 的矩阵乘。

| 属性 | 值 |
|---|---|
| Tiling Key 子算法 | `WQBMMV2_SUB_ALGO_ANTI_REG_SCSC` (5) |
| 反量化算法 | 矢量核软件反量化（`WQBMMV2_ALGO_VECTOR_ANTIQUANT` = 0） |
| 任务类型 | `KERNEL_TYPE_MIX_AIC_1_2`（1 AIC + 2 AIV 子核） |
| 注册优先级 | 8（`ANTI_REG_PRIORITY`，`reg_base_tiling.cpp:45,367`） |
| 注册架构 | `NpuArch::DAV_3510`（基础路径，非 s8s4） |
| 反量化粒度 | **仅 PerGroup** |
| weight dtype | INT4 / FP4 / INT8 |
| weight 格式 | ND / FRACTAL_NZ |
| SOA 依赖 | `Intrinsic_data_move_l12bt bf16`（L1→BT 的 BF16 搬移） |

### 1.2 与其他路径的关系

RegBase 是 arch35 上**唯一完全自管 L0/L1 驱动**的矢量核反量化路径。其他矢量核路径（N-first BasicBlock、CMCT）依赖库托管或 CMCT 框架管理 L1/L0，而 RegBase 直接通过 `MatmulImpl` 对象与显式 ping-pong 缓冲控制 L1→L0→MMAD 全流程：

| 路径 | L1/L0 驱动 | 反量化粒度 | AIV 协同 | 适用场景 |
|---|---|---|---|---|
| **RegBase** | 自管（`MatmulImpl`） | 仅 PerGroup | 双子核 N/K 切分 | INT4/INT8/FP4 的 ND/NZ + PerGroup |
| N-first BasicBlock | 库托管 | 全粒度 | 单/双子核 | 通用矢量核反量化 |
| CMCT | CMCT 框架 | 全粒度 | `SUB_BLOCK_NUM=2` | 尾块重切分 |
| ASW / IterBatch | AIC 自管 | PerTensor/PerChannel | AIV 不参与 | FixPipe 硬件反量化 |

### 1.3 设计目标

1. **PerGroup 专精**：RegBase 的反量化计算函数仅处理 `PER_GROUP`，对 PerTensor/PerChannel 直接 return 或走 no-op（`reg_base_common.h:904-906, 1506-1508`）。PerTensor/PerChannel/MX 由 include 的 `n_first/basic_block_vf_*.h` 微核承担。
2. **完全自管流水线**：直接控制 AL1/BL1/Bias 的 ping-pong 缓冲、L1→L0 的 `SetTensorA/B`、MMAD 的 `Iterate`，实现 AIV 反量化与 AIC 矩阵乘的深度流水。
3. **多缓冲深度掩盖**：支持 AL1 1/2/4 buffer、BL1 1/2/4 buffer，在 A16W4 NZ 场景启用 4 buffer 实现最深流水。
4. **双子核并行**：2 个 AIV 子核可在 N 或 K 方向切分同一 BL1 buffer，最大化矢量核算力利用。

---

## 2. 类结构与模板参数

### 2.1 两层类继承

RegBase 路径由两层类组成：

```
WeightQuantBatchMatmulV2RegBaseCommonKernel   (reg_base_common.h)  // 完整实现
        ▲
        │
WeightQuantBatchMatmulV2RegBaseKernel         (reg_base.h)         // 主循环入口
```

### 2.2 模板参数

```cpp
template <typename xType, typename wType, typename biasType, typename yType,
          bool aTrans, bool bTrans, bool hasAntiQuantOffset,
          QuantType antiQuantType, bool weightNz = false>
class WeightQuantBatchMatmulV2RegBaseCommonKernel;
```

| 参数 | 含义 | 取值 |
|---|---|---|
| `xType` | 左矩阵 A 的数据类型 | FP16 / BF16 |
| `wType` | 右矩阵 weight 的数据类型 | INT8 / INT4 / FP4 |
| `biasType` | bias 数据类型 | FP16 / BF16 / float |
| `yType` | 输出数据类型 | FP16 / BF16 |
| `aTrans` | A 是否转置 | 恒 false（`CheckTempLimit` 禁止 transA） |
| `bTrans` | B 是否转置 | true / false |
| `hasAntiQuantOffset` | 是否有反量化 offset | true / false |
| `antiQuantType` | 反量化粒度 | 恒 `PER_GROUP`（3） |
| `weightNz` | weight 是否 NZ 格式 | true / false |

### 2.3 编译期常量

类内 `static constexpr` 定义的编译期常量（`reg_base_common.h:434-450`）：

| 常量 | 值 | 含义 |
|---|---|---|
| `FLAG_ID_MAX` | 16 | flag 通道扩展基数（ping/pong 偏移） |
| `L1_BUFFER_SIZE` | 512 * 1024 | L1/TSCM 总容量（512KB） |
| `L1_BUFFER_HALF_SIZE` | 256 * 1024 | L1 半区容量（256KB） |
| `SINGLE_BUFFER` | 1 | 单缓冲 |
| `SYNC_AIV_AIC_FLAG` | 2 | **覆盖** `tool_arch35.h` 的 8 |
| `SYNC_MODE4` | 4 | 跨核同步模式 |
| `VEC_MAX_ELEM_B16` | `VECTOR_REG_WIDTH / sizeof(xType)` | B16 寄存器元素数（128） |
| `BLOCK_CUBE_INT4` | `BLOCK_CUBE >> 1` = 8 | 4-bit 类型的 C0 |
| `BLOCK_NUM_REG` | `VECTOR_REG_WIDTH / ONE_BLK_SIZE` | 寄存器 block 数（8） |
| `MAX_AL1_BUF_NUM` | `GetMaxAL1BufNum<DTYPE_WEIGHT>()` | AL1 最大 buffer 数 |
| `MAX_BL1_BUF_NUM` | `GetMaxBubOutBufNum<...>()` | BL1 最大 buffer 数 |
| `USE_VSSTB` | 见下 | 是否使用 VSSTB 搬运指令 |
| `IS_4BIT_WEIGHT` | `Is4BitWeight<wType>()` | 是否 4-bit weight |
| `L1_4BUFFER` | `IS_4BIT_WEIGHT && weightNz` | 是否启用 L1 4-buffer |

### 2.4 编译期缓冲数决策

`GetMaxAL1BufNum`（`reg_base_common.h:71-81`）与 `GetMaxBubOutBufNum`（`:83-105`）在编译期按 dtype/格式/转置决定最大缓冲数：

**AL1 最大 buffer 数**：

| 条件 | `MAX_AL1_BUF_NUM` |
|---|---|
| `IS_4BIT_WEIGHT && weightNz`（W4/W4FP NZ） | 4 |
| 其他（W8/W4 ND） | 2 |

**BL1 最大 buffer 数**（`MAX_BL1_BUF_NUM`）：

| weight dtype | 格式/转置 | buffer 数 |
|---|---|---|
| int4b_t / fp4 | NZ | 4 |
| int4b_t / fp4 | ND | 2 |
| int8_t | ND + PER_GROUP | 2 |
| int8_t | bTrans | 2 |
| int8_t | !bTrans（其他） | 4 |

> 运行时 `Init`（`:550-558`）对非 `L1_4BUFFER` 场景将 `al1pingpong_`/`bl1pingpong_` clamp 到 2。

---

## 3. TilingData 结构

### 3.1 `WeightQuantBatchMatmulV2RegBaseTilingDataParams`

定义于 `weight_quant_batch_matmul_v2_arch35_tiling_data.h:25-41`，采用 `#pragma pack(push, 8)` 8 字节对齐：

```cpp
struct WeightQuantBatchMatmulV2RegBaseTilingDataParams {
    uint8_t  cubeNumBlocksN;        // N 方向立方体核数
    uint8_t  cubeNumBlocksM;        // M 方向立方体核数
    uint8_t  vecCoreParallel;       // 矢量核是否完全并行（0/1）
    uint8_t  reserve1;              // 预留对齐
    uint16_t AL1Pingpong;           // AL1 ping-pong 缓冲数（1/2/4）
    uint16_t BL1Pingpong;           // BL1 ping-pong 缓冲数（1/2/4）
    uint64_t kSize;                 // 全问题 K 维度
    uint64_t nSize;                 // 全问题 N 维度
    uint64_t groupSize;             // PerGroup 分组大小（沿 K 轴）
    uint64_t mSize;                 // 全问题 M 维度
    uint64_t nBubSize;              // UB 内 weight tile 的 N 尺寸
    uint64_t kBubSize;              // UB 内 weight tile 的 K 尺寸
    AscendC::tiling::TCubeTiling matmulTiling;  // 标准立方体 tiling
};
```

### 3.2 `TCubeTiling` 关键字段

`matmulTiling`（`TCubeTiling`）是 AscendC 标准立方体 tiling 结构，RegBase 用到的关键字段：

| 字段 | 含义 | RegBase 设置 |
|---|---|---|
| `M` / `N` / `Ka` / `Kb` | 全问题维度 | `M=mSize`, `N=nSize`, `Ka=Kb=kSize` |
| `baseM` / `baseN` / `baseK` | 基本块尺寸 | 由 BasicBlockTiling 求解 |
| `singleCoreM` / `singleCoreN` / `singleCoreK` | 单核维度 | `stepM·baseM` / `stepN·baseN` / `stepKa·baseK` |
| `stepM` / `stepN` / `stepKa` / `stepKb` | L1 步进 | 由 L1 tiling 求解 |
| `dbL0A` / `dbL0B` / `dbL0C` | L0 双缓冲 | L0A=L0B=2；L0C 由容量决定 |
| `depthA1` / `depthB1` | L1 深度 | `A1BufferNum·stepM·stepKa` / `B1BufferNum·stepN·stepKb` |
| `iterateOrder` | 迭代顺序 | `ORDER_M`(0) 或 `ORDER_N`(1) |
| `isBias` | 是否有 bias | 取自 `matmulInfoPtr_->hasBias`（`SetMatmulTiling:233`）；但 Tiling Key 中 `hasBias` 硬编码 `false`（`GetTilingKey:144`），故当前编译期特化均不带 bias |
| `shareL1Size` | bias 共享 L1 空间 | `hasBias` 时为 `stepN·baseN·biasSize`（`SetMatmulTiling:236`）；否则 0 |

---

## 4. Host 侧 Tiling 求解

### 4.1 类结构与注册

Host 侧 tiling 由 `WeightQuantBatchMatmulV2RegBase`（继承 `WeightQuantBatchMatmulV2Tiling`）实现（`reg_base_tiling.h`）：

```cpp
class WeightQuantBatchMatmulV2RegBase : public WeightQuantBatchMatmulV2Tiling {
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
private:
    void SetBubTiling();
    void SetAdditionalParam();
    void GetBubTilingA16W4NZ(...) const;
    void GetBubTilingA16W4ND(...) const;
    void GetBubTilingA16W8NDPerGroup(...) const;
    void SetMatmulTiling();
    WeightQuantBatchMatmulV2BasicBlockTiling tilingSolver_;  // 基本块求解器
};
```

注册（`reg_base_tiling.cpp:366-367`）：

```cpp
REGISTER_TILING_TEMPLATE_WITH_ARCH(WeightQuantBatchMatmulV2, WeightQuantBatchMatmulV2RegBase,
                                   static_cast<int32_t>(NpuArch::DAV_3510), ANTI_REG_PRIORITY);  // 优先级 8
```

### 4.2 IsCapable 能力判定

`IsCapable`（`reg_base_tiling.cpp:50-87`）的拒绝条件：

| 拒绝条件 | 原因 |
|---|---|
| `socVersion == ASCEND910_55` | RegBase 仅在 V100（DAV_3510 基础）上运行 |
| NZ 格式且 `c0Size != 16` | RegBase 的 NZ 路径要求 C0=16 |
| `antiQuantType != PER_GROUP` | RegBase **仅支持 PerGroup** |
| weight dtype ∉ {INT4, FP4, INT8} | 仅支持这三种 weight 类型 |
| `cDtype == INT8` | 不支持 INT8 输出 |
| `antiQuantScaleDtype == UINT64` | UINT64 scale 用于 FixPipe 路径，RegBase 不支持 |

### 4.3 DoOpTiling 求解流程

`DoOpTiling`（`reg_base_tiling.cpp:89-123`）流程：

1. **填充维度**：`kSize`/`nSize`/`mSize` 取自 `matmulInfoPtr_`。
2. **构造 PlatformParam**（V100 常量，`reg_base_tiling.cpp:98-101`）：

   | 参数 | 值 | 含义 |
   |---|---|---|
   | `aicNum` | `compileInfoPtr_->aicNum` | AIC 核数 |
   | `vecNum` | `compileInfoPtr_->aicNum` | 矢量核数（当前复用 aicNum） |
   | `ubSize` | `UB_SIZE_V100` = 248 * 1024 | UB 容量（248KB，框架暂限） |
   | `l1Size` | `compileInfoPtr_->l1Size` | L1/TSCM 容量（512KB） |
   | `l0aSize` | `L0A_SIZE_V100` = 64 * 1024 | L0A 容量（64KB） |
   | `l0bSize` | `L0A_SIZE_V100` = 64 * 1024 | L0B 容量（复用 L0A 常量，64KB） |
   | `l0cSize` | `L0C_SIZE_V100` = 256 * 1024 | L0C 容量（256KB） |
   | `cacheLine` | `CACHE_LINE_V100` = 256 | cache line |
   | `minCacheLine` | `MIN_CACHE_LINE_V100` = 128 | 最小 cache line |
   | `frequency` | `FREQUENCY_v100` = 1.6 | 频率（GHz） |
   | `hbmBw` | `HBM_BW_V100` = 1.6 | HBM 带宽 |
   | `l2Bw` | `L2_BW_V100` = 5.4 | L2 带宽 |

3. **调用基本块求解器** `tilingSolver_.GetBasicBlockTiling()`（见 §4.5）求出 `(baseM, baseN, baseK, mDim, nDim, stepKa, stepKb, A1BufferNum, B1BufferNum)`。
4. **`SetMatmulTiling()`**：翻译成 `TCubeTiling`（见 §4.4）。
5. **`SetBubTiling()`**：计算 BUB 子块尺寸（见 §4.6）。
6. **`SetAdditionalParam()`**：决定 `vecCoreParallel`（见 §4.7）。

### 4.4 SetMatmulTiling

`SetMatmulTiling`（`reg_base_tiling.cpp:198-244`）将求解器结果翻译为 `TCubeTiling`：

```cpp
tilingData_->cubeNumBlocksM = tilingRes.mDim;
tilingData_->cubeNumBlocksN = tilingRes.nDim;
tilingData_->matmulTiling.M = tilingRes.mSize;       // 全问题 M
tilingData_->matmulTiling.N = tilingRes.nSize;       // 全问题 N
tilingData_->matmulTiling.Ka = tilingRes.kSize;      // A 的 K = 全问题 K
tilingData_->matmulTiling.Kb = tilingRes.kSize;      // B 的 K = 全问题 K
tilingData_->matmulTiling.singleCoreM = stepM * baseM;   // 单核 M 维度
tilingData_->matmulTiling.singleCoreK = stepKa * baseK;  // 单核 K 维度
tilingData_->matmulTiling.singleCoreN = stepN * baseN;   // 单核 N 维度
tilingData_->matmulTiling.baseM = tilingRes.basicBlock.baseM;
tilingData_->matmulTiling.baseN = tilingRes.basicBlock.baseN;
tilingData_->matmulTiling.baseK = tilingRes.basicBlock.baseK;
tilingData_->matmulTiling.dbL0A = DB_BUFFER;  // L0A 恒双缓冲
tilingData_->matmulTiling.dbL0B = DB_BUFFER;  // L0B 恒双缓冲
// L0C 双缓冲当 baseM·baseN·sizeof(float)·2 ≤ 256KB 否则单缓冲
int32_t dbL0C = (baseM * baseN * sizeof(float) * DB_BUFFER <= L0C_SIZE_V100) ? DB_BUFFER : 1;
tilingData_->matmulTiling.dbL0C = dbL0C;
tilingData_->matmulTiling.depthA1 = A1BufferNum * stepM * stepKa;  // L1 A 深度
tilingData_->matmulTiling.depthB1 = B1BufferNum * stepN * stepKb;  // L1 B 深度
tilingData_->matmulTiling.iterateOrder = tilingRes.l1Param.iterateOrder;  // ORDER_M 或 ORDER_N
tilingData_->matmulTiling.isBias = static_cast<int32_t>(matmulInfoPtr_->hasBias);  // 非 TilingKey 的 hasBias
tilingData_->matmulTiling.shareL1Size = hasBias ? (stepN * baseN * biasSize) : 0;
tilingData_->matmulTiling.shareL0CSize = 0;
tilingData_->AL1Pingpong = tilingRes.l1Param.A1BufferNum;
tilingData_->BL1Pingpong = tilingRes.l1Param.B1BufferNum;
tilingData_->groupSize = matmulInfoPtr_->groupSize;
```

> **注意**：`isBias` 取自 `matmulInfoPtr_->hasBias`（真实值），但 `GetTilingKey` 中 `hasBias` 硬编码 `false`（§4.8），故当前编译期特化均不带 bias。Kernel 侧 `GetBiasL1`/`SetBias`/`InitBiasL1Buffer` 均检查 `isBias`，为后续 bias 支持预留。

### 4.5 基本块求解器 BasicBlockTiling

RegBase 内部调用 `WeightQuantBatchMatmulV2BasicBlockTiling`（`basic_block_tiling.{h,cpp}`）作为库代码（非注册模板），求解 M/N/K 切分与 L1/L0 参数。

**预计算表**（`basic_block_table.h`）：编译期 `constexpr` 生成 V100 平台的基本块候选表 `(baseM, baseN, baseK, mte2BW, mte2MinBW, mte2BWRatio, mte2TailBWRatio)`。两张表：A16W8（`baseM` 起 96）与 A16W4（`baseM` 起 48，4-bit weight 占用减半）。

**主决策流程** `GetBasicBlockTiling()`：

1. 枚举全核切分 `mDim ∈ {1,2,4,8,16,32}`，`nDim = 32/mDim`；
2. 对每个 `(mDim, nDim)`，遍历表分类为 cube-bound（无尾块 / M 尾 / N 尾 / L 形尾）；
3. `GetFinalResult()`：若有 cube-bound，按核多 > 无尾 > 高 BW 比例排序，对胜者跑 `DoL1Tiling` 枚举 `(stepKa, stepKb)`；
4. 按 MTE2 带宽排序取最优；全核枚举失败则回退 `GetDefaultBasicBlockTiling()`。

**缓冲数规则**（`GetL1Param`）：
- per-group：`A1BufferNum ≤ 4`（仅 NZ W4）或 `≤ 2`；`B1BufferNum ≤ 4`；
- 当 `singleM/baseM == 1` 且 `stepKMax ≤ bufMax`：`A1BufferNum = 1`，强制 `stepKa = stepKMax`（A 全加载）；
- 3 缓冲不使用：`a1BufferNum==3 → 2`，`b1BufferNum==3 → 2`。

### 4.6 BUB 子切分 SetBubTiling

`SetBubTiling`（`reg_base_tiling.cpp:183-196`）按 dtype/布局分派到三个函数，计算 UB 内 weight tile 的 `(nBubSize, kBubSize)`：

| 场景 | nBubSize | kBubSize |
|---|---|---|
| **A16W8 ND per-group, transB** | `CeilDiv(nBl1, 2)` | `CeilAlign(kBl1, blockAlign)` |
| **A16W8 ND per-group, !transB** | `CeilAlign(nBl1, blockAlign)` | kBl1>gs: `CeilDiv(kBl1/gs, 2)·gs`；否则 `CeilDiv(kBl1, 2)` |
| **A16W4 NZ, nBl1>16** | `CeilAlign(CeilDiv(nBl1, 2), 16)` | `kBl1` |
| **A16W4 NZ, nBl1≤16** | `nBl1` | kBl1>gs: `CeilDiv(CeilDiv(kBl1,gs),2)·gs`；否则 `CeilDiv(kBl1/32,2)·32` |
| **A16W4 ND, transB** | `CeilDiv(nBl1, 2)` | `CeilAlign(kBl1, blockAlign)`；当 `gs>64 && gs%64>0 && kBub>gs` 时 `kBub=max(kBub, gs+96)` |
| **A16W4 ND, !transB** | `CeilAlign(nBl1, blockAlign)` | 同 A16W8 ND !transB |

> 其中 `gs = groupSize`，`blockAlign = GetBlockAlignSizeByDataType(bDtype)`，`GROUP_ALIGN_SIZE=32`。A16W4 ND transB 的 `gs+96` 是跨组计算保护——在 NK 且 gs 非 64 对齐场景，跨界计算长度为 96，需保证内轴长度 ≥ gs+96（对应微核 `AntiquantW4Pergroup32OddNK` 的 `CROSS_LEN=96`，`reg_base_common.h:1305`）。

### 4.7 vecCoreParallel 决策

`SetAdditionalParam`（`reg_base_tiling.cpp:323-337`）：

```cpp
tilingData_->vecCoreParallel = 0;
if (B1BufferNum == 1 &&                              // BL1 单缓冲
    CeilDiv(singleK, kBubSize) == 2 &&               // K 恰好切 2 块
    nBubSize == singleN) {                            // N 不切
    tilingData_->vecCoreParallel = 1;                 // 矢量与立方体完全并行
}
```

`vecCoreParallel=1` 时，2 个 AIV 子核各处理 K 的一半，与 AIC 完全并行，无需互相等待。

### 4.8 GetTilingKey

`GetTilingKey`（`reg_base_tiling.cpp:125-151`）构造 16 字段 Tiling Key：

```cpp
socVersionType = (socVersion == ASCEND910_55) ? WQBMMV2_SOC_ASCEND910_55
                                              : WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16;  // 2
algorithm = WQBMMV2_ALGO_VECTOR_ANTIQUANT;      // 0
subAlgorithm = WQBMMV2_SUB_ALGO_ANTI_REG_SCSC;  // 5
hasBias = false;                                 // 硬编码
isBiasFp32 = (biasDtype == DT_FLOAT);            // 保留类型信息
isWeightNz = (bFormat == FORMAT_FRACTAL_NZ);
```

> 注意：Tiling Key 中 `hasBias` 硬编码 `false`（决定编译期特化），但 `TCubeTiling.isBias` 取 `matmulInfoPtr_->hasBias` 真实值（§4.4），`isBiasFp32` 也取实际值——为后续 bias 支持预留类型位与运行时逻辑。

### 4.9 Workspace

```cpp
workspaceSize_ = 16 * 1024 * 1024;  // 16MB（ASC 最小值）
workspaceSize_ += cubeNumBlocksN * cubeNumBlocksM * sizeof(uintptr_t);  // 每核指针存储
```

---

## 5. Kernel 主循环 Process

### 5.1 Process 函数

RegBase 的主循环定义于 `reg_base.h:36-60`，是整个路径的调度核心：

```cpp
__aicore__ inline void Process() {
    uint16_t usedCoreNum = this->tiling_->cubeNumBlocksM * this->tiling_->cubeNumBlocksN;
    if (this->curBlockIdx_ >= usedCoreNum) {
        return;  // 超出核数的核直接返回
    }

    AscendC::TEventID eventIdsMte1ToMte2[MAX_AL1_BUF_NUM];
    AscendC::TEventID biasEventIdsMte1ToMte2[DOUBLE_BUFFER];
    this->InitSync(eventIdsMte1ToMte2, biasEventIdsMte1ToMte2);  // 预通知 AIV 所有 BL1 slot
    while (this->IterMatmulOut()) {                              // 外层 M/N 块循环
        for (int32_t kFactorIdx = 0; kFactorIdx < this->kSingleCoreIterNum_; kFactorIdx++) {
            this->GetAL1(kFactorIdx, eventIdsMte1ToMte2);        // AIC: GM → AL1 (ND2NZ)
            this->GetBL1(kFactorIdx);                            // AIV: 反量化 → BL1; AIC: WaitForVector
            this->GetBiasL1(kFactorIdx, biasEventIdsMte1ToMte2); // AIC: GM → BiasL1
            this->IterateMatmul(kFactorIdx);                     // AIC: SetTensorA/B + Iterate
            this->PostProcess(kFactorIdx, ...);                  // ping-pong 推进 + NotifyVector
        }
        this->GetTensorC();                                      // AIC: L0C → GM
    }
    this->EndSync(...);                                          // 排空 flag
}
```

### 5.2 AIC 与 AIV 的分工

同一份代码在 AIC 与 AIV 上**条件编译**执行不同逻辑（`if ASCEND_IS_AIC` / `if ASCEND_IS_AIV`）：

| 步骤 | AIC（立方体核） | AIV（矢量核） |
|---|---|---|
| `GetAL1` | GM→AL1（ND2NZ 搬运） | no-op（`if ASCEND_IS_AIC` 守卫） |
| `GetBL1` | `WaitForVector`（等 AIV 写完 BL1） | `CopyUb2L1` → `VectorProcess`（反量化→BL1） |
| `GetBiasL1` | GM→BiasL1 搬运 | no-op |
| `IterateMatmul` | `SetOrgShape` + `SetTensorA/B` + `SetBias` + `Iterate` | no-op |
| `GetTensorC` | L0C→GM 输出 | no-op |
| `PostProcess` | ping-pong 推进 + `NotifyVector` | BL1 buffer idx 推进 |

### 5.3 三级迭代结构

```
Level 1  控制器（多核）：cubeNumBlocksM × cubeNumBlocksN 核网格
         curBlockIdx_ → mDimIdx_ = curBlockIdx_ % cubeNumBlocksM
                       → nDimIdx_ = curBlockIdx_ / cubeNumBlocksM
         IterMatmulOut(): 按 iterateOrder 遍历单核内 baseM × baseN 块
                          curML0Idx_ ∈ [0, mIter_), curNL0Idx_ ∈ [0, nIter_)

Level 2  K 轴循环：kFactorIdx ∈ [0, kSingleCoreIterNum_)
          kSingleCoreIterNum_ = CeilDiv(kSize, Min(kAL1Size_, kBL1Size_))
          kAl1Factor_ = CeilDiv(maxKL1, kBL1Size_)  // AL1 每 kAl1Factor_ 拍加载一次
          kBl1Factor_ = CeilDiv(maxKL1, kAL1Size_)  // BL1 每 kBl1Factor_ 拍加载一次

Level 3  BL1 反量化流水（AIV）：UB tile 内 MTE2 → V → MTE3 三管道
```

### 5.3.1 IterMatmulOutKNotFullloadNoReuse 迭代推进

`IterMatmulOutKNotFullloadNoReuse`（`reg_base_common.h:1797-1828`）负责外层 M/N 块的推进，返回 `false` 表示单核所有块遍历完成：

```cpp
if (unlikely(isFirstIter_)) {
    curML0Idx_ = 0;  curNL0Idx_ = 0;  isFirstIter_ = false;  // 首次初始化
} else if (iterateOrder == ORDER_N) {   // N 外层：先走 M，M 尽再走 N
    if (++curML0Idx_ >= mIter_) { curML0Idx_ = 0; if (++curNL0Idx_ >= nIter_) return false; }
} else {                                 // M 外层（ORDER_M）：先走 N，N 尽再走 M
    if (++curNL0Idx_ >= nIter_) { curNL0Idx_ = 0; if (++curML0Idx_ >= mIter_) return false; }
}
// 尾块尺寸：最后一个 L0 块使用 tailM_/tailN_，其余用 baseM/baseN
baseUseM_ = (curML0Idx_ + 1 == mIter_) ? tailM_ : baseM;
baseUseN_ = (curNL0Idx_ + 1 == nIter_) ? tailN_ : baseN;
mAL1Len_ = baseUseM_;  nBL1Len_ = baseUseN_;
curML1Idx_ = curML0Idx_;  curNL1Idx_ = curNL0Idx_;
```

> `tailM_`/`tailN_` 在 `InitTilingData` 中计算为 `mSingleCoreSize_ % baseM`（为 0 时回退 `baseM`），处理单核尾核不整除的情况。

---

## 6. 初始化流程

### 6.1 Init

`Init`（`reg_base_common.h:541-573`）完成全部初始化：

```cpp
__aicore__ inline void Init(...) {
    tiling_ = tilingData;
    pipe_ = tPipe;
    // 1. 设置 ping-pong 缓冲数
    if constexpr (L1_4BUFFER) {
        al1pingpong_ = tiling_->AL1Pingpong;
        bl1pingpong_ = tiling_->BL1Pingpong;
        bubpingpong_ = tiling_->BL1Pingpong;
    } else {
        al1pingpong_ = Min(tiling_->AL1Pingpong, 2);  // clamp 到 2
        bl1pingpong_ = Min(tiling_->BL1Pingpong, 2);
        bubpingpong_ = tiling_->BL1Pingpong;
    }
    // 2. 计算核索引
    if ASCEND_IS_AIV {
        curBlockIdx_ = GetBlockIdx() / GetTaskRation();
    } else {
        curBlockIdx_ = GetBlockIdx();
    }
    nDimIdx_ = curBlockIdx_ / tiling_->cubeNumBlocksM;
    mDimIdx_ = curBlockIdx_ % tiling_->cubeNumBlocksM;
    // 3. 初始化 tiling 派生参数
    InitTilingData();
    // 4. 申请 Global Buffer
    UpdateGlobalAddr(...);
    // 5. 申请 L1 Buffer
    InitL1Buffer();
    // 6. 申请 UB Buffer
    InitUbBuffer();
}
```

### 6.2 UpdateGlobalAddr

`UpdateGlobalAddr`（`:458-474`）按核类型申请不同的 Global Buffer：

- **AIC**：`xGlobal_`（x）、`yGlobal_`（y）、`biasGlobal_`（bias）
- **AIV**：`wGlobal_`（weight）、`mulGlobal_`（antiquantScale）、`addGlobal_`（antiquantOffset）

### 6.3 InitTilingData 与 InitL1Params

`InitL1Params`（`:476-512`）计算 L1 相关派生参数：

```cpp
kAL1Size_ = stepKa * baseK;           // AL1 单次 K 载入量
kBL1Size_ = stepKb * baseK;           // BL1 单次 K 载入量
maxKL1 = Max(kAL1Size_, kBL1Size_);
kAl1Factor_ = CeilDiv(maxKL1, kBL1Size_);  // AL1 加载频率因子
kBl1Factor_ = CeilDiv(maxKL1, kAL1Size_);  // BL1 加载频率因子
aL1DataSize_ = baseM * kAL1Size_;
bL1DataSize_ = baseN * kBL1Size_;
singleM = CeilAlign(CeilDiv(mSize, cubeNumBlocksM), 16);
singleN = CeilAlign(CeilDiv(nSize, cubeNumBlocksN), 16);
kSingleCoreIterNum_ = CeilDiv(kSize, Min(kAL1Size_, kBL1Size_));
mBlockOffset_ = mDimIdx_ * singleM;   // M 方向核间偏移
nBlockOffset_ = nDimIdx_ * singleN;   // N 方向核间偏移
```

`InitTilingData`（`:514-539`）进一步计算：

```cpp
mIter_ = CeilDiv(mSingleCoreSize_, baseM);  // 单核 M 块数
nIter_ = CeilDiv(nSingleCoreSize_, baseN);  // 单核 N 块数
biasPingPong_ = Min(nIter_, 2);
fullloadKaIn1Buf_ = (kAL1Size_ >= kSize && al1pingpong_ == 1);  // K 全载单缓冲
if (PER_GROUP && bTrans) {
    groupNum_ = CeilDiv(kSize, groupSize);  // scale/offset 内轴大小
}
```

---

## 7. L1 缓冲布局

### 7.1 L1 总体布局

L1/TSCM 总容量 512KB（`L1_BUFFER_SIZE`），AIC 与 AIV 共享。RegBase 将 L1 划分为 AL1、BL1、BiasL1 三个区域，按 ping-pong 数量有不同的布局方案。

### 7.2 A16W8 / W4-ND 布局（L1_4BUFFER = false）

`InitL1Buffer`（`:689-706`）的 A16W8 分支，BL1 为 1 或 2 buffer：

```
BL1 1 buffer:  | BL1_P0 | AL1_P0 | [AL1_P1] | BIAS_P0 | [BIAS_P1] |
BL1 2 buffer:  | BL1_P0 | BL1_P1 | AL1_P0 | [AL1_P1] | BIAS_P0 | [BIAS_P1] |
```

AL1 的 buffer 数 `al1pingpong_` 决定是否有 `AL1_P1`。Bias 在 AL1 之后。

### 7.3 A16W4-NZ 4-buffer 布局（L1_4BUFFER = true）

A16W4 NZ 场景支持 BL1 与 AL1 各最多 4 buffer。`InitL1Buffer`（`:606-687`）的 4-buffer 布局将 L1 分为两个 256KB 半区，BL1 与 AL1 交错放置：

**BL1 4 buffer + AL1 4 buffer**：
```
L1 (0~256KB):   BL1_P0 | BL1_P2 | AL1_P1 | AL1_P3 | BIAS_P1
L1 (257~512KB): BL1_P1 | BL1_P3 | AL1_P0 | AL1_P2 | BIAS_P0
```

**BL1 4 buffer + AL1 2 buffer**：
```
L1 (0~256KB):   BL1_P0 | BL1_P2 | AL1_P1 | BIAS_P1
L1 (257~512KB): BL1_P1 | BL1_P3 | AL1_P0 | BIAS_P0
```

**BL1 4 buffer + AL1 1 buffer**：
```
L1 (0~512KB):   BL1_P0 | BL1_P2 | AL1_P0 | BL1_P1 | BL1_P3 | BIAS_P0 | BIAS_P1
```

> 交错放置的目的是让 BL1 的 ping/pong 分布在不同 256KB 半区，便于与 AL1 重叠流水。

### 7.4 MatmulImpl 初始化

`InitL1Buffer` 末尾初始化 `MatmulImpl` 对象（`:707-708`）：

```cpp
mmObj_.SetSubBlockIdx(0);
mmObj_.Init(&tiling_->matmulTiling, pipe_);
```

`mmObj_` 的类型定义为（`:318-322`）：

```cpp
using inputXType = MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, aTrans>;
using inputWType = MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, bTrans>;
using outputYType = MatmulType<TPosition::GM, CubeFormat::ND, yType>;
using inputBiasType = MatmulType<TPosition::TSCM, CubeFormat::ND, biasType>;
MatmulImpl<inputXType, inputWType, outputYType, inputBiasType, CFG_MDL> mmObj_;
```

> 注意 A/B 在 L1 中均为 NZ 格式（`CubeFormat::NZ`），A 从 GM 以 ND 格式搬入后由 `CopyND2NZ` 转为 NZ。

---

## 8. UB 缓冲布局

### 8.1 InitUbBuffer

`InitUbBuffer`（`reg_base_common.h:711-801`）仅在 AIV 上执行（`if ASCEND_IS_NOT_AIV { return; }`），申请 weight 输入/输出、scale/offset 的 UB 空间。UB 使用 `TPosition::VECIN`（输入）与 `TPosition::VECOUT`（输出）两个位置。

### 8.2 各场景 UB 布局

**A16W4 NZ（`IS_4BIT_WEIGHT && weightNz`，`:721-733`）**：

```
VECOUT: weightOutUb_   [bubpingpong_ * vecWeightOutSize_]   // 反量化后 FP16
VECIN:  weightInUb_    [bubpingpong_ * vecWeightInSize_]    // 反量化前 INT4 打包
VECIN:  scaleInUb_     [bubpingpong_ * vecScaleOffsetSize_] // PerGroup scale
VECIN:  offsetInUb_    [bubpingpong_ * vecScaleOffsetSize_] // PerGroup offset（可选）
```

`vecWeightInSize_ = CeilAlign(nBubSize, BLOCK_CUBE) * CeilAlign(kBubSize, BLOCK_CUBE)`，`vecWeightOutSize_ = vecWeightInSize_`。

**A16W4 ND（`int4b_t && !weightNz`，`:734-746`）**：

- transB：`vecWeightInSize_ = nBubSize * CeilAlign(kBubSize, ONE_BLK_W_NUM)`，`vecWeightOutSize_ = (CeilAlign(nBubSize, BLOCK_CUBE) + 1) * CeilAlign(kBubSize, 32)`
- !transB：`vecWeightInSize_ = kBubSize * nBubSize`，`vecWeightOutSize_ = (CeilAlign(kBubSize, BLOCK_CUBE) + 1) * nBubSize`

> `+1` 是为 VSSTB 指令预留的额外 32B，避免下一个 32B 落入同一 bank（bank conflict 规避）。

**A16W8 ND per-group（`int8_t && !weightNz && PER_GROUP`，`:747-757`）**：

- transB：`vecWeightOutSize_ = (CeilAlign(nBubSize, BLOCK_CUBE) + 1) * kBubSize`
- !transB：`vecWeightOutSize_ = (CeilAlign(kBubSize, BLOCK_CUBE) + 1) * nBubSize`

**A16W8 通用（`:758-782`）**：

transB 时 `vecPingpong_` 根据 `nBubSize < baseN || kBubSize < kBL1Size_` 动态决定单/双缓冲：

```cpp
vecPingpong_ = (nBubSize < baseN || kBubSize < kBL1Size_) ? DOUBLE_BUFFER : SINGLE_BUFFER;
```

### 8.3 scale/offset UB 布局

PerGroup 场景（`:786-800`）：

- transB：`vecScaleOffsetSize_ = nBubSize * CeilAlign(CeilDiv(kBubSize, groupSize), ONE_BLK_X_NUM)`（N 在外，K 分组在内）
- !transB：`vecScaleOffsetSize_ = CeilDiv(kBubSize, groupSize) * nBubSize`（K 分组在外，N 在内）

---

## 9. AIC 侧数据搬运与计算

### 9.1 GetAL1 —— GM→AL1 ND2NZ 搬运

`GetAL1`（`reg_base_common.h:1840-1877`）仅在 AIC 执行，将 A 矩阵从 GM 以 ND 格式搬入 L1 并转为 NZ：

```cpp
__aicore__ inline void GetAL1(int64_t kFactorIdx, TEventID* eventIdsMte1ToMte2) {
    if ASCEND_IS_AIC {
        if (fullloadKaIn1Buf_) {
            if (kFactorIdx != 0 || curNL0Idx_ != 0) return;  // K 全载时只搬一次
        } else if (kFactorIdx % kAl1Factor_ != 0) {
            return;  // 非 AL1 加载拍
        }
        int64_t kAl1Idx = kFactorIdx / kAl1Factor_;
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[curAL1BufIdx_]);  // 等目标 buffer 可用
        kAL1Offset_ = kAl1Idx * kAL1Size_;
        kAL1Len_ = Min(kSize - kAL1Offset_, kAL1Size_);
        aGmOffset_ = mBlockOffset_ + curML0Idx_ * baseM;
        if (!aTrans) { aGmOffset_ *= Ka; aGmOffset_ += kAL1Offset_; }
        else { aGmOffset_ += kAl1Idx * mSize; }
        CopyND2NZ(curAL1BufIdx_);  // 含 SetFlag/WaitFlag<MTE2_MTE1>
    }
}
```

`CopyND2NZ`（`:803-844`）使用 `Nd2NzParams` 配置 ND→NZ 转换，按 `al1PongFlag` 写入对应 AL1 buffer，并设置 `MTE2_MTE1` 同步事件。

### 9.2 GetBiasL1 —— GM→BiasL1 搬运

`GetBiasL1`（`:1910-1936`）仅在 AIC 且 `isBias` 且 `kFactorIdx == 0` 时执行，按 `biasIdx_` 写入 `biasL1LocalBuf0_/1_`：

```cpp
if (!isBias || kFactorIdx != 0) return;
WaitFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[biasIdx_]);
int64_t biasOffset = nBlockOffset_ + curNL0Idx_ * biasL1DataSize_;
DataCopyPad(biasIdx_ == 0 ? biasL1LocalBuf0_ : biasL1LocalBuf1_, biasGlobal_[biasOffset], ...);
SetFlag<HardEvent::MTE2_MTE1>(biasIdx_ + al1pingpong_);  // bias 事件 id 偏移 al1pingpong_
WaitFlag<HardEvent::MTE2_MTE1>(biasIdx_ + al1pingpong_);
```

### 9.3 IterateMatmul —— AIC 矩阵乘

`IterateMatmul`（`:2123-2129`）委托 `IterateMatmulKNotFullloadNoReuse`（`:2089-2110`）：

```cpp
__aicore__ inline void IterateMatmul(int64_t kFactorIdx) {
    if ASCEND_IS_AIC {
        SetOrgShape();          // 设置原始形状（按 transA/transB 有 4 种组合）
        SetTensorA(kFactorIdx); // 设置 A 操作数（按 curAL1BufIdx_ 选 buffer）
        SetTensorB(kFactorIdx); // 设置 B 操作数（按 curBL1BufIdx_ 选 buffer）
        if (isBias) {
            mmObj_.SetBias(biasIdx_ == 0 ? biasL1LocalBuf0_ : biasL1LocalBuf1_);
        }
        mmObj_.SetTail(baseUseM_, baseUseN_, Min(kAL1Len_, kBL1Len_));
        mmObj_.Iterate(kFactorIdx != 0);  // kFactorIdx != 0 时 accumulate=true
    }
}
```

**SetOrgShape**（`:2002-2023`）：按 `aTrans × bTrans` 四种组合设置 `mmObj_.SetOrgShape(...)`，参数为 `(baseUseM_, baseUseN_/CeilAlign, kAL1Len_/CeilAlign, kBL1Len_, nSize)`。

**SetTensorA**（`:2025-2056`）：计算 AL1 内偏移 `aL1Offset_`，按 `curAL1BufIdx_`（0/1/2/3）选择 `aL1LocalBuf0_/1_/2_/3_`，调用 `mmObj_.SetTensorA`。

**SetTensorB**（`:2058-2087`）：计算 BL1 内偏移 `bL1Offset_`，按 `curBL1BufIdx_`（0/1/2/3）选择 `bL1LocalBuf0_/1_/2_/3_`，调用 `mmObj_.SetTensorB`。

### 9.4 GetTensorC —— L0C→GM 输出

`GetTensorC`（`:2112-2121`）仅在 AIC 执行，将 L0C 累加结果写回 GM：

```cpp
if ASCEND_IS_AIC {
    uint64_t outOffset = (mBlockOffset_ + curML0Idx_ * baseM) * nSize +
                         nBlockOffset_ + curNL0Idx_ * baseN;
    mmObj_.GetTensorC(yGlobal_[outOffset]);
}
```

### 9.5 K 非全载策略

RegBase 的 K 轴加载策略由两个因子控制（`:480-484`）：

```cpp
kAl1Factor_ = CeilDiv(maxKL1, kBL1Size_);  // AL1 每 kAl1Factor_ 拍加载一次
kBl1Factor_ = CeilDiv(maxKL1, kAL1Size_);  // BL1 每 kBl1Factor_ 拍加载一次
```

- 当 `kAL1Size_ != kBL1Size_` 时，AL1 与 BL1 的加载频率不同，较大的那个 K 块复用较小的 K 块数据。
- `fullloadKaIn1Buf_`（`:534`）：当 `kAL1Size_ >= kSize && al1pingpong_ == 1` 时，A 矩阵 K 全载入单 buffer，整个单核计算只搬一次 AL1。

---

## 10. AIV 侧反量化流水

### 10.1 GetBL1 —— AIV 反量化入口

`GetBL1`（`reg_base_common.h:1902-1908`）委托 `GetBL1KNotFullloadNoReuse`（`:1879-1900`）：

```cpp
__aicore__ inline void GetBL1(int64_t kFactorIdx) {
    if (kFactorIdx % kBl1Factor_ != 0) return;  // 非 BL1 加载拍
    int64_t kbl1Idx = kFactorIdx / kBl1Factor_;
    kBL1Offset_ = kbl1Idx * kBL1Size_;
    kBL1Len_ = Min(kSize - kBL1Offset_, kBL1Size_);
    nBL1Offset_ = nBlockOffset_ + curNL1Idx_ * baseN;
    if ASCEND_IS_AIV {
        CopyUb2L1();      // 反量化主逻辑（含 WaitForCube/NotifyCube）
    } else {
        WaitForVector(curBL1BufIdx_);  // AIC 等 AIV 写完 BL1
    }
}
```

### 10.2 CopyUb2L1 —— 双子核切分

`CopyUb2L1`（`:1941-2000`）是 AIV 反量化的核心调度函数，按场景决定 2 个 AIV 子核的切分方式：

**A16W4/W8 ND per-group + transB（`:1947-1956`）**：N 方向切分

```cpp
if (GetSubBlockIdx() == 1) {
    nBL1Offset_ += nBL1Len_ > nBubSize ? nBubSize : 0;
    vecNBL1Len_ = nBL1Len_ > nBubSize ? nBL1Len_ - nBubSize : nBL1Len_;
} else {
    vecNBL1Len_ = Min(nBubSize, nBL1Len_);
}
VectorProcess();
```

**A16W4/W8 ND per-group + !transB（`:1957-1967`）**：K 方向切分

```cpp
twoVectorCoreSplitK_ = kBL1Len_ > kBubSize;
if (GetSubBlockIdx() == 1) {
    kBL1Offset_ += twoVectorCoreSplitK_ ? kBubSize : 0;
    vecKBL1Len_ = twoVectorCoreSplitK_ ? kBL1Len_ - kBubSize : kBL1Len_;
} else {
    vecKBL1Len_ = Min(kBubSize, kBL1Len_);
}
VectorProcess();
```

**A16W4 NZ（`:1968-1999`）**：优先 N 方向切分，其次 K 方向切分

```cpp
if (nBubFactor > 1) {        // 优先 N 切
    twoVectorCoreSplitN_ = true;
    vecNBL1Len_ = CeilDiv(nBubFactor, 2) * nBubSize;
    // AIV1 处理后半 N
} else if (kBubFactor > 1) {  // 其次 K 切
    twoVectorCoreSplitK_ = true;
    vecKBL1Len_ = CeilDiv(kBubFactor, 2) * kBubSize;
    // AIV1 处理后半 K
} else {
    // 仅使用 AIV-0（当前不支持单核）
}
```

### 10.3 VectorProcess —— 反量化+搬运

`VectorProcess`（`:2131-2138`）是 AIV 反量化的最外层：

```cpp
__aicore__ inline void VectorProcess() {
    WaitForCube();      // 等 AIC 消费完上一轮 BL1
    BL1Process(curBL1BufIdx_, nBL1Offset_, kBL1Offset_, kBL1Len_, baseUseN_);
    NotifyCube();       // 通知 AIC BL1 已就绪
}
```

### 10.4 BL1Process —— 反量化流水派发

`BL1Process`（`:1782-1794`）按 `bTrans` 派发：

```cpp
if constexpr (bTrans) {
    BL1ProcessNK(curBL1BufIdx_, nBL1Offset_, kBL1Offset_, kL1Len, nL0Len);
} else {
    BL1ProcessKN(curBL1BufIdx_, nBL1Offset_, kBL1Offset_, kL1Len, nL0Len);
}
```

- `BL1ProcessNK`（`:1692-1704`）：ND per-group → `BL1ProcessNK1Vs1`（单 UB tile）或 `BL1ProcessNK1VsN`（多 UB tile）
- `BL1ProcessKN`（`:1771-1780`）：→ `BL1ProcessKN1Vs1`

> 当前 ND per-group 路径仅调用 `BL1ProcessNK1Vs1`（`CopyUb2L1` 已在 `CopyUb2L1` 中按 `nBubSize` 完成双子核切分，使每个子核的 `vecNBL1Len_ ≤ nBubSize`，故 NK 路径无需多 tile 循环）。

#### BL1ProcessNK1Vs1 —— 单 UB tile（NK 转置）

见 §10.5。

#### BL1ProcessNK1VsN —— 多 UB tile N 外层循环（预留）

`BL1ProcessNK1VsN`（`:1635-1690`）处理 BL1 块在 N 和 K 方向均大于单个 UB tile 的场景，采用双层循环 `(bubNLoopIdx, bubKLoopIdx)` 遍历所有 UB 子块：

```cpp
for (bubNLoopIdx = 0; bubNLoopIdx < CeilDiv(vecNBL1Len_, nBubSize); bubNLoopIdx++) {
    for (bubKLoopIdx = 0; bubKLoopIdx < CeilDiv(vecKBL1Len_, kBubSize); bubKLoopIdx++) {
        // 与 BL1ProcessNK1Vs1 相同的 MTE2→V→MTE3 流水，但 scale/offset
        // 的加载需按 bubNLoopIdx/bubKLoopIdx 计算正确的 GM offset
        CopyInScaleOffset(bubNOffset, bubNLen, bubNLoopIdx, bubKLoopIdx, bubKOffset, bubKFactor);
        ...
    }
}
```

> 与 `BL1ProcessNK1Vs1` 的关键差异：`CopyInScaleOffset` 传入 `bubNLoopIdx`/`bubKLoopIdx`/`bubKFactor` 用于 scale/offset 的 GM 偏移计算；`CopyVecOut2L1` 的 L1 偏移按 `nBL1Len_ * kl1Offset + vecNBL1Offset * BLOCK_CUBE` 计算多 tile 累加位置。

### 10.5 BL1ProcessNK1Vs1 —— 单 UB tile 反量化流水

`BL1ProcessNK1Vs1`（`:1596-1633`）是单 UB tile 的完整反量化流水：

```cpp
__aicore__ inline void BL1ProcessNK1Vs1(...) {
    idx_ += 1;
    ubInBufIdx_ = idx_ % bubpingpong_;   // 输入 buffer 轮转
    ubOutBufIdx_ = idx_ % bl1pingpong_;  // 输出 buffer 轮转
    WaitFlag<HardEvent::V_MTE2>(ubInBufIdx_);                    // 等 V 释放输入 slot
    int32_t bubKLen = Min(vecKBL1Len_, kBubSize);
    int32_t bubNLen = Min(vecNBL1Len_, nBubSize);
    groupNumBub_ = GetVecGn<antiQuantType, weightNz>(bubKLen, groupSize);
    CopyInWeight(kBL1Offset, nBL1Offset, bubKLen, bubNLen);      // MTE2: GM weight → UB
    CopyInScaleOffset(nBL1Offset, bubNLen, 0, 0, kBL1Offset, 1); // MTE2: GM scale/offset → UB
    SetFlag<HardEvent::MTE2_V>(ubInBufIdx_);                     // 通知 V 输入就绪
    VectorRegCompute(kBL1Offset, bubKLen, bubNLen);              // V: Cast+Add+Mul
    SetFlag<HardEvent::V_MTE2>(ubInBufIdx_);                     // 释放输入 slot
    WaitFlag<HardEvent::V_MTE3>(ubOutBufIdx_);                   // 等 MTE3 释放输出 slot
    uint32_t l1BufOffset = curBL1BufIdx_ * bL1DataSize_;
    CopyVecOut2L1(l1Offset, weightOutUb_[...], bubKLen, bubNLen);// MTE3: UB → L1
    SetFlag<HardEvent::MTE3_V>(ubOutBufIdx_);                    // 释放输出 slot
}
```

### 10.5.1 BL1ProcessKN1Vs1 —— 非转置单 UB tile 反量化流水

`BL1ProcessKN1Vs1`（`:1706-1769`）是 `!bTrans` 路径的单 UB tile 反量化，MTE2→V→MTE3 流水与 NK1Vs1 相同，关键差异在 **L1 偏移计算**：

**W4 NZ 4-buffer 的 L1 偏移**（`:1715-1724`）：4 buffer 时 BL1 的 ping/pong 分布在 L1 两个 256KB 半区，需用位运算计算偏移：

```cpp
if (bl1pingpong_ == QUADRUPLE_BUFFER) {
    // buf0/2 在前半区，buf1/3 在后半区
    l1Offset = (curBL1BufIdx & 0x1) * Max(L1_BUFFER_HALF_SIZE / sizeof(xType),
                                          DOUBLE_BUFFER * bL1DataSize_ + aL1DataSize_)
             + ((curBL1BufIdx & 0x2) > 1) * bL1DataSize_;
}
```

**双核切分的 L1 偏移累加**（`:1749-1761`）：

```cpp
if (GetSubBlockIdx() == 1 && twoVectorCoreSplitK_ && kBL1Len_ > bubKLen) {
    kl1Offset += CeilDiv(CeilDiv(kBL1Len_, kBubSize), 2) * kBubSize;  // AIV-1 写后半 K
} else if (GetSubBlockIdx() == 1 && twoVectorCoreSplitN_ && nBL1Len_ > bubNLen) {
    nl1Offset += CeilDiv(CeilDiv(nBL1Len_, nBubSize), 2) * nBubSize;  // AIV-1 写后半 N
}
l1Offset += nl1Offset * CeilAlign(kBL1Len_, BLOCK_CUBE) + kl1Offset * BLOCK_CUBE;
```

> W4 NZ 路径的 `CopyVecOut2L1` 使用 `weightOutUb_[ubOutBufIdx_ * VEC_MAX_ELEM_B16]`（每 256B 一个 slot），而非 ND 路径的 `vecWeightOutSize_` 步长——因为 NZ 反量化微核每次输出恰好 128 个 B16 元素（256B）。

### 10.6 VectorRegCompute —— V 管道反量化

`VectorRegCompute`（`:1580-1590`）封装 V 管道的同步与反量化计算：

```cpp
__aicore__ inline void VectorRegCompute(int64_t bubKOffset, int32_t bubKLen, int32_t bubNLen) {
    WaitFlag<HardEvent::MTE3_V>(ubOutBufIdx_);  // 等输出 slot 空闲
    WaitFlag<HardEvent::MTE2_V>(ubInBufIdx_);   // 等输入 slot 就绪
    AntiQuantCompute(bubKOffset, bubNLen, bubKLen);  // 反量化计算（见 §11）
    SetFlag<HardEvent::V_MTE3>(ubOutBufIdx_);   // 通知 MTE3 可搬走
}
```

### 10.7 CopyInWeight —— GM weight → UB

`CopyInWeight`（`:846-896`）按 `bTrans × dtype × weightNz` 组合配置 `DataCopyExtParams`，从 GM 搬运 weight 到 UB `weightInUb_`：

| 场景 | blockCount | blockLen | 数据布局 |
|---|---|---|---|
| W8 transB | `bubNLen` | `bubKLen * 1B` | (n, k) |
| W4 ND transB | `bubNLen` | `bubKLen >> 1` | (n, k) 打包 |
| W8 !transB | `bubKLen` | `bubNLen * 1B` | (k, n) |
| W4 NZ !transB | `CeilDiv(bubNLen, 16)` | `CeilAlign(bubKLen, 16) * 8B` | (n1, k1, k0, n0) |
| W4 ND !transB | `bubKLen` | `bubNLen >> 1` | (k, n) 打包 |

### 10.8 CopyInScaleOffset —— GM scale/offset → UB

`CopyInScaleOffset`（`:898-939`）按 `bTrans × PER_GROUP` 配置搬运：

- **PerTensor**：直接 return（RegBase 不处理 PerTensor）
- **transB + PerGroup**：scale/offset 形状 `(N, groupNum_K)`，仅首个 K 循环（`bubKLoopIdx == 0`）加载
- **!transB + PerGroup**：scale/offset 形状 `(groupNum_K, N)`，GM offset = `bubKOffset/groupSize * nSize + bubNOffset`

### 10.9 CopyVecOut2L1 —— UB → L1 搬运

`CopyVecOut2L1`（`:1511-1578`）将反量化后的 FP16 weight 从 UB 搬到 L1，按 `bTrans × USE_VSSTB × twoVectorCoreSplitK_` 组合配置：

- **transB + USE_VSSTB**：`(k1, n1, n0, k0)` 布局，`srcStride = 1 + CeilAlign(bubNLen, 16) - bubNLen`（bank conflict 规避），`dstStride = CeilAlign(nBL1Len_, 16) - bubNLen`
- **!transB + USE_VSSTB**：`(n1, k1, k0, n0)` 布局，`twoVectorCoreSplitK_` 时 `dstStride` 取 `CeilAlign(kBL1Len_, 16) - bubKLen`（双核合并），否则取 `CeilAlign(bubKLen, 16) - bubKLen`
- **W4 NZ（!USE_VSSTB）**：`(n1, k1, k0, n0)` 布局，`blockLen = BLOCK_NUM_REG`(8)，按 `twoVectorCoreSplitK_` 与 `bubKLen < bubNLen` 选择 N 外层或 K 外层循环：
  - **splitK 且 bubKLen < bubNLen**：K 外层循环 `CeilDiv(bubKLen, 16) * 2` 次，每次搬一行 N，`srcStride = (CeilDiv(bubKLen, 16) * 2 * bubpingpong_ - 1) * 8`（跨 ping-pong slot）
  - **splitK 且 bubKLen ≥ bubNLen**：N 外层循环 `CeilDiv(bubNLen, 16)` 次，每次搬 `CeilDiv(bubKLen, 16) * 2` 行，`dstStride = 0`（L1 连续）
  - **非 splitK**：单次 `DataCopy`，`blockCount = CeilAlign(bubNLen, 16) * CeilAlign(bubKLen, 16) * sizeof(xType) / 256`（计算总 256B 块数），`srcStride = (bubpingpong_ - 1) * 8`（每 256B 跳 `bubpingpong_` 个 slot）

---

## 11. 反量化中央派发 AntiQuantCompute

### 11.1 派发逻辑

`AntiQuantCompute`（`reg_base_common.h:1466-1510`）是 RegBase 反量化的**中央派发器**，按 `bTrans × weightNz × dtype × PER_GROUP` 选择微核：

```cpp
__aicore__ inline void AntiQuantCompute(int32_t bubKOffset, int32_t bubNLen, int32_t bubKLen) {
    // 设置 UB 基地址
    weightInUbBaseAddr_ = (__local_mem__ int8_t*)weightInUb_[...].GetPhyAddr();
    scaleBaseAddr1_ = (__local_mem__ xType*)scaleInUb_[...].GetPhyAddr();
    offsetBaseAddr1_ = (__local_mem__ xType*)offsetInUb_[...].GetPhyAddr();
    weightOutUbAddr_ = (__local_mem__ xType*)weightOutUb_[...].GetPhyAddr();

    if constexpr (bTrans) {
        if constexpr (int4b_t && PER_GROUP && !weightNz) {
            AntiquantComputeW4NKPerGroup(bubNLen, bubKLen);      // W4 ND 转置
        } else if constexpr (int8_t && PER_GROUP && !weightNz) {
            AntiquantComputeW8NKPerGroup(bubNLen, bubKLen);      // W8 ND 转置
        } else { /* only supports pergroup */ }
    } else {
        if constexpr (IS_4BIT_WEIGHT && PER_GROUP && weightNz) {
            AntiQuantComputeKNGroupWeightNz(bubKOffset, bubNLen, bubKLen);  // W4/W4FP NZ
        } else if constexpr (PER_GROUP && !weightNz) {
            AntiquantComputeKNPerGroup(bubNLen, bubKLen);        // W4/W8 ND 非转置
        } else { /* only supports pergroup */ }
    }
}
```

### 11.2 派发表

| 条件 | 调用函数 | 场景 | scale/offset 布局 |
|---|---|---|---|
| `bTrans && int4b_t && PER_GROUP && !weightNz` | `AntiquantComputeW4NKPerGroup` | W4 ND 转置 | `(N, groupNum_K)` |
| `bTrans && int8_t && PER_GROUP && !weightNz` | `AntiquantComputeW8NKPerGroup` | W8 ND 转置 | `(N, groupNum_K)` |
| `!bTrans && IS_4BIT_WEIGHT && PER_GROUP && weightNz` | `AntiQuantComputeKNGroupWeightNz` | W4/W4FP NZ | `(groupNum_K, N)` 内 NZ |
| `!bTrans && PER_GROUP && !weightNz` | `AntiquantComputeKNPerGroup` | W4/W8 ND 非转置 | `(groupNum_K, N)` |

### 11.3 AntiquantComputeW8NKPerGroup —— W8 ND 转置参数封装

`AntiquantComputeW8NKPerGroup`（`reg_base_common.h:1425-1464`）为 `AntiquantW8PerGroupNK` 微核封装参数（`ParamsW8NK`），核心派生参数：

```cpp
param.groupNum = CeilDiv(bubKLen, groupSize) - 1;    // 完整组数（尾组单独处理）
param.groupTail = bubKLen % groupSize > 0 ? ... ;      // 尾组长度
param.vlNum = CeilDiv(groupSize, VEC_MAX_ELEM_B16);    // 每组按 128 元素分的内层迭代数
param.scaleNStride = CeilAlign(CeilDiv(bubKLen, groupSize), ONE_BLK_X_NUM); // scale 的 N 步长
param.dataBlockStride = CeilAlign(nBub, BLOCK_CUBE) + 1;  // +1 规避 bank conflict
param.repeatStride = dataBlockStride * Min(8, groupSize / ONE_BLK_X_NUM);  // 8 = regWidth/blockSize
```

> 尾组（`groupTail`）使用独立的 `scaleTailAddr`/`offsetTailAddr`/`weightInTailAddr`/`weightOutTailAddr`，避免完整组的 scale 被尾组误用。

### 11.4 scale/offset 的 GM 布局

- **!bTrans + PerGroup**（ND 非转置，常见场景）：scale/offset 形状 `(groupNum_K, N)`，即**沿 K 分组、沿 N 逐通道**。GM offset = `bubKOffset/groupSize * nSize + bubNOffset`（`:930`）。
- **bTrans + PerGroup**（ND 转置）：scale/offset 形状 `(N, groupNum_K)`，即 N 在外、K 分组在内。GM offset = `bubNOffset * CeilDiv(kSize, groupSize) + bubKOffset/groupSize`（`:922`）。仅首个 K 循环（`bubKLoopIdx == 0`）加载，因为一行 N 覆盖所有分组。

---

## 12. PerGroup 反量化微核（vf.h）

### 12.1 微核总览

RegBase 路径的反量化微核共 9 个，定义于 `weight_quant_batch_matmul_v2_vf.h`，均通过 `AscendC::VF_CALL<Microkernel>(params)` 调用。按 groupSize 与 dtype 分派：

| 微核 | groupSize | 场景 | 关键技巧 |
|---|---|---|---|
| `AntiquantW8PerGroupNK` | 任意（运行时） | W8 ND 转置 | `DIST_BRC_B16` scale 广播；INT8→FP16 或两步→BF16 |
| `AntiquantPerGroupKN` | 任意 | W4/W8 ND 非转置 | `DIST_NORM` scale 加载（每 lane 对应不同 N） |
| `AntiquantW4Pergroup32NK` | 32 | W4 ND 转置 | `DIST_E2B_B16`（8 标量→128 lane）+ `Interleave` |
| `AntiquantW4Pergroup64NK` | 64 | W4 ND 转置 | 双 `DIST_BRC_B16` + `Select`（`MaskPattern::H`） |
| `AntiquantW4Pergroup128NK` | 128 | W4 ND 转置 | 单寄存器，`DIST_BRC_B16` |
| `AntiquantW4Pergroup256NK` | 256 | W4 ND 转置 | 两个 128 半块，双输出地址 |
| `AntiquantW4PergroupGt128NKCase1` | >128 且 ≠256 | W4 ND 转置 | 4 种 `tailInMainGroup × tailInTailGroup` 组合 |
| `AntiquantW4PergroupGt128NKCase2` | >128（kBub<gs） | W4 ND 转置 | 整个 UB tile 为单个不完整组 |
| `AntiquantW4Pergroup32OddNK` | `gs%64>0`（如 96） | W4 ND 转置 | 奇偶组配对 + 跨界 96 元素，`MaskPattern::Q` |

### 12.2 AntiquantComputeW4NKPerGroup 的 groupSize 分派

`AntiquantComputeW4NKPerGroup`（`reg_base_common.h:1195-1423`）按 `groupSize` 常量分派到不同微核：

```cpp
if (groupSize == 32) {
    // ParamsGroupSize32 → AntiquantW4Pergroup32NK
} else if (groupSize == 64) {
    // ParamsGroupSize64 → AntiquantW4Pergroup64NK
} else if (groupSize == 128) {
    // ParamsGroupSize128And256 → AntiquantW4Pergroup128NK
} else if (groupSize == 256) {
    // ParamsGroupSize128And256 → AntiquantW4Pergroup256NK
} else if (groupSize % 64 > 0) {
    // ParamsGroupSize32OddNK → AntiquantW4Pergroup32OddNK（跨界 96 元素）
} else {
    // groupSize > 128 && != 256 → AntiquantW4PergroupGt128NKCase1/2
}
```

### 12.3 反量化三步寄存器实现

所有微核统一遵循三步反量化公式（MX 除外，MX 无 offset）：

$$w_{fp} = \text{cast\_to\_fp16/bf16}(w_{lowbit})$$

$$w_{dequant} = (w_{fp} + antiquantOffset) \times antiquantScale$$

寄存器级实现（参见 `vf.h:294-297`、`reg_base_common.h:1040-1043`）：

```cpp
MicroAPI::Cast<xType, wType, ...>(weightF16, weightLow, mask);   // 1) 低比特 → FP16/BF16
if constexpr (hasAntiQuantOffset) {
    MicroAPI::Add(weightF16, weightF16, offset, mask);            // 2) + offset
}
MicroAPI::Mul(weightF16, weightF16, scale, mask);                 // 3) × scale
```

### 12.4 scale 广播模式

不同微核使用不同的 scale 加载广播模式：

| 模式 | 含义 | 适用微核 |
|---|---|---|
| `DIST_BRC_B16` | block broadcast：1 标量广播填满 256B（128 个 B16） | W8 NK、W4 group 64/128/256 |
| `DIST_E2B_B16` | element-to-block：8 标量各广播为 16 lane，共 128 lane | W4 group 32 |
| `DIST_NORM` | 普通连续加载（无广播），每 lane 对应不同 N | `AntiquantPerGroupKN` |
| `DIST_BLK` | block 加载 | NZ 路径 `AntiQuantComputeKNGroupWeightNz` |

### 12.5 4-bit 解包

4-bit weight 在 UB 中以 `int4x2_t`（打包，1 字节存 2 个 4-bit）形式存储。加载时使用 `DIST_UNPACK4_B8` 解包：

```
Vn: 1 2 3 4 5 6 7 8 9 a b c d e f g   (16 个 4-bit 打包为 8 字节)
Vd: 1 2 0 0 0 0 0 0 3 4 0 0 0 0 0 0   (解包后每个 4-bit 占 1 字节，间隔填充 0)
```

cast 路径：
- INT4 → FP16：`CAST_S4_TO_F16_TRAIT`（`reg_base_common.h:1038`）
- FP4 → BF16：`CAST_FP4_TO_BF16_TRAIT`（`:1028`）；FP4→BF16→FP16 两步（当 xType 是 FP16）

### 12.6 AntiQuantComputeKNGroupWeightNz（W4 NZ PerGroup）

`AntiQuantComputeKNGroupWeightNz`（`reg_base_common.h:941-1146`）处理 NZ 格式 `(n1, k1, k0, n0)` 的 W4 PerGroup 反量化。每次内层迭代处理 128 元素（256B），输出按 `VEC_MAX_ELEM_B16 * bubpingpong_`（4 buffer 时 1024B）跨步避免 bank conflict。

核心循环结构（`:1099-1143`）：

```cpp
for (n1Idx = 0; n1Idx < nbub1; ++n1Idx) {           // 对 nBub1 迭代
    for (groupIdx = 0; groupIdx < mainGroupNum; ++groupIdx) {  // 对 group 迭代
        // 加载 scale（广播为 128 个数 / 256B）
        DataCopy<..., DIST_BLK>(scale, scaleBaseAddr, aregScale);
        if (hasAntiQuantOffset) DataCopy<..., DIST_BLK>(offset, ...);
        for (innerIdx = 0; innerIdx < mainInnerNum; ++innerIdx) {  // 按 128 个数迭代
            DataCopy<..., DIST_UNPACK4_B8>(wNz4Bit, ...);  // 解 4-bit 包
            Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>(wNzF16, wNz4Bit, preg);
            if (hasAntiQuantOffset) Add(wNzF16, wNzF16, offset, preg);
            Mul(wNzF16, wNzF16, scale, preg);
            DataCopy<..., DIST_NORM_B16>(weightOutBase, wNzF16, aregWeightOut, preg);
        }
    }
}
```

> 当 `bubKLen` 不是 `groupSize` 整数倍时，有尾块处理逻辑（`:982-1085`），使用独立的 `tailScaleBaseAddr`/`tailWeightInUbBaseAddr`。

---

## 13. 跨核同步机制

### 13.1 两套同步常量

arch35 上存在**两套**跨核同步常量。RegBase 在 `reg_base_common.h:438` **局部重定义**了 `SYNC_AIV_AIC_FLAG`，覆盖 `tool_arch35.h` 的全局值：

```cpp
// tool_arch35.h 全局值（用于 n_first/ 与 VCV 路径）
static constexpr uint64_t SYNC_AIV_AIC_FLAG = 8;
static constexpr uint64_t SYNC_AIC_AIV_FLAG = 9;

// reg_base_common.h:438 局部重定义（仅 RegBase 路径）
static constexpr uint64_t SYNC_AIV_AIC_FLAG = 2;  // 覆盖为 2
```

### 13.2 RegBase 的 flag 1 / flag 2 模型

RegBase 路径使用 **flag 1 与 flag 2** 两条标志线，`FLAG_ID_MAX=16` 偏移区分 ping/pong：

| flag | 方向 | set 侧（通知） | wait 侧（等待） | 管道 | 含义 |
|---|---|---|---|---|---|
| **flag 1** | AIV→AIC | `NotifyCube()` | `WaitForVector()` | AIV MTE3 / AIC MTE1 | weight 已就绪 |
| **flag 2** | AIC→AIV | `NotifyVector()` | `WaitForCube()` | AIC MTE1 / AIV MTE3 | weight 已消费完 |

- `NotifyCube()`（`:225`）：`CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(1)`
- `WaitForVector()`（`:227-253`）：`CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1)` 或 `1+FLAG_ID_MAX`（pong）
- `NotifyVector()`（`:255-282`）：`CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG=2)` 或 `+FLAG_ID_MAX`
- `WaitForCube()`（`:284`）：`CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG=2)`

### 13.3 ping/pong flag 扩展

当 `bl1pingpong_ == 2`（双缓冲）时，flag 1 与 `1+FLAG_ID_MAX=17` 区分两个 buffer：

```cpp
if (likely(bl1pingpong_ == DOUBLE_BUFFER)) {
    if (bL1BufIdx == 1) {
        CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);  // 等 pong
    } else {
        CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);                 // 等 ping
    }
}
```

`FLAG_ID_MAX=16` 提供了从 flag 1/2 扩展到 flag 17/18 的通道，实现 4 buffer 时的 4 路区分。

### 13.4 InitSync 预通知

`InitSync`（`:2140-2210`）在主循环前预先通知 AIV 所有 BL1 slot 可用，同时为 AIV 预设 UB 内部 flag：

**AIC 侧**：
```cpp
if ASCEND_IS_AIC {
    if (bl1pingpong_ == 4) { NotifyVector(0); NotifyVector(1); NotifyVector(2); NotifyVector(3); }
    else if (bl1pingpong_ == 2) { NotifyVector(0); NotifyVector(1); }
    else { NotifyVector(0); }
    // 预设 AL1 的 MTE1_MTE2 事件（每个 AL1 buffer 一个 event id）
    eventIdsMte1ToMte2[i] = AllocEventID<MTE1_MTE2>();
    SetFlag<MTE1_MTE2>(eventIdsMte1ToMte2[i]);  // 预释放，使首次 GetAL1 能 Wait 到
    // isBias 时同样预设 bias event
}
```

**AIV 侧**：
```cpp
if ASCEND_IS_AIV {
    if (!weightNz && PER_GROUP) {       // ND per-group
        for (idx = 0; idx < bubpingpong_; idx++) SetFlag<V_MTE2>(idx);   // 预释放输入 slot
        for (idx = 0; idx < bl1pingpong_; idx++) SetFlag<MTE3_V>(idx);   // 预释放输出 slot
    } else if (weightNz && PER_GROUP) { // NZ per-group
        for (idx = 0; idx < bubpingpong_; idx++) {
            SetFlag<V_MTE2>(idx);   // 输入/输出 buffer 数相同（bubpingpong_ == bl1pingpong_）
            SetFlag<MTE3_V>(idx);
        }
    }
}
```

> 预设 flag 的目的是让首次迭代时 `BL1ProcessNK1Vs1`/`BL1ProcessKN1Vs1` 中的 `WaitFlag<V_MTE2>` 和 `WaitFlag<MTE3_V>` 能立即通过，无需等待实际计算完成。

### 13.5 EndSync 排空

`EndSync`（`:2212-2264`）在主循环后排空所有 flag，防止遗留到下一个算子：

- **AIV 侧**：
  - W4 NZ（`IS_4BIT_WEIGHT && weightNz`）：`buffNum = Min(nIter_ * kSize / kBubSize, bubpingpong_)`，消耗前 `buffNum` 个 `V_MTE2`/`MTE3_V` flag（因 NZ 路径 buffer 数可能多于实际使用数）
  - ND per-group：消耗全部 `bubpingpong_` 个 `V_MTE2` 与 `bl1pingpong_` 个 `MTE3_V` flag
  - 最后调用 `EndWaitForCube()` 消耗 `InitSync` 多发的 `NotifyVector`
- **AIC 侧**：消耗剩余的 `MTE1_MTE2` flag 并 `ReleaseEventID` 释放 event id；`isBias` 时同样消耗 bias event

`EndWaitForCube`（`:286-316`）按 `bl1pingpong_` 数量消耗对应次数的 `WaitForCube()`：
- IS_4BIT_WEIGHT 或 W8 特定场景：按 4/2/1 buffer 数消耗
- 其他：`vecCoreParallel==0` 时仅 AIV-0 子核消耗（`GetSubBlockIdx()==0`）

### 13.6 特殊场景：W4/W8 非转置的额外 flag

当 `IS_4BIT_WEIGHT` 或 `int8_t && (!bTrans || PER_GROUP)` 时，`NotifyVector`/`WaitForVector` 同时 set/wait flag 1 与 `1+FLAG_ID_MAX` 两条线（`:257-261, 231-233`），用于更细粒度的 4 buffer 同步：

```cpp
if constexpr (IS_4BIT_WEIGHT || (int8_t && (!bTrans || PER_GROUP))) {
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);  // flag 18
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);                // flag 2
    return;
}
```

---

## 14. PostProcess —— ping-pong 推进

`PostProcess`（`reg_base_common.h:2266-2295`）在每个 K 因子迭代后推进 ping-pong 并触发同步：

**AIC 侧**：

```cpp
// BL1 推进
if ((kFactorIdx + 1) % kBl1Factor_ == 0 || (kFactorIdx + 1) == kSingleCoreIterNum_) {
    NotifyVector(curBL1BufIdx_);                        // 通知 AIV BL1 已消费完
    curBL1BufIdx_ = (curBL1BufIdx_ + 1) % bl1pingpong_;  // BL1 buffer 轮转
}
// AL1 推进
if ((!fullloadKaIn1Buf_ && ((kFactorIdx+1) % kAl1Factor_ == 0 || (kFactorIdx+1) == kSingleCoreIterNum_)) ||
    (fullloadKaIn1Buf_ && (kFactorIdx+1) == kSingleCoreIterNum_ && (curNL0Idx_+1) == nIter_)) {
    SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[curAL1BufIdx_]);  // 释放 AL1 buffer
    curAL1BufIdx_ = (curAL1BufIdx_ + 1) % al1pingpong_;
}
// Bias 推进
if (isBias && kFactorIdx == kSingleCoreIterNum_ - 1) {
    SetFlag<HardEvent::MTE1_MTE2>(biasEventIdsMte1ToMte2[biasIdx_]);
    biasIdx_ = (biasIdx_ + 1) % biasPingPong_;
}
```

**AIV 侧**：

```cpp
if ((kFactorIdx + 1) % kBl1Factor_ == 0 || (kFactorIdx + 1) == kSingleCoreIterNum_) {
    curBL1BufIdx_ = (curBL1BufIdx_ + 1) % bl1pingpong_;  // AIV 也推进 BL1 buffer
}
```

---

## 15. 端到端数据流

### 15.1 完整数据流图

```
                        GM (Global Memory)
                       ┌─────────────────┐
                       │ x (FP16/BF16, ND)│
                       │ weight (INT4/8, ND/NZ) │
                       │ scale/offset (FP16/BF16) │
                       │ bias (可选)      │
                       └────────┬────────┘
                                │
           ┌────────────────────┼────────────────────┐
           │ AIC (Cube Core)    │    AIV (Vector Core) │
           │                    │                      │
    MTE2:  │ GM x ──ND2NZ──▶ AL1│  MTE2: GM weight ──▶ UB (weightInUb)
           │                    │  MTE2: GM scale/offset ──▶ UB (scaleInUb/offsetInUb)
           │                    │                      │
           │                    │  V:   Cast(低比特→FP16) → [Add(offset)] → Mul(scale)
           │                    │       (AntiQuantCompute → 9 微核之一)
           │                    │                      │
           │                    │  MTE3: UB(FP16 weight) ──▶ L1 (BL1)
           │                    │                      │
           │  [WaitForVector]◀──┤  [NotifyCube]        │
           │  (flag 1)          │  (flag 1)            │
           │                    │                      │
    MTE1:  │ AL1 → L0A (FP16)   │                      │
           │ BL1 → L0B (FP16)   │                      │
           │                    │                      │
    MMAD:  │ L0A × L0B → L0C (FP32)                   │
           │                    │                      │
    FIXP:  │ L0C → GM (y)      │                      │
           │                    │                      │
           │  [NotifyVector]───▶│  [WaitForCube]       │
           │  (flag 2)          │  (flag 2)            │
           └────────────────────┴──────────────────────┘
```

### 15.2 AIV 三管道流水

AIV 侧的 MTE2 → V → MTE3 三管道通过 UB 多缓冲（2/4 buffer）与 HardEvent 同步实现流水掩盖延迟：

```
时间 ──▶
MTE2: | tile0 搬入 | tile1 搬入 | tile2 搬入 | tile3 搬入 |
V:                 | tile0 反量化| tile1 反量化| tile2 反量化|
MTE3:                            | tile0→L1 | tile1→L1 | tile2→L1|
```

- `MTE2_V`：MTE2 搬完后通知 V 可计算
- `V_MTE3`：V 算完后通知 MTE3 可搬走
- `V_MTE2`：V 释放输入 slot，MTE2 可复用
- `MTE3_V`：MTE3 释放输出 slot，V 可复用

### 15.3 AIC↔AIV 协同时序

```
AIC:  | AL1搬入 | WaitForVector | MMAD | NotifyVector | AL1搬入 | WaitForVector | MMAD | ...
AIV:  |         | 反量化→BL1     | NotifyCube | WaitForCube | 反量化→BL1 | NotifyCube | ...
                 ↑ flag 1        ↑ flag 1     ↑ flag 2      ↑ flag 2
```

- AIC `WaitForVector` 等 AIV 写完 BL1（flag 1）
- AIV `NotifyCube` 通知 AIC BL1 就绪（flag 1）
- AIC `NotifyVector` 通知 AIV BL1 已消费完（flag 2）
- AIV `WaitForCube` 等 AIC 消费完 BL1（flag 2）

---

## 16. 关键常量速查

### 16.1 RegBase 专属常量

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `FLAG_ID_MAX` | 16 | `reg_base_common.h:434` | flag 通道扩展基数 |
| `L1_BUFFER_SIZE` | 512 * 1024 | `reg_base_common.h:435` | L1/TSCM 容量 |
| `L1_BUFFER_HALF_SIZE` | 256 * 1024 | `reg_base_common.h:436` | L1 半区容量 |
| `SYNC_AIV_AIC_FLAG` | 2 | `reg_base_common.h:438` | **覆盖**全局 8 |
| `SYNC_MODE4` | 4 | `reg_base_common.h:439` | 跨核同步模式 |
| `QUADRUPLE_BUFFER` | 4 | `reg_base_common.h:394` | 4 buffer |
| `DOUBLE_BUFFER` | 2 | `reg_base_common.h:108` | 2 buffer |
| `MAX_AL1_BUF_NUM` | 2 或 4 | `reg_base_common.h:107` | AL1 最大 buffer 数 |
| `MAX_BL1_BUF_NUM` | 2 或 4 | `reg_base_common.h:444` | BL1 最大 buffer 数 |
| `INT4_DTYPE_PARAM` | 1 | `reg_base_common.h:440` | 4-bit 位移位数 |
| `BLOCK_CUBE_INT4` | 8 | `reg_base_common.h:442` | 4-bit C0 |
| `CROSS_LEN` | 96 | `reg_base_common.h:1305` | 跨组计算长度 |

### 16.2 Host 侧常量

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `ANTI_REG_PRIORITY` | 8 | `reg_base_tiling.cpp:45` | RegBase 注册优先级 |
| `WORKSPACE_SIZE` | 16 * 1024 * 1024 | `reg_base_tiling.cpp:28` | workspace 基础大小 |
| `L0A_SIZE_V100` | 64 * 1024 | `reg_base_tiling.cpp:34` | L0A/L0B 容量 |
| `L0C_SIZE_V100` | 256 * 1024 | `reg_base_tiling.cpp:35` | L0C 容量 |
| `UB_SIZE_V100` | 248 * 1024 | `reg_base_tiling.cpp:36` | UB 容量（框架暂限） |
| `MTE2_MIN_LOAD_SIZE_V100` | 32 * 1024 | `reg_base_tiling.cpp:37` | MTE2 最小加载（16KB 带宽差） |
| `MIN_CACHE_LINE_V100` | 128 | `reg_base_tiling.cpp:38` | 最小 cache line |
| `FREQUENCY_v100` | 1.6 | `reg_base_tiling.cpp:42` | 频率（GHz） |
| `HBM_BW_V100` | 1.6 | `reg_base_tiling.cpp:43` | HBM 带宽 |
| `L2_BW_V100` | 5.4 | `reg_base_tiling.cpp:44` | L2 带宽 |
| `NK_ALIGN_SIZE` | 64 | `reg_base_tiling.cpp:31` | B 矩阵对齐 |
| `INT4_DTYPE_PARAM` | 2 | `reg_base_tiling.cpp:27` | 4-bit 除数（Host 侧，与 Kernel 侧位移位 1 区分） |
| `SUPPORT_C0_SIZE` | 16 | `reg_base_tiling.cpp:46` | NZ 要求的 C0 |
| `BLK_NUM_V100` | 32 | `reg_base_tiling.cpp:33` | V100 核数 |

---

## 17. 能力约束与适用场景

### 17.1 IsCapable 约束汇总

| 约束维度 | RegBase 要求 |
|---|---|
| SOC 版本 | 非 `ASCEND910_55`（仅 V100/DAV_3510 基础） |
| 反量化粒度 | **仅 `PER_GROUP`** |
| weight dtype | INT4 / FP4 / INT8 |
| weight 格式 | ND / FRACTAL_NZ（NZ 要求 `c0Size==16`） |
| 输出 dtype | 非 INT8（FP16/BF16） |
| scale dtype | 非 UINT64（FP16/BF16） |
| bias | Tiling Key `hasBias` 硬编码 false（当前特化不带 bias）；`TCubeTiling.isBias` 取真实值，Kernel 已预留 bias 逻辑 |
| transA | 恒 false |
| transB | true / false 均支持 |
| offset | 支持（`hasAntiQuantOffset`） |

### 17.2 编译期特化表

RegBase 在 `arch35_tiling_key.h` 中对应 6 个特化块（`ANTI_REG_SCSC`），覆盖典型组合：

| 特化块 | weight | 格式 | transB | offset | 说明 |
|---|---|---|---|---|---|
| (S8\|S4) && WEIGHT_ND | INT4/INT8 | ND | ∈{0,1} | ∈{0,1} | ND 通用 |
| F4 && !WEIGHT_ND | FP4 | NZ | — | ∈{0,1} | FP4 NZ |
| S4 && !WEIGHT_ND | INT4 | NZ | — | ∈{0,1} | INT4 NZ |
| BF16 && (S8\|S4) && WEIGHT_ND | INT4/INT8 | ND | ∈{0,1} | ∈{0,1} | BF16 + isBiasFp32 |
| BF16 && S4 && !WEIGHT_ND | INT4 | NZ | — | ∈{0,1} | BF16 NZ + isBiasFp32 |

### 17.3 与其他路径的能力对照

| 能力 | RegBase | BasicBlock | CMCT | ASW | IterBatch |
|---|---|---|---|---|---|
| 反量化算法 | 矢量核 | 矢量核 | 矢量核（库托管） | FixPipe | FixPipe |
| PerGroup | ✓ | ✓ | ✓ | ✗ | ✗ |
| PerTensor/PerChannel | ✓(委托) | ✓ | ✓ | ✓ | ✓ |
| MX | ✓(委托) | ✓ | ✓ | ✗ | ✗ |
| offset 支持 | ✓ | ✓ | ✓ | ✗ | ✗ |
| INT4 weight | ✓ | ✓ | ✓ | ✓ | ✓ |
| INT8 weight | ✓ | ✓ | ✓ | ✓ | ✓ |
| FP4 weight | ✓ | ✓ | ✓ | ✗ | ✗ |
| ND 格式 | ✓ | ✓ | ✓ | ✓ | ✓ |
| NZ 格式 | ✓ | ✓ | ✓ | ✗ | ✗ |
| AIV 参与 | 是 | 是 | 是 | 否 | 否 |
| L1/L0 自管 | **是** | 否（库托管） | 否（CMCT） | — | — |

> "委托"指 RegBase 的 `AntiQuantCompute` 仅处理 PerGroup，PerTensor/PerChannel/MX 通过 include `n_first/basic_block_vf_*.h` 微核处理。

---

## 18. 源码索引

### 18.1 Kernel 侧

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base.h` | 主循环 `Process` | 36-60 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 类定义与成员 | 158-451 |
| 同上 | `Init` / `InitL1Params` / `InitTilingData` | 541-539 |
| 同上 | `InitL1Buffer`（L1 布局） | 589-709 |
| 同上 | `InitUbBuffer`（UB 布局） | 711-801 |
| 同上 | `CopyND2NZ`（A 矩阵 ND→NZ） | 803-844 |
| 同上 | `CopyInWeight`（GM weight→UB） | 846-896 |
| 同上 | `CopyInScaleOffset`（GM scale/offset→UB） | 898-939 |
| 同上 | `AntiQuantComputeKNGroupWeightNz`（W4 NZ PerGroup） | 941-1146 |
| 同上 | `AntiquantComputeKNPerGroup`（W4/W8 ND 非转置） | 1148-1193 |
| 同上 | `AntiquantComputeW4NKPerGroup`（W4 ND 转置分派） | 1195-1423 |
| 同上 | `AntiquantComputeW8NKPerGroup`（W8 ND 转置） | 1425-1464 |
| 同上 | `AntiQuantCompute`（中央派发器） | 1466-1510 |
| 同上 | `CopyVecOut2L1`（UB→L1） | 1511-1578 |
| 同上 | `VectorRegCompute`（V 管道） | 1580-1590 |
| 同上 | `BL1ProcessNK1Vs1` / `BL1ProcessNK1VsN` / `BL1ProcessKN1Vs1` | 1596-1769 |
| 同上 | `IterMatmulOutKNotFullloadNoReuse`（外层迭代推进） | 1797-1828 |
| 同上 | `IterMatmulOut`（外层迭代入口） | 1833-1838 |
| 同上 | `GetAL1` / `GetBL1` / `GetBiasL1` | 1840-1936 |
| 同上 | `CopyUb2L1`（双子核切分） | 1941-2000 |
| 同上 | `SetOrgShape` / `SetTensorA` / `SetTensorB` | 2002-2087 |
| 同上 | `IterateMatmul` / `GetTensorC` | 2089-2129 |
| 同上 | `VectorProcess` | 2131-2138 |
| 同上 | `InitSync` / `EndSync` / `PostProcess` | 2140-2295 |
| 同上 | `NotifyCube` / `WaitForVector` / `NotifyVector` / `WaitForCube` | 225-316 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_vf.h` | 9 个 PerGroup 微核 | 257-1026 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `RegBaseTilingDataParams` | 25-41 |
| `op_kernel/arch35/tool_arch35.h` | 平台常量与工具函数 | 40-130 |

### 18.2 Host 侧

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.h` | 类定义 | 21-58 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | `IsCapable` | 50-87 |
| 同上 | `DoOpTiling` | 89-123 |
| 同上 | `GetTilingKey` | 125-151 |
| 同上 | `SetMatmulTiling` | 198-244 |
| 同上 | `SetBubTiling` / `GetBubTiling*` | 183-321 |
| 同上 | `SetAdditionalParam`（vecCoreParallel） | 323-337 |
| 同上 | 注册 | 366-367 |

### 18.3 Kernel 入口分派

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | `INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL` 宏 | 97-105 |
| 同上 | `SUB_ALGORITHM == ANTI_REG_SCSC` 分派 | 159-163 |

---

## 19. 阅读建议

1. **先读总览**：[arch35 总览](arch35_overview.md)——建立算子公式、反量化原理、硬件层级、Tiling 路径的整体认知。
2. **再读反量化专题**：[arch35 反量化详细介绍](arch35_antiquant.md)——深入两条反量化算法、各 dtype cast 路径、9 个 PerGroup 微核的寄存器级实现。
3. **本文档**：聚焦 RegBase 路径的完整实现细节——类结构、TilingData、Host tiling 求解、Kernel 主循环、L1/UB 布局、跨核同步、9 个微核派发。
4. **配套专题**：
   - [arch35 Tiling 详细介绍](arch35_tiling.md)：BasicBlockTiling 求解器、L1 切分、缓冲数规则。
   - [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)：Tiling Key 字段布局、Host 注册表、Kernel 编译期特化。
   - [arch35 双缓冲详细介绍](arch35_double_buffer.md)：四层双缓冲、ping-pong 同步。
   - [arch35 矢量核详细介绍](arch35_vector_core.md)：AIV 硬件、UB 布局、AIV 驱动类。
   - [arch35 立方体核详细介绍](arch35_cube_core.md)：AIC 硬件、MMAD、FixPipe 管道。
   - [arch35 L1 详细介绍](arch35_l1.md)：L1 缓冲布局、bank 冲突规避。
   - [arch35 寄存器详细介绍](arch35_registers.md)：寄存器类型、LoadDist/StoreDist、CastTrait。

---

## 20. 相关文档

- [arch35 总览](arch35_overview.md)
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 双缓冲（Double Buffer）详细介绍](arch35_double_buffer.md)
- [arch35 FixPipe 详细介绍](arch35_fixpipe.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)
- [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)
- [arch35 基本块（Basic Block）详细介绍](arch35_basic_block.md)
- [arch35 跨核同步详细介绍](arch35_cross_core_sync.md)
- [arch35 UB 详细介绍](arch35_ub.md)
- [arch35 VF 详细介绍](arch35_vf.md)
- [arch35 VCV 详细介绍](arch35_vcv.md)
- [arch35 IterBatch 多批量路径详细介绍](arch35_iterbatch.md)
- [arch35 自适应滑窗（ASW）详细介绍](arch35_adaptive_sliding_window.md)
- [arch35 多批量广播详细介绍](arch35_multi_batch_broadcast.md)
- [arch35 基本块表（Basic Block Table）详细介绍](arch35_basic_block_table.md)
