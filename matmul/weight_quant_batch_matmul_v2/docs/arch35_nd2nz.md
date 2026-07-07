# arch35 ND2NZ（ND→NZ 格式转换）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上对 **ND2NZ（ND→NZ 格式转换）** 硬件指令的使用方式，包括 NZ 格式的内存布局、`Nd2NzParams` 参数结构、各 Tiling 路径下的 ND2NZ 调用模式（双缓冲 ping-pong、单缓冲全载 A0/A1 交错、多矩阵步进搬运）、A/B 矩阵的转置处理、4-bit 类型的特殊处理、PerGroup 场景的 A 矩阵预处理偏移、参数约束、与 MTE2 管道同步的关系、与 A 预加载（PreloadA）的协作，以及硬件 ND2NZ 与软件 `TransNd2Nz` 的对比。
>
> 相关源码位置：
> - `op_kernel/arch35/tool_arch35.h`：`BLOCK_CUBE`、`C0_SIZE_B8`、`CeilAlign`、`CeilDiv` 等公共常量与工具函数
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h`：RegBase 路径 `CopyND2NZ`（`:803-844`）、`GetAL1`/`GetAL1KNotFullloadNoReuse`（`:1840-1877`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：BasicBlock/VCV 路径 `CopyAAndBiasGmToL1`（`:228-270`）、`CopyAGmToL1SingleBuffer`（`:186-226`）、`CheckMaxSpace`（`:100-107`）、`LaunchMatmul`（`:109-160`）、`EndSync`（`:273-290`）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：AIC 侧主循环 `ComputeBasicBlockAic`（`:229-247`），调用 `CopyAAndBiasGmToL1`
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV 路径 `IterateNzKnWithKAic`（`:230-250`），复用 `cubeCompute_.CopyAAndBiasGmToL1`
> - `op_kernel/weight_quant_batch_matmul_v2_msd_split_k.h`：MSD Split-K 路径 `GetCopyInAL1Params`（`:1544-1561`，A 矩阵）、`CopyInAL1`（`:1568-1609`，含 PerGroup 预处理偏移）、`CopyInBL1Nd`（`:1631-1672`，B 矩阵 ND2NZ）
> - `op_kernel/weight_quant_batch_matmul_v2_msd_multicore.h`：MSD 多核路径 `SetDataCopyNd2nzParams`（`:110-120`）、`CheckDataCopyNd2nzParams`（`:99-108`）、`BL1PreLoad`（`:894-911`）→ `BL1PreLoadNd`（`:918-970`，ND 格式 ND2NZ）/ `BL1PreLoadNz`（`:977+`，NZ 格式直接搬运）
> - `op_kernel/weight_quant_batch_matmul_v2_custom_nz_splitk.h`：Custom NZ Split-K 路径 `CopyInAL1`（`:1073-1084`）、`CopyInAL1FullLoad`（`:1090-1103`，全载变体）
> - `op_kernel/weight_quant_batch_matmul_v2_weight_nz_performance_base.h`：软件 `TransNd2Nz`（`:617-646`，V 管道 Muls stride 寻址）、`TransNz2Nd`（`:652+`）
> - `op_kernel/tool.h`：`INT4_BLOCK_SIZE=64`、`INT8_BLOCK_SIZE=32`（`:175-176`）
> - `op_host/op_tiling/weight_quant_batch_matmul_v2_compute_matmul_tiling.cpp`：转置场景 Kb 256 对齐以提高 ND2NZ 效率（`:290-296`）

---

## 1. 概述

### 1.1 什么是 ND2NZ

**ND2NZ** 是 Ascend 硬件提供的一条 **MTE2 管道指令**，用于在数据从 GM（Global Memory / HBM）搬运到 L1（TSCM）的过程中，**同时完成 ND（N-Dimensional，行主序）到 NZ（FRACTAL_NZ，分块转置）的格式转换**。

```
GM (ND 格式, 行主序) ──MTE2(ND2NZ指令)──▶ L1 (NZ 格式, [N1, K1, K0, N0])
```

- **ND（行主序）**：矩阵在 GM 中的自然排列，第 0 行元素连续存放，接着第 1 行，依此类推。形状为 `[M, K]`。
- **NZ（FRACTAL_NZ）**：矩阵被划分为 `16×16`（`BLOCK_CUBE`）的小块，按 `[CeilDiv(N,16), CeilDiv(K,16), 16, 16]` 排列——外层先按 N 分块再按 K 分块（N 在外、K 在内），每块内部是 16 行 × 16 列的连续数据。

> **为什么需要 NZ 格式**：Ascend 的立方体核（AIC）的 MMAD（Matrix Multiply-Accumulate）指令要求 L0A/L0B 中的操作数以 NZ 格式排列（C0 维度 = 16 元素，对应一个 Cube 计算单元的宽度）。L1 中的数据经 MTE1 搬入 L0 时保持格式不变，因此 L1 中也需以 NZ 格式存放。ND2NZ 指令使得 GM→L1 搬运与格式转换**一步完成**，无需额外的 UB 中转和 Vector 核参与。

### 1.2 ND2NZ 在算子中的角色

`WeightQuantBatchMatmulV2` 的左矩阵 $x$（FP16/BF16）在 GM 中以 ND 格式存储。进入 L1 的 AL1 区前，必须转为 NZ 格式供 MMAD 消费。这一转换由 ND2NZ 指令在 MTE2 管道完成。

| 矩阵 | GM 格式 | L1 格式 | 转换方式 | 执行路径 |
|---|---|---|---|---|
| **A 矩阵（x）** | ND（行主序） | NZ（`[N1,K1,K0,N0]`） | ND2NZ 硬件指令 | MTE2（GM→L1） |
| **B 矩阵（weight，反量化后）** | UB 内反量化产出 | NZ | MTE3 软件搬运（`CopyVecOut2L1`） | MTE3（UB→L1） |
| **B 矩阵（weight，FixPipe 路径）** | ND（低比特） | NZ | ND2NZ 硬件指令（库内部）或直接 NZ | MTE2（GM→L1，库托管） |
| **Bias** | ND | ND | `DataCopyPad`（无格式转换） | MTE2（GM→L1） |

> **关键区别**：矢量核反量化路径中，A 矩阵走 ND2NZ，B 矩阵（weight）反量化后从 UB 经 MTE3 以软件方式写入 L1（NZ 格式由 `CopyVecOut2L1` 的 `DataCopyParams` 控制）。FixPipe 路径中，weight 保持低比特从 GM 直接进入 L1，由 `MatmulImpl` 库内部通过 ND2NZ 或直接 NZ 搬运完成。

### 1.3 ND2NZ 与 PreloadA 的区别

| 维度 | PreloadA（A 预加载） | ND2NZ（主循环搬运） |
|---|---|---|
| **指令** | `DataCopyPad`（扁平 1D 搬运） | `DataCopy(Nd2NzParams)`（格式转换搬运） |
| **格式** | ND→ND（不做 NZ 转换） | ND→NZ |
| **目的** | 预热 L2 Cache + 占用 AIC MTE2 管道 | 供 MMAD 消费的 NZ 格式数据 |
| **L1 数据** | 临时的（会被后续 ND2NZ 覆盖） | 正式的（MMAD 直接消费） |
| **触发时机** | `Init` 阶段 | 主循环每个 K 步（或全载首步） |

> PreloadA 把 A 数据以 ND 格式拉入 L1+L2，但 matmul 库无法直接消费 ND 格式。主循环首次 ND2NZ 搬运时命中 L2 Cache（预载已预热），实际走 L2→L1，速度更快。预载的 L1 数据会被 ND2NZ 覆盖，其真正价值是 **L2 预热**。

---

## 2. NZ 格式内存布局

### 2.1 ND 到 NZ 的映射

假设 A 矩阵在 GM 中为 ND 格式，形状 `[M, K]`（非转置场景），则 NZ 格式为 `[CeilDiv(M,16), CeilDiv(K,16), 16, 16]`：

```
GM (ND, [M=48, K=32]):
  Row 0:  a00 a01 a02 ... a0,31
  Row 1:  a10 a11 a12 ... a1,31
  ...
  Row 47: a47,0 ...            a47,31

L1 (NZ, [3, 2, 16, 16]):
  Block(0,0):  a0,0..a0,15  | a1,0..a1,15  | ... | a15,0..a15,15    ← 16×16 块
  Block(0,1):  a0,16..a0,31 | a1,16..a1,31 | ... | a15,16..a15,31
  Block(1,0):  a16,0..a16,15 | ... | a31,0..a31,15
  Block(1,1):  a16,16..a16,31 | ... | a31,16..a31,31
  Block(2,0):  a32,0..a32,15 | ... | a47,0..a47,15    ← 尾块（不足16行补齐）
  Block(2,1):  a32,16..a32,31 | ... | a47,16..a47,31
```

**NZ 排列规则**：
1. 矩阵按 16 行 × 16 列切块。
2. 外层维度顺序为 `(N1, K1)`——先沿 N（M）方向分块，再沿 K 方向分块。
3. 每个块内部是 16 行连续 × 16 列连续的数据，对应 MMAD 的一个 Cube 计算单元。
4. `CeilAlign` 保证不足 16 的尾块在 C0 维度补齐。

### 2.2 C0 维度对齐

NZ 格式的 C0 维度（块内行数）固定为 `BLOCK_CUBE = 16`（FP16/BF16/INT8）。对于 int8 立方体路径（S8S4/KCG），C0 为 `C0_SIZE_B8 = 32`（`tool_arch35.h:51`）。

ND2NZ 的 `dstNzC0Stride` 参数控制 C0 维度的步长，必须 ≥ `nValue` 且按 `BLOCK_CUBE` 对齐：

```cpp
nd2nzParams.dstNzC0Stride = CeilAlign(nd2nzParams.nValue, BLOCK_CUBE);
```

这保证了每个 16×16 块的行方向（C0）是连续的，且尾块补齐到 16 行。

---

## 3. Nd2NzParams 参数结构

ND2NZ 指令通过 `AscendC::Nd2NzParams` 结构配置（定义于 Ascend C API），各字段含义如下：

| 字段 | 类型 | 含义 | 典型取值 |
|---|---|---|---|
| `ndNum` | `uint16_t` | 要转换的 ND 矩阵数量（多矩阵步进搬运时 >1） | 1（单矩阵）/ `aL1MaxHalfCount_`（全载） |
| `nValue` | `uint16_t` | ND 矩阵的 N 维度（NZ 的外轴，即块内行数对应的方向） | `mAL1Len_`（非转置）或 `kAL1Len_`（转置） |
| `dValue` | `uint32_t` | ND 矩阵的 D 维度（NZ 的内轴，即块内列数对应的方向，即当前要搬运的 K 长度） | `kAL1Len_`（非转置）或 `mAL1Len_`（转置） |
| `srcDValue` | `uint32_t` | 源 ND 矩阵在 GM 中的行跨度（完整行的长度） | `tiling_->matmulTiling.Ka`（非转置）或 `M`（转置） |
| `srcNdMatrixStride` | `uint32_t` | 源 GM 中相邻 ND 矩阵间的跨度（0 = 单矩阵连续；>0 = 多矩阵交错搬运） | 0（单矩阵）/ `2 * dValue`（全载交错） |
| `dstNzC0Stride` | `uint16_t` | 目标 NZ 的 C0 步长（块内行间距） | `CeilAlign(nValue, BLOCK_CUBE)` |
| `dstNzNStride` | `uint16_t` | 目标 NZ 的 N 步长（相邻 N 块间的间距，以 C0 元素为单位） | 1（N 块连续） |
| `dstNzMatrixStride` | `uint32_t` | 目标 NZ 中相邻矩阵块间的跨度（0 = 单矩阵；>0 = 全载多块布局） | 0（单矩阵）/ `dstNzC0Stride * CeilAlign(dValue, BLOCK_CUBE)`（全载） |

### 3.1 参数约束

`weight_quant_batch_matmul_v2_msd_multicore.h:80-85` 与 `CheckDataCopyNd2nzParams`（`:99-108`）定义了 ND2NZ 参数的硬件约束：

| 参数 | 最小值 | 最大值 | 常量 |
|---|---|---|---|
| `nValue` | — | 16384 | `NVALUE_MAX` |
| `dValue` | — | 65535 | `DVALUE_MAX` |
| `srcDValue` | 1 | 65535 | `SRC_DVALUE_MIN` / `SRC_DVALUE_MAX` |
| `dstNzC0Stride` | 1 | 16384 | `DST_NZ_C0_STRIDE_MIN` / `DST_NZ_C0_STRIDE_MAX` |

```cpp
__aicore__ inline void CheckDataCopyNd2nzParams(uint32_t nValue, uint32_t dValue, uint32_t srcDValue,
                                                 uint32_t dstNzC0Stride)
{
    ascendc_assert(nValue <= NVALUE_MAX, "nValue should <= 16384");
    ascendc_assert(dValue <= DVALUE_MAX, "dValue should <= 65535");
    ascendc_assert(srcDValue >= SRC_DVALUE_MIN, "srcDValue should >= 1 ");
    ascendc_assert(srcDValue <= SRC_DVALUE_MAX, "srcDValue should <= 65535");
    ascendc_assert(dstNzC0Stride >= DST_NZ_C0_STRIDE_MIN, "dstNzC0Stride should >= 1");
    ascendc_assert(dstNzC0Stride <= DST_NZ_C0_STRIDE_MAX, "dstNzC0Stride should <= 16384");
}
```

### 3.2 nValue / dValue 与转置的关系

ND2NZ 的 `nValue` 和 `dValue` 取决于 A 矩阵是否转置（`aTrans`）。ND2NZ 的语义是：从 GM 的 ND 矩阵中取 `nValue × dValue` 的子块，按 NZ 格式写入 L1。其中 `nValue` 对应 NZ 的外轴（N1 方向，即 C0 块的行方向），`dValue` 对应内轴（K1 方向，即 C0 块的列方向）。

| 场景 | `nValue` | `dValue` | `srcDValue` | 语义 |
|---|---|---|---|---|
| **A 非转置**（`aTrans=false`） | `mAL1Len_`（M 方向块大小） | `kAL1Len_`（K 方向块大小） | `tiling_->matmulTiling.Ka`（GM 中完整 K 行长度） | NZ 的 N1 对应 M，K1 对应 K |
| **A 转置**（`aTrans=true`） | `kAL1Len_`（K 方向块大小） | `mAL1Len_`（M 方向块大小） | `tiling_->matmulTiling.M`（GM 中完整 M 行长度） | NZ 的 N1 对应 K，K1 对应 M |

> **直觉理解**：`nValue` 是 NZ 格式中"块内行数对应的方向"的长度，`dValue` 是"块内列数对应的方向"的长度。转置时 M 和 K 的角色互换。`srcDValue` 始终是 GM 中该方向的**完整行长度**（不是当前 tile 的大小），用于计算 GM 中的行间跨度。

---

## 4. RegBase 路径的 ND2NZ

### 4.1 CopyND2NZ 函数

`weight_quant_batch_matmul_v2_reg_base_common.h:803-844` 封装了 RegBase 路径的 A 矩阵 ND2NZ 转换：

```cpp
TEMPLATE_CLASS_PARAMS
__aicore__ inline void
WeightQuantBatchMatmulV2RegBaseCommonKernel<...>::CopyND2NZ(int al1PongFlag)
{
    AscendC::Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    if constexpr (aTrans) {
        nd2nzParams.nValue = kAL1Len_;      // 转置：nValue = K 块大小
        nd2nzParams.dValue = mAL1Len_;      //        dValue = M 块大小
        nd2nzParams.srcDValue = tiling_->matmulTiling.M;  // GM 中 M 方向完整行长度
    } else {
        nd2nzParams.nValue = mAL1Len_;      // 非转置：nValue = M 块大小
        nd2nzParams.dValue = kAL1Len_;      //          dValue = K 块大小
        nd2nzParams.srcDValue = tiling_->matmulTiling.Ka; // GM 中 K 方向完整行长度
    }
    nd2nzParams.srcNdMatrixStride = 0;      // 单矩阵，无跨矩阵步进
    nd2nzParams.dstNzC0Stride = CeilAlign(nd2nzParams.nValue, BLOCK_CUBE);  // C0 对齐到 16
    nd2nzParams.dstNzNStride = 1;           // N 块连续
    nd2nzParams.dstNzMatrixStride = 0;      // 单矩阵

    // 写入对应的 AL1 ping/pong 缓冲（1/2/4 buffer）
    if constexpr (L1_4BUFFER) {
        if (al1PongFlag == 0) {
            DataCopy(aL1LocalBuf0_, xGlobal_[aGmOffset_], nd2nzParams);
        } else if (al1PongFlag == 1) {
            DataCopy(aL1LocalBuf1_, xGlobal_[aGmOffset_], nd2nzParams);
        } else if (al1PongFlag == 2) {
            DataCopy(aL1LocalBuf2_, xGlobal_[aGmOffset_], nd2nzParams);
        } else {
            DataCopy(aL1LocalBuf3_, xGlobal_[aGmOffset_], nd2nzParams);
        }
    } else {
        if (al1PongFlag == 0) {
            DataCopy(aL1LocalBuf0_, xGlobal_[aGmOffset_], nd2nzParams);
        } else {
            DataCopy(aL1LocalBuf1_, xGlobal_[aGmOffset_], nd2nzParams);
        }
    }

    SetFlag<HardEvent::MTE2_MTE1>(al1PongFlag);   // 通知 MTE1 数据就绪
    WaitFlag<HardEvent::MTE2_MTE1>(al1PongFlag);  // 等待 MTE1 消费完（下一轮）
}
```

### 4.2 缓冲选择（1/2/4 buffer）

`al1PongFlag` 参数决定 ND2NZ 写入哪个 AL1 缓冲：

| `L1_4BUFFER` | 缓冲数 | `al1PongFlag` 取值 | 可选缓冲 |
|---|---|---|---|
| `true`（A16W4 NZ / MxFp4 NZ） | 4 | 0, 1, 2, 3 | `aL1LocalBuf0_` ~ `aL1LocalBuf3_` |
| `false`（A16W8 / A16W4 ND） | 2 | 0, 1 | `aL1LocalBuf0_`, `aL1LocalBuf1_` |

`al1PongFlag` 的值由 `GetAL1KNotFullloadNoReuse` 中的 `curAL1BufIdx_` 决定，该索引在 `0..al1pingpong_-1` 间轮转。每次调用 `CopyND2NZ` 后，`SetFlag<MTE2_MTE1>` 通知 MTE1 该 buffer 数据已就绪；下一轮调用前 `WaitFlag<MTE1_MTE2>` 等待 MTE1 读完该 buffer。

### 4.3 GM 偏移计算

`GetAL1KNotFullloadNoReuse`（`reg_base_common.h:1840-1869`）在调用 `CopyND2NZ` 前计算 GM 偏移 `aGmOffset_`：

```cpp
kAL1Offset_ = kAl1Idx * kAL1Size_;              // K 方向 L1 偏移
kAL1Len_ = Min(tiling_->kSize - kAL1Offset_, kAL1Size_);  // 实际 K 长度（尾块处理）
aGmOffset_ = mBlockOffset_ + curML0Idx_ * tiling_->matmulTiling.baseM;  // M 方向偏移
if constexpr (!aTrans) {
    aGmOffset_ *= tiling_->matmulTiling.Ka;     // 非转置：M偏移 × K行长度 + K偏移
    aGmOffset_ += kAL1Offset_;
} else {
    aGmOffset_ += kAl1Idx * tiling_->mSize;     // 转置：M偏移 + K偏移 × M行长度
}
```

| 场景 | GM 偏移公式 | 说明 |
|---|---|---|
| 非转置 | `(mOffset + curML0Idx × baseM) × Ka + kAL1Offset` | M 方向跳行（每行 Ka 元素），K 方向连续 |
| 转置 | `(mOffset + curML0Idx × baseM) + kAl1Idx × mSize` | M 方向连续，K 方向跳行（每行 mSize 元素） |

### 4.4 全载跳过

当 `fullloadKaIn1Buf_` 为真时（A 矩阵可全载入单个 L1 缓冲），`GetAL1KNotFullloadNoReuse` 在非首轮迭代直接返回，避免重复搬运：

```cpp
if (fullloadKaIn1Buf_) {
    if (kFactorIdx != 0 || curNL0Idx_ != 0) {
        return;  // A 已全载，跳过
    }
}
```

---

## 5. BasicBlock（N-first）路径的 ND2NZ

### 5.1 双缓冲模式（`CopyAAndBiasGmToL1`）

`cube_compute.h:228-270` 实现了 BasicBlock 路径的 A 矩阵搬运。当 `al1DbNum_ == DOUBLE_BUFFER_NUM`（`stepKa ≤ stepKb`，常规场景）时，每个 K 步搬运一个 A tile 到 ping 或 pong 缓冲：

```cpp
if (al1DbNum_ > SINGLE_BUFFER_NUM) {
    AscendC::Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    if constexpr (wqmmConfig.aTrans) {
        nd2nzParams.nValue = kbL1RealSize;       // 转置：nValue = K
        nd2nzParams.dValue = param.mL1Size;       //        dValue = M
        nd2nzParams.srcDValue = param.mSize;      // GM 中 M 方向完整行
    } else {
        nd2nzParams.nValue = param.mL1Size;       // 非转置：nValue = M
        nd2nzParams.dValue = kbL1RealSize;        //          dValue = K
        nd2nzParams.srcDValue = param.kSize;      // GM 中 K 方向完整行
    }
    nd2nzParams.srcNdMatrixStride = 0;
    nd2nzParams.dstNzC0Stride = CeilAlign(nd2nzParams.nValue, static_cast<uint16_t>(BLOCK_CUBE));
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 0;

    // ping/pong 交替：cvLoopIdx & 1 选择半区
    DataCopy(aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_], xGlobal_[aGmOffset], nd2nzParams);
}
```

**ping-pong 切换**：
- `cvLoopIdx & 1 == 0`：写入 ping 区（offset 0）。
- `cvLoopIdx & 1 == 1`：写入 pong 区（offset `aF16L1DbOffset_`）。

矢量核向 weightL1 的 ping 区写入反量化结果的同时，立方体核从 AL1 的 pong 区读取上一轮的 A 做 MMAD，反之亦然。

### 5.2 单缓冲全载模式（`CopyAGmToL1SingleBuffer`）

当 `al1DbNum_ == SINGLE_BUFFER_NUM`（`stepKa > stepKb`，M 小 K 大场景）时，A 矩阵一次性全载到 L1，后续所有 K 步复用。`cube_compute.h:186-226` 实现了两种全载策略：

#### 5.2.1 A0/A1 交错全载（`CheckMaxSpace` 通过）

```cpp
uint64_t maxSpace = CheckMaxSpace(param);
if (maxSpace > 0) {
    nd2nzParams.ndNum = aL1MaxHalfCount_;        // 前半区块数
    nd2nzParams.nValue = param.mL1Size;
    nd2nzParams.dValue = param.kbL1Size;
    nd2nzParams.srcDValue = param.kSize;
    nd2nzParams.srcNdMatrixStride = 2 * nd2nzParams.dValue;  // 隔块取（偶数块）
    nd2nzParams.dstNzC0Stride = CeilAlign(nd2nzParams.nValue, BLOCK_CUBE);
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = nd2nzParams.dstNzC0Stride *
                                    CeilAlign(nd2nzParams.dValue, BLOCK_CUBE);  // 块间步长
    DataCopy(aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_], xGlobal_[aGmOffset], nd2nzParams);

    nd2nzParams.ndNum = aL1Count_ - aL1MaxHalfCount_;  // 后半区块数
    DataCopy(aF16L1_[((cvLoopIdx + 1) & 1) * aF16L1DbOffset_], xGlobal_[aGmOffset + nd2nzParams.dValue],
             nd2nzParams);
}
```

**A0/A1 交错布局**：

```
L1A: |0|2|4|...      |1|3|5|...
     |A0: 偶数 K 块   |A1: 奇数 K 块
     |0 ~ 128KB       |128KB ~ 256KB
```

- `srcNdMatrixStride = 2 * dValue`：在 GM 中每隔一块取一块（偶数块 → A0，奇数块 → A1）。
- `dstNzMatrixStride = dstNzC0Stride * CeilAlign(dValue, BLOCK_CUBE)`：L1 中相邻 K 块的步长。
- 两次 `DataCopy`：第一次搬偶数块到 A0 区，第二次搬奇数块到 A1 区。

**消费侧寻址**（`LaunchMatmul` `:118-138`）：

```cpp
// block = kbOffset / kbL1Size  → 当前第几块
// blockOffset = block / 2       → 半区内偏移（偶数块在 A0，奇数块在 A1）
mmObj_.SetTensorA(aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_ +
                          CeilAlign(param.mL1Size, BLOCK_CUBE) *
                              (static_cast<uint64_t>(kbOffset) / (param.kbL1Size * 2) * param.kbL1Size)],
                  wqmmConfig.aTrans);
```

> **交错的目的**：全载单缓冲虽无 ping-pong 同步开销，但 A 数据量大时单次 `DataCopy` 会阻塞 MTE2 管道。拆为前半/后半两次搬运并交错放置到 A0/A1 两个半区，使 MTE2 可与 MTE1 部分重叠（搬后半时 MTE1 可读前半），在不引入双缓冲同步开销的前提下获得部分流水收益。

#### 5.2.2 尾块回退（`CheckMaxSpace` 不通过）

当 K 不能整分或空间不足时，退化为普通单次 `Nd2Nz`：

```cpp
else {
    nd2nzParams.ndNum = 1;
    if constexpr (wqmmConfig.aTrans) {
        nd2nzParams.nValue = param.kSize;
        nd2nzParams.dValue = param.mL1Size;
        nd2nzParams.srcDValue = param.mSize;
    } else {
        nd2nzParams.nValue = param.mL1Size;
        nd2nzParams.dValue = param.kSize;
        nd2nzParams.srcDValue = param.kSize;
    }
    nd2nzParams.srcNdMatrixStride = 0;
    nd2nzParams.dstNzC0Stride = CeilAlign(nd2nzParams.nValue, BLOCK_CUBE);
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 0;

    DataCopy(aF16L1_, xGlobal_[aGmOffset], nd2nzParams);
}
```

### 5.3 CheckMaxSpace 容量校验

`cube_compute.h:100-107` 判断是否可将 A 的多个 K 块放入单个 AL1 缓冲：

```cpp
__aicore__ inline uint64_t CheckMaxSpace(const BasicBlockOffsetParam& param)
{
    uint64_t maxSpace = aL1MaxHalfCount_ * param.kbL1Size * CeilAlign(param.mL1Size, BLOCK_CUBE);
    if (param.kbL1Size > 0 && param.kSize % param.kbL1Size == 0 && !wqmmConfig.aTrans &&
        maxSpace <= aF16L1DbOffset_) {
        return maxSpace;   // 可全载
    }
    return 0;              // 不可全载
}
```

**准入条件**：
1. `kbL1Size > 0`：K 块大小有效。
2. `kSize % kbL1Size == 0`：K 恰好可整分（无尾块）。
3. `!wqmmConfig.aTrans`：A 非转置（转置场景不支持全载）。
4. `maxSpace <= aF16L1DbOffset_`：前半区数据量 ≤ AL1 半区容量。

其中 `aL1Count_ = Ka / (baseK * stepKb)`（K 总块数，`cube_compute.h:386`），`aL1MaxHalfCount_ = CeilDiv(aL1Count_, 2)`（`:387`）。

### 5.4 GM 偏移计算

`CopyAAndBiasGmToL1`（`cube_compute.h:233-238`）计算 A 矩阵的 GM 偏移：

```cpp
int64_t aGmOffset;
if constexpr (!wqmmConfig.aTrans) {
    aGmOffset = param.mOffset * param.kSize + kaGmOffset;   // 非转置：mOffset × kSize + kOffset
} else {
    aGmOffset = kaGmOffset * param.mSize + param.mOffset;   // 转置：kOffset × mSize + mOffset
}
```

### 5.5 双缓冲数决策

`cube_compute.h:395-399` 根据 `stepKa` 与 `stepKb` 的关系决定 AL1 缓冲数：

```cpp
if (matmulTiling->stepKa > matmulTiling->stepKb) {
    al1DbNum_ = SINGLE_BUFFER_NUM;   // M 小 K 大：A 全载，单缓冲
} else {
    al1DbNum_ = DOUBLE_BUFFER_NUM;   // 常规：双缓冲 ping-pong
}
```

| 条件 | `al1DbNum_` | ND2NZ 模式 | 说明 |
|---|---|---|---|
| `stepKa > stepKb` | 1（单缓冲） | 全载 A0/A1 交错 / 尾块回退 | M 小 K 大，A 一次全载，K 迭代全部命中 L1 |
| `stepKa ≤ stepKb` | 2（双缓冲） | 每 K 步一次 ND2NZ | 常规场景，ping-pong 重叠 MTE2 与 MMAD |

---

## 6. VCV 路径的 ND2NZ

VCV（Vector-Cube-Vector）路径（`vcv_basic_block.h`）复用 BasicBlock 路径的 `cubeCompute_`（`WeightQuantBatchMatmulV2CubeCompute`），A 矩阵的 ND2NZ 搬运完全一致。

`IterateNzKnWithKAic`（`vcv_basic_block.h:230-250`）的 AIC 侧循环：

```cpp
for (uint64_t kbL1Offset = 0; kbL1Offset < curOffsetParam.kSize;
     kbL1Offset += curOffsetParam.kbL1Size, cvLoopIdx_++) {
    uint64_t kbL1RealSize = ...;
    cubeCompute_.WaitMTE1ToMTE2(cvLoopIdx_);
    cubeCompute_.CopyAAndBiasGmToL1(curOffsetParam, kbL1Offset, kbL1RealSize, curOffsetParam.nL1Size, cvLoopIdx_);
    WaitAivToAic<PIPE_MTE1>(SYNC_AIV_AIC_FLAG);   // 等待 AIV 把 weight 反量化写入 L1
    cubeCompute_.LaunchMatmul(weightS8L1_[...], kbL1Offset, kbL1RealSize, curOffsetParam, cvLoopIdx_);
    cubeCompute_.SetMTE1ToMTE2(cvLoopIdx_);
    SetAicToAiv<PIPE_MTE1>(SYNC_AIV_AIC_FLAG);
}
```

> VCV 路径的特殊之处在于：A 走 ND2NZ（与 BasicBlock 相同），但 B（weight）是 INT8 格式（S8S4 路径），由 AIV 反量化后从 UB 经 MTE3 写入 L1 的 `weightS8L1_`，不走 ND2NZ。

---

## 7. MSD 路径的 ND2NZ

### 7.1 A 矩阵 ND2NZ（MSD Split-K）

`weight_quant_batch_matmul_v2_msd_split_k.h:1544-1561` 的 `GetCopyInAL1Params` 配置 A 矩阵的 ND2NZ 参数：

```cpp
__aicore__ inline void GetCopyInAL1Params(Nd2NzParams& nd2nzParams, uint64_t& kOffset,
                                           uint64_t l1BaseKa, uint64_t l1BaseM)
{
    nd2nzParams.ndNum = 1;
    nd2nzParams.nValue = l1BaseM;
    if constexpr (IsSameType<wType, int4b_t>::value) {
        nd2nzParams.dValue = l1BaseKa >> 1;            // INT4：dValue 减半
        nd2nzParams.srcDValue = tiling_->v1BaseK >> 1; // INT4：srcDValue 减半
        kOffset = kOffset >> 1;
    } else {
        nd2nzParams.dValue = l1BaseKa;
        nd2nzParams.srcDValue = tiling_->v1BaseK;
    }
    nd2nzParams.srcNdMatrixStride = 0;
    nd2nzParams.dstNzC0Stride = CeilDiv(nd2nzParams.nValue, BLOCK_CUBE) * BLOCK_CUBE;
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 0;
}
```

> **INT4 特殊处理**：当 weight 为 `int4b_t` 时，A 矩阵在预处理阶段已按 `v1BaseK` 连续排列，且 4-bit 打包（2 个 4-bit 元素共用 1 字节）。因此 `dValue` 和 `srcDValue` 均右移 1 位（`>> 1`），以字节为单位计算偏移。

#### 7.1.1 PerGroup 场景的 A 矩阵预处理偏移

PerGroup 反量化场景下，A 矩阵在预处理阶段被**展开为 INT8 格式**（`aUnfoldGlobalInt8_`），并按 group 重新排列。`CopyInAL1`（`msd_split_k.h:1568-1609`）中的 GM 偏移计算与常规场景不同：

```cpp
if (antiQuantType == QuantType::PER_GROUP) {
    uint64_t curKOffset = (curGroupId_ + kIdx) * tiling_->groupSize;
    if constexpr (IsSameType<wType, int4b_t>::value) {
        aOffset = curKOffset / tiling_->v1BaseK * aUnfoldSizeS8_ +
                  ((mOffset * tiling_->v1BaseK) >> 1) +
                  ((curKOffset % tiling_->v1BaseK) >> 1);
    } else {
        aOffset = curKOffset / tiling_->v1BaseK * aUnfoldSizeS8_ +
                  mOffset * tiling_->v1BaseK +
                  curKOffset % tiling_->v1BaseK;
    }
}
```

**PerGroup 偏移的三段式计算**：
1. `curKOffset / v1BaseK * aUnfoldSizeS8_`：定位到当前 group 所在的「v1BaseK 行段」。预处理后 A 按 `v1BaseK` 为单位分行存储，每段大小为 `aUnfoldSizeS8_`。
2. `mOffset * v1BaseK`（INT8）或 `(mOffset * v1BaseK) >> 1`（INT4）：段内 M 方向偏移。
3. `curKOffset % v1BaseK`（INT8）或 `(curKOffset % v1BaseK) >> 1`（INT4）：段内 K 方向剩余偏移。

> **为什么 PerGroup 需要预处理 A**：PerGroup 反量化要求沿 K 方向每 `groupSize` 个元素切换 scale。为使 MMAD 的 K 分块与 group 边界对齐，预处理将 A 按 `v1BaseK`（= groupSize 的倍数）重排为连续行，使 ND2NZ 的 `srcDValue = v1BaseK` 能正确描述 GM 中的行跨度。展开后 A 从 FP16 变为 INT8（或 INT4 打包），`DataCopy` 时用 `ReinterpretCast<int8_t>()` 搬运。

### 7.2 B 矩阵 ND2NZ（MSD Split-K）

`weight_quant_batch_matmul_v2_msd_split_k.h:1631-1672` 的 `CopyInBL1Nd` 对 B 矩阵（weight，ND 格式）做 ND2NZ：

```cpp
__aicore__ inline void CopyInBL1Nd(const LocalTensor<wType>& bL1Tensor, uint64_t nOffset,
                                    uint64_t kOffset, uint64_t l1RealN, uint64_t l1BaseKb)
{
    uint64_t bOffset = 0;
    Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    if constexpr (bTrans) {
        nd2nzParams.nValue = l1RealN;          // 转置：nValue = N
        nd2nzParams.dValue = l1BaseKb;         //        dValue = K
        nd2nzParams.srcDValue = tiling_->kSize;
        bOffset = nOffset * nd2nzParams.srcDValue + kOffset;
    } else {
        nd2nzParams.nValue = l1BaseKb;         // 非转置：nValue = K
        nd2nzParams.dValue = l1RealN;          //          dValue = N
        nd2nzParams.srcDValue = tiling_->nSize;
        bOffset = kOffset * nd2nzParams.srcDValue + nOffset;
    }
    nd2nzParams.srcNdMatrixStride = 0;
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 0;

    if constexpr (IsSameType<wType, int4b_t>::value) {
        nd2nzParams.dValue = nd2nzParams.dValue >> 1;
        nd2nzParams.srcDValue = nd2nzParams.srcDValue >> 1;
        bOffset = bOffset >> 1;
    }
    uint16_t nValueAlignSize = static_cast<uint16_t>(BLOCK_CUBE);
    if constexpr (!bTrans) {
        // 非转置场景下，根据 load2d transpose 指令要求，控制 mte2 上尾块数据间隔
        if constexpr (IsSameType<wType, int4b_t>::value) {
            nValueAlignSize = INT4_BLOCK_SIZE;
        } else {
            nValueAlignSize = INT8_BLOCK_SIZE;
        }
    }
    nd2nzParams.dstNzC0Stride = CeilDiv(nd2nzParams.nValue, nValueAlignSize) * nValueAlignSize;
    DataCopy(bL1Tensor.template ReinterpretCast<int8_t>(), wGlobal_[bOffset], nd2nzParams);
}
```

**B 矩阵 ND2NZ 的关键差异**：
1. **转置方向相反**：B 矩阵非转置时 `nValue = K`（因为 B 在矩阵乘中是右矩阵，NZ 的 N1 对应 K），与 A 矩阵非转置时 `nValue = M` 不同。
2. **INT4 打包**：`dValue`、`srcDValue`、`bOffset` 均右移 1 位。
3. **非转置的 C0 对齐**：B 非转置时，`dstNzC0Stride` 按 `INT4_BLOCK_SIZE` 或 `INT8_BLOCK_SIZE` 对齐（而非 `BLOCK_CUBE`），这是 load2d transpose 指令对尾块数据间隔的要求。
4. **类型重解释**：`bL1Tensor.template ReinterpretCast<int8_t>()`——4-bit / 8-bit weight 统一按 `int8_t` 搬运。
5. **PerGroup 偏移修正**：非转置 PerGroup 场景下，`bOffset` 改为 `(curGroupId_ * groupSize + kOffset) * srcDValue + nOffset`（`:1647-1649`），将 K 偏移从全局 `kOffset` 调整为 group-aware 的绝对 K 位置，因为 PerGroup 下 weight 按 group 在 GM 中连续排列。

### 7.3 B 矩阵多块预加载（MSD 多核）

#### 7.3.1 BL1PreLoad 分派

`BL1PreLoad`（`msd_multicore.h:894-911`）是 MSD 多核路径 B 矩阵预加载的入口，根据 weight 格式分派到两个子函数：

```cpp
__aicore__ inline void BL1PreLoad(TPipe* tPipe)
{
    if ASCEND_IS_AIV { return; }                          // 仅 AIC 执行
    if (curBlockIdx_ > tiling_->cubeBlockDimN - 1) { return; }  // 防止越界
    if constexpr (IsSameType<wType, int4b_t>::value) { return; } // INT4 不走预加载

    if constexpr (weightFormat == CubeFormat::NZ) {
        BL1PreLoadNz(tPipe);   // weight 已是 NZ 格式 → 普通 DataCopyParams 搬运
    } else {
        BL1PreLoadNd(tPipe);   // weight 为 ND 格式 → ND2NZ 格式转换搬运
    }
}
```

| 子函数 | weight 格式 | 搬运方式 | 参数结构 |
|---|---|---|---|
| `BL1PreLoadNd`（`:918-970`） | ND | `DataCopy(Nd2NzParams)` | ND→NZ 格式转换 |
| `BL1PreLoadNz`（`:977-1040+`） | NZ | `DataCopy(DataCopyParams)` | NZ→NZ 直接搬运（无格式转换） |

> INT4 weight 不走预加载路径（`BL1PreLoad` 直接 return），因为 4-bit 打包使得 stride 计算与 ND2NZ 参数语义不兼容，改由主循环逐块搬运。

#### 7.3.2 BL1PreLoadNd 的多块 ND2NZ 预加载

`BL1PreLoadNd`（`msd_multicore.h:918-970`）实现了 B 矩阵的多块 ND2NZ 预加载：

```cpp
Nd2NzParams nd2nzParams;
CheckDataCopyNd2nzParams(nValue, dValue, srcDValue, dstNzC0Stride);
SetDataCopyNd2nzParams(nd2nzParams, nValue, dValue, srcDValue, dstNzC0Stride);

LocalTensor<int8_t> bL1Tensor = bL1Tbuf_.template Get<int8_t>();
DataCopy(bL1Tensor, wGlobal_[weightOffset], nd2nzParams);
for (uint32_t times = 1; times < tiling_->preloadTimes; times++) {
    if constexpr (bTrans) {
        nd2nzParams.dValue = kOffset + bL1KSize > tiling_->kSize ?
                              tiling_->kSize - kOffset : nd2nzParams.dValue;  // 尾块裁剪
    }
    DataCopy(bL1Tensor, wGlobal_[weightOffset + bGlobalStep * times], nd2nzParams);
    kOffset += bL1KSize;
}
```

**`bGlobalStep`——GM 中相邻预加载块间的步长**：

| `bTrans` | `bGlobalStep` | 含义 |
|---|---|---|
| `true`（转置） | `bL1KSize` | GM 中 weight 按行主序 `[N, K]`，转置时每次沿 K 方向步进一个 `bL1KSize` |
| `false`（非转置） | `bL1KSize * nSize` | GM 中 weight 按行主序 `[K, N]`，非转置时每次沿 K 方向步进一行（`nSize` 元素）|

> 所有预加载块写入**同一个** `bL1Tensor`（覆盖式），因为预加载的目的是提前把 B 的 GM 数据拉入 L2 Cache（类似 PreloadA 的 L2 预热策略）。主循环正式搬运时命中 L2，减少 GM 带宽压力。

`SetDataCopyNd2nzParams`（`:110-120`）是一个封装函数，统一设置 ND2NZ 参数：

```cpp
__aicore__ inline void SetDataCopyNd2nzParams(Nd2NzParams& nd2nzParams, uint32_t nValue, uint32_t dValue,
                                               uint32_t srcDValue, uint32_t dstNzC0Stride)
{
    nd2nzParams.ndNum = 1;
    nd2nzParams.nValue = nValue;
    nd2nzParams.dValue = dValue;
    nd2nzParams.srcNdMatrixStride = 0;
    nd2nzParams.srcDValue = srcDValue;
    nd2nzParams.dstNzC0Stride = dstNzC0Stride;
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 0;
}
```

---

## 8. Custom NZ Split-K 路径的 ND2NZ

`weight_quant_batch_matmul_v2_custom_nz_splitk.h:1073-1102` 实现了 Custom NZ Split-K 路径的 A 矩阵 ND2NZ：

```cpp
Nd2NzParams nd2nzParams;
nd2nzParams.ndNum = 1;
nd2nzParams.nValue = computeParams.cubeSingleM;
nd2nzParams.dValue = computeParams.curSingleK;
nd2nzParams.srcDValue = tiling_->kSize;
nd2nzParams.srcNdMatrixStride = 0;
nd2nzParams.dstNzNStride = 1;
nd2nzParams.dstNzC0Stride = CeilDiv(nd2nzParams.nValue, static_cast<uint16_t>(BLOCK_CUBE)) * BLOCK_CUBE;
DataCopy(aL1Tensor, xGlobal_[aOffset], nd2nzParams);
```

该路径的 ND2NZ 与 RegBase 路径结构一致，但 `nValue` 直接使用 `cubeSingleM`（单核 M），`dValue` 使用 `curSingleK`（当前 K 块），`srcDValue` 使用全局 `kSize`。

### 8.1 全载变体（CopyInAL1FullLoad）

当模板参数 `aL1FullLoad = true` 时（M 小 K 大，A 可全载入 L1），Custom NZ Split-K 使用 `CopyInAL1FullLoad`（`custom_nz_splitk.h:1090-1103`）替代 `CopyInAL1`：

```cpp
__aicore__ inline void CopyInAL1FullLoad(ComputeParams& computeParams, LocalTensor<xType>& aL1Tensor, uint32_t aL1Index)
{
    uint64_t aOffset = computeParams.mLoopIdx * tiling_->cubeSingleM * tiling_->kSize +
                       cubeKDimIdx_ * tiling_->singleCoreK + computeParams.kLoopIdx * tiling_->singleK;
    Nd2NzParams nd2nzParams;
    nd2nzParams.nValue = computeParams.cubeSingleM;
    nd2nzParams.dstNzC0Stride = CeilDiv(nd2nzParams.nValue, static_cast<uint16_t>(BLOCK_CUBE)) * BLOCK_CUBE;
    nd2nzParams.srcNdMatrixStride = 0;
    nd2nzParams.dValue = computeParams.curSingleK;
    nd2nzParams.srcDValue = tiling_->kSize;
    nd2nzParams.ndNum = 1;
    nd2nzParams.dstNzNStride = 1;
    DataCopy(aL1Tensor[aL1Index], xGlobal_[aOffset], nd2nzParams);
}
```

与 `CopyInAL1` 的区别：
1. **入参不同**：接收外部传入的 `aL1Tensor` 和 `aL1Index`（支持手动管理 L1 缓冲偏移），而非从 `inQueueAL1_` 分配。
2. **无队列管理**：不调用 `AllocTensor`/`EnQue`，全载模式下缓冲由外层循环直接管理。
3. **写入偏移**：`DataCopy(aL1Tensor[aL1Index], ...)` 将不同 K 块写入 L1 的不同偏移位置，实现单缓冲多块复用。

> 这与 BasicBlock 路径的 `CopyAGmToL1SingleBuffer`（section 5.2）类似：全载模式下 A 一次搬运、多次复用，避免每个 K 步重复 MTE2。区别在于 Custom NZ Split-K 不使用 A0/A1 交错，而是简单的线性偏移。

---

## 9. 转置场景的 256 对齐优化

`op_host/op_tiling/weight_quant_batch_matmul_v2_compute_matmul_tiling.cpp:290-296` 在 Host 侧 tiling 阶段对转置场景的 Kb 做 256 对齐，以提高 ND2NZ 效率：

```cpp
if (params.transB && params.kbAlign) {
    // 转置且 kbAlign 为 true 场景，内轴需 256 对齐以提高 nd2nz 效率
    uint64_t kAlign = ops::CeilAlign(params.kSize, static_cast<uint64_t>(256));
    if (kAlign < MAX_SHAPE_DIM) {
        matmulTiling.Kb = kAlign;
    }
}
```

**原理**：ND2NZ 指令在搬运转置矩阵时，内轴（K 方向）如果按 256 元素对齐，可以最大化每次 `DataCopy` 的搬运效率（256 元素 = 512B for FP16 = 2 个 cache line），减少搬运次数和尾块开销。`Kb` 被对齐后，`srcDValue` 使用对齐后的值，GM 中的行跨度更规整。

> 同样的 256 对齐逻辑也出现在 `weight_quant_batch_matmul_v2_tiling_custom.cpp:656` 和 `weight_quant_batch_matmul_v2_weight_nz_tiling.cpp:998`。

---

## 10. MTE2 管道同步

ND2NZ 运行在 AIC 的 **MTE2 管道**（GM→L1 搬运）。MTE2 与 MTE1（L1→L0 搬运）之间通过 `HardEvent::MTE2_MTE1` 和 `HardEvent::MTE1_MTE2` 同步：

```
时间线 ──────────────────────────────────────────────────────▶

MTE2:  │ ND2NZ(buf0) │ ND2NZ(buf1) │ ND2NZ(buf0) │ ...
         ↓ SetFlag      ↓ SetFlag      ↓ SetFlag
MTE1:  │              │ wait buf0    │ wait buf1   │ ...
                        ↑ WaitFlag      ↑ WaitFlag
        ← MTE2_MTE1 →  ← MTE1_MTE2 →
         (MTE2 通知     (MTE1 通知
          MTE1 可读)    MTE2 可写)
```

### 10.1 RegBase 路径同步

`CopyND2NZ`（`reg_base_common.h:842-843`）在 `DataCopy` 后立即 `SetFlag<MTE2_MTE1>`，通知 MTE1 该 buffer 数据就绪：

```cpp
SetFlag<HardEvent::MTE2_MTE1>(al1PongFlag);   // 通知 MTE1: buf[al1PongFlag] 可读
WaitFlag<HardEvent::MTE2_MTE1>(al1PongFlag);  // 等待 MTE1 消费完 buf[al1PongFlag]（下一轮）
```

> 注意：`WaitFlag<MTE2_MTE1>` 在 `CopyND2NZ` 内部，看似在 `SetFlag` 后立即 `WaitFlag`，但由于硬件事件队列的 FIFO 特性，`WaitFlag` 会等到**下一轮**该 buffer 的 MTE1 消费完成。首次调用时 `InitL1Buffer` 已预 `SetFlag<MTE1_MTE2>`，故不会阻塞。

在 `GetAL1KNotFullloadNoReuse`（`:1855`）调用 `CopyND2NZ` 前，先 `WaitFlag<MTE1_MTE2>` 等待 MTE1 读完该 buffer：

```cpp
WaitFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[curAL1BufIdx_]);
// ... 计算 GM 偏移 ...
CopyND2NZ(curAL1BufIdx_);  // 内含 SetFlag<MTE2_MTE1> + WaitFlag<MTE2_MTE1>
```

### 10.2 BasicBlock 路径同步

BasicBlock 路径使用统一的 `cubeEventIdMte2ToMte1_` 事件 ID（`cube_compute.h:268-269`）：

```cpp
SetFlag<HardEvent::MTE2_MTE1>(cubeEventIdMte2ToMte1_);
WaitFlag<HardEvent::MTE2_MTE1>(cubeEventIdMte2ToMte1_);
```

双缓冲时额外使用 `cubeEventIdsMte1ToMte2_[0/1]` 做 ping/pong 同步（`WaitMTE1ToMTE2`/`SetMTE1ToMTE2`，`:163-183`）：

```cpp
__aicore__ inline void WaitMTE1ToMTE2(uint64_t cvLoopIdx)
{
    // 双缓冲时首次使用不需 Wait（InitSync 已预 Set）
    if (al1DbNum_ > SINGLE_BUFFER_NUM && cvLoopIdx >= DOUBLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);
    }
}

__aicore__ inline void SetMTE1ToMTE2(uint64_t cvLoopIdx)
{
    if (al1DbNum_ > SINGLE_BUFFER_NUM) {
        SetFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);
    }
}
```

单缓冲全载时，`WaitMTE1ToMTE2`/`SetMTE1ToMTE2` 均为 no-op（`al1DbNum_ <= SINGLE_BUFFER_NUM`），因为全载后无需重复 MTE2。`ClearAFullLoadFlag()`（`:293-299`）在每个 N 块结束时插入一次 `MTE1_MTE2` Set/Wait，清除全载模式下遗留的同步标记。

### 10.3 EndSync 迭代结束同步

`EndSync`（`cube_compute.h:273-290`）在每个 N 块的 K 循环结束后调用，完成收尾同步：

```cpp
__aicore__ inline void EndSync(uint64_t cvLoopIdx)
{
    // cvLoopIdx > 1: 等待最后一个 ping/pong buffer 的 MTE1 完成
    if (cvLoopIdx > 1 && al1DbNum_ > SINGLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[cvLoopIdx & 1]);
    }
    // cvLoopIdx > 0: 等待另一个 buffer 的 MTE1 完成
    if (cvLoopIdx > 0 && al1DbNum_ > SINGLE_BUFFER_NUM) {
        WaitFlag<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[(cvLoopIdx + 1) & 1]);
    }
    // 释放所有 event ID
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(tempEventIdsMte1ToMte2[1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(cubeEventIdMte2ToMte1_);
}
```

> **两段 Wait 的原因**：双缓冲模式下，最后一次 ND2NZ 搬运后，ping 和 pong 两个 buffer 可能都还有未消费的数据。`cvLoopIdx & 1` 等待当前 buffer，`(cvLoopIdx + 1) & 1` 等待另一个 buffer，确保两个 buffer 的 MTE1 均完成后才释放 event ID。单缓冲模式下 `al1DbNum_ <= SINGLE_BUFFER_NUM`，两段 Wait 均跳过。

---

## 11. 各路径 ND2NZ 模式总结

### 11.1 模式对照表

| 路径 | 函数 | `ndNum` | `srcNdMatrixStride` | `dstNzMatrixStride` | 缓冲模式 | 同步方式 |
|---|---|---|---|---|---|---|
| **RegBase** | `CopyND2NZ` | 1 | 0 | 0 | 1/2/4 buffer ping-pong | `MTE2_MTE1` per buffer |
| **BasicBlock（双缓冲）** | `CopyAAndBiasGmToL1` | 1 | 0 | 0 | 2 buffer ping-pong | 统一 `cubeEventIdMte2ToMte1_` + per-buffer `MTE1_MTE2` |
| **BasicBlock（全载）** | `CopyAGmToL1SingleBuffer` | `aL1MaxHalfCount_` | `2 * dValue` | `dstNzC0Stride * CeilAlign(dValue, 16)` | 单 buffer A0/A1 交错 | 无 ping-pong（全载一次） |
| **BasicBlock（尾块）** | `CopyAGmToL1SingleBuffer` | 1 | 0 | 0 | 单 buffer | 无 ping-pong |
| **VCV** | `CopyAAndBiasGmToL1`（复用） | 同 BasicBlock | 同 BasicBlock | 同 BasicBlock | 同 BasicBlock | 同 BasicBlock + 跨核同步 |
| **MSD Split-K（A）** | `GetCopyInAL1Params` + `CopyInAL1` | 1 | 0 | 0 | ping/pong | `SyncProcessor<MTE1_MTE2>` |
| **MSD Split-K（A, PerGroup）** | `CopyInAL1`（含预处理偏移） | 1 | 0 | 0 | ping/pong | `SyncProcessor<MTE1_MTE2>` |
| **MSD Split-K（B）** | `CopyInBL1Nd` | 1 | 0 | 0 | — | `SyncProcessor` |
| **MSD 多核（B, ND）** | `BL1PreLoadNd` + `SetDataCopyNd2nzParams` | 1 | 0 | 0 | 多次 DataCopy（覆盖式预热 L2） | — |
| **MSD 多核（B, NZ）** | `BL1PreLoadNz` + `DataCopyParams` | — | — | — | 多次 DataCopy | — |
| **Custom NZ Split-K（A）** | `CopyInAL1` | 1 | 0 | 0 | 队列管理（`inQueueAL1_`） | — |
| **Custom NZ Split-K（A 全载）** | `CopyInAL1FullLoad` | 1 | 0 | 0 | 外部缓冲管理（线性偏移） | — |
| **Weight-NZ 性能路径（软件）** | `TransNd2Nz`（V 管道 Muls） | — | — | — | UB 内 ping/pong | `MTE2_V` / `V_MTE3` |

### 11.2 ND2NZ 数据流全景

```
┌─────────────────────────────────────────────────────────────────────┐
│                        GM (HBM, ND 格式)                             │
│   A 矩阵 [M, K] (行主序)          B 矩阵 [K, N] (行主序/NZ)          │
└──────────┬──────────────────────────────────┬───────────────────────┘
           │ MTE2                             │ MTE2 (库托管/ND2NZ)
           │ DataCopy(Nd2NzParams)            │
           ▼                                  ▼
┌─────────────────────────┐    ┌──────────────────────────────────────┐
│  L1 AL1 (NZ 格式)        │    │  L1 BL1 (NZ 格式)                     │
│  [N1, K1, K0=16, N0=16] │    │  [N1, K1, K0=16, N0=16]              │
│  ping / pong / 4-buffer │    │  ping / pong                         │
│  或 A0/A1 交错全载       │    │  (反量化后从 UB→L1, 或低比特直接)      │
└──────────┬──────────────┘    └──────────────────┬───────────────────┘
           │ MTE1                                 │ MTE1
           ▼                                      ▼
┌─────────────────────┐               ┌─────────────────────┐
│  L0A (NZ 格式)       │               │  L0B (NZ 格式)       │
│  [N1, K1, 16, 16]   │               │  [N1, K1, 16, 16]   │
└──────────┬──────────┘               └──────────┬──────────┘
           │                                     │
           └──────────────┬──────────────────────┘
                          ▼
                   ┌──────────────┐
                   │  MMAD (L0C)  │  L0A × L0B → L0C
                   └──────┬───────┘
                          │ FIXP
                          ▼
                   ┌──────────────┐
                   │  GM (y)      │  L0C → GM
                   └──────────────┘
```

---

## 12. 4-bit 类型的特殊处理

当 weight 为 `int4b_t` 或 `fp4x2_e2m1_t`（4-bit 打包，2 个元素共用 1 字节）时，ND2NZ 参数需要特殊调整：

### 12.1 B 矩阵（weight）的 4-bit 处理

`CopyInBL1Nd`（`msd_split_k.h:1656-1660`）：

```cpp
if constexpr (IsSameType<wType, int4b_t>::value) {
    nd2nzParams.dValue = nd2nzParams.dValue >> 1;       // dValue 减半（字节单位）
    nd2nzParams.srcDValue = nd2nzParams.srcDValue >> 1; // srcDValue 减半
    bOffset = bOffset >> 1;                              // GM 偏移减半
}
```

**原因**：4-bit 元素 2 个打包在 1 字节中。ND2NZ 指令以字节为单位搬运，因此元素数需除以 2 转换为字节数。

### 12.2 A 矩阵的 4-bit 处理（MSD Split-K）

`GetCopyInAL1Params`（`msd_split_k.h:1548-1551`）：

```cpp
if constexpr (IsSameType<wType, int4b_t>::value) {
    nd2nzParams.dValue = l1BaseKa >> 1;
    nd2nzParams.srcDValue = tiling_->v1BaseK >> 1;
    kOffset = kOffset >> 1;
}
```

> **注意**：A 矩阵本身是 FP16/BF16，但在 A16W4 场景下，MSD Split-K 路径的 A 矩阵在预处理阶段被展开为 INT8 格式（`aUnfoldGlobalInt8_`），且 K 方向按 group 打包。因此 `dValue` 和 `srcDValue` 按 INT8 字节数计算。当 weight 为 INT4 时，预处理后的 A 也按 4-bit 打包存储，故同样需要 `>> 1`。

### 12.3 C0 对齐差异

| 矩阵 | 场景 | `dstNzC0Stride` 对齐粒度 | 常量值 | 原因 |
|---|---|---|---|---|
| A 矩阵 | 所有路径 | `BLOCK_CUBE` (16) | 16 | A 为 FP16/BF16，C0 = 16 |
| B 矩阵（转置） | MSD | `BLOCK_CUBE` (16) | 16 | 转置时按标准 NZ 对齐 |
| B 矩阵（非转置，INT8） | MSD | `INT8_BLOCK_SIZE` | **32**（`tool.h:176`） | load2d transpose 指令要求 |
| B 矩阵（非转置，INT4） | MSD | `INT4_BLOCK_SIZE` | **64**（`tool.h:175`） | load2d transpose 指令要求 |
| B 矩阵（int8 cube / S8S4） | VCV | `C0_SIZE_B8` (32) | 32（`tool_arch35.h:51`） | int8 立方体路径 C0 = 32 |

> **INT4_BLOCK_SIZE = 64 vs INT8_BLOCK_SIZE = 32 的来源**：这两个常量定义于 `op_kernel/tool.h:175-176`。4-bit 打包后 1 字节含 2 个元素，故 INT4 的对齐粒度（64 元素 = 32 字节）是 INT8（32 元素 = 32 字节）的两倍元素数，但**字节数相同**（均为 32B = 一个 `ONE_BLK_SIZE`）。这保证了 load2d transpose 指令在 4-bit / 8-bit 场景下均按 32 字节块对齐访问 GM。

---

## 13. 硬件 ND2NZ 与软件 TransNd2Nz 对比

除了上述 MTE2 管道的硬件 ND2NZ 指令（`DataCopy(Nd2NzParams)`）外，算子中还存在一条**软件实现的 ND→NZ 转换路径**——`TransNd2Nz`（`weight_quant_batch_matmul_v2_weight_nz_performance_base.h:617-646`），用于 Weight-NZ 性能路径中 A 矩阵在 UB 内的格式转换。

### 13.1 TransNd2Nz 实现

`TransNd2Nz` 通过 **Vector 管道的 `Muls` 指令**（乘以 1.0）在 UB 中完成 ND→NZ 的重排：

```cpp
__aicore__ inline void TransNd2Nz(LocalTensor<xType> srcUbLocal, LocalTensor<xType> dstUbLocal,
                                   int32_t outerDim, int32_t innerDim, int32_t innerLen)
{
    int64_t mask = 128;
    int32_t repeatCnt = 2 * outerDim;
    UnaryRepeatParams repeatParams;
    repeatParams.dstBlkStride = 1;
    repeatParams.srcBlkStride = innerLen;
    repeatParams.dstRepStride = REPEAT_BLOCK_NUM;
    repeatParams.srcRepStride = REPEAT_BLOCK_NUM * innerLen;
    for (int32_t repeatIdx = 0; repeatIdx < repeatLoop; ++repeatIdx) {
        for (int32_t loopIdx = 0; loopIdx < innerDim; loopIdx++) {
            int32_t srcOffset = loopIdx * BLOCK_CUBE + ...;
            int32_t dstOffset = loopIdx * outerDim * BLOCK_CUBE * BLOCK_CUBE + ...;
            Muls(dstUbLocal[dstOffset], srcUbLocal[srcOffset], static_cast<xType>(1.0), mask, 255, repeatParams);
        }
    }
}
```

> `Muls(dst, src, 1.0)` 等价于 `Copy`，但通过 `srcBlkStride` / `dstBlkStride` / `srcRepStride` / `dstRepStride` 的巧妙设置，使得源 ND 数据在读取时按行跨度跳步、目标 NZ 数据在写入时按块连续，从而实现格式转换。本质是**利用 Vector 指令的 stride 寻址来完成矩阵重排**。

### 13.2 两条路径的对比

| 维度 | 硬件 ND2NZ（MTE2 指令） | 软件 TransNd2Nz（V 管道 Muls） |
|---|---|---|
| **执行管道** | MTE2（GM→L1 搬运） | V（UB 内计算） |
| **数据路径** | GM → L1（一步完成搬运+转换） | GM → UB（MTE2）→ UB 内转换（V）→ L1（MTE3） |
| **中间存储** | 无（直接 GM→L1） | 需 UB 中转（AUB ping/pong + NZ 中间区） |
| **吞吐** | 高（硬件专用格式转换单元） | 中（占用 Vector 算力与 UB 带宽） |
| **灵活性** | 受 `Nd2NzParams` 硬件约束限制 | 任意 stride 组合（`UnaryRepeatParams`） |
| **适用场景** | A 矩阵 GM→L1（所有 arch35 路径） | Weight-NZ 性能路径 A 矩阵 UB 内转换 |
| **源码位置** | `DataCopy(Nd2NzParams)` 各路径 | `weight_nz_performance_base.h:617-646` |

> **为什么 Weight-NZ 路径用软件转换**：Weight-NZ 性能路径中，A 矩阵需在 AIV 的 UB 内先做 ND→NZ 转换再送入 L1，因为该路径 AIV 需对 A 做 PerToken scale 处理（反量化 Y 输出）。A 数据已在 UB 中，走软件 TransNd2Nz 可直接在 UB 内完成转换，无需再回到 GM 用硬件 ND2NZ 重新搬运。

### 13.3 TransNz2Nd（反向转换）

同一文件还提供了反向的 NZ→ND 转换 `TransNz2Nd`（`:652-690+`），用于把 L0C 的 NZ 格式结果转为 ND 输出。同样使用 `Muls` + stride 寻址实现，将 NZ 分块数据重排为行主序。

---

## 14. Intrinsic_data_move_out2l1_nd2nz 标志

SOC 能力标志 `Intrinsic_data_move_out2l1_nd2nz` 表示硬件是否支持 ND2NZ 指令（`DataCopy` 配合 `Nd2NzParams`）。该标志在 Host 侧 tiling 的 `compileInfo` 中配置，用于路径选择：

| 路径 | `Intrinsic_data_move_out2l1_nd2nz` | 说明 |
|---|---|---|
| RegBase | `false` | 自行使用 ND2NZ，不依赖库的 intrinsic 判断 |
| BasicBlock / Adaptive Split | `false` | 同上 |
| Custom / Custom Split-K / MSD | `false` | 同上 |
| ASW | `true` | 库托管（`MatmulImpl`），库内部使用 ND2NZ |
| IterBatch | `true` | 库托管（`MatmulImpl`），库内部使用 ND2NZ |

> ASW 与 IterBatch 路径将 L1 管理委托给 `matmul::MatmulImpl` 库，kernel 本身不包含 `Nd2NzParams` 调用。库内部根据 `matmulTiling` 的 `depthA1`/`stepKa` 等参数自动完成 GM→L1 的 ND2NZ 搬运。因此这两个路径的 `Intrinsic_data_move_out2l1_nd2nz` 设为 `true`，表示依赖该 intrinsic。

---

## 15. 性能优化要点

### 15.1 全载避免重复 MTE2

当 A 矩阵可全载入单个 AL1 缓冲时（`stepKa > stepKb`，M 小 K 大场景），采用单缓冲全载策略。全载一次后，所有 K 步迭代全部命中 L1，MTE2 带宽全部留给 weight 反量化产物的 UB→L1 搬运。

### 15.2 A0/A1 交错获得部分流水

全载时将 A 的 K 块按偶数/奇数分为两半，分别写入 AL1 的 A0/A1 两个半区。搬后半（A1）时 MTE1 可同时读前半（A0），在不引入双缓冲同步开销的前提下获得 MTE2 与 MTE1 的部分重叠。

### 15.3 256 对齐提升 ND2NZ 效率

转置场景下将 `Kb` 对齐到 256 元素，使 ND2NZ 的 `srcDValue` 为 256 的倍数，每次 `DataCopy` 搬运完整的 cache line 对齐块，减少尾块开销。

### 15.4 PreloadA 预热 L2

PreloadA 在 `Init` 阶段用扁平 `DataCopyPad` 把 A 数据拉入 L2 Cache。主循环首次 ND2NZ 搬运时命中 L2，实际走 L2→L1 而非 GM→L1，GM 带宽压力降低。两者正交：预载负责「预热 + 占用 AIC」，ND2NZ 负责「格式化搬运」。

### 15.5 多缓冲掩盖 MTE2 延迟

RegBase 路径支持 1/2/4 buffer，BasicBlock 路径支持 1/2 buffer。缓冲数越多，MTE2（ND2NZ）与 MTE1/MMAD 的流水线并行度越高。4-buffer 用于 A16W4 NZ 场景（4-bit weight 占用减半，L1 可容纳更多缓冲）。

### 15.6 双缓冲首次免 Wait

BasicBlock 路径的 `WaitMTE1ToMTE2` 在 `cvLoopIdx >= DOUBLE_BUFFER_NUM` 时才 Wait（`cube_compute.h:169`），因为 `InitSync` 已预 `SetFlag`，前两轮 MTE2 不需等待 MTE1。这减少了启动阶段的气泡。

---

## 16. 关键源码索引

### 16.1 arch35 Kernel 侧

| 文件 | 行号 | 函数/内容 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 803-844 | `CopyND2NZ`（RegBase A 矩阵 ND2NZ） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1840-1877 | `GetAL1KNotFullloadNoReuse` / `GetAL1`（GM 偏移计算 + 调用 `CopyND2NZ`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 100-107 | `CheckMaxSpace`（全载容量校验） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 109-160 | `LaunchMatmul`（含全载 A0/A1 寻址） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 163-183 | `WaitMTE1ToMTE2` / `SetMTE1ToMTE2`（双缓冲 ping-pong 同步） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 186-226 | `CopyAGmToL1SingleBuffer`（全载 ND2NZ / 尾块回退） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 228-270 | `CopyAAndBiasGmToL1`（双缓冲 ND2NZ） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 273-290 | `EndSync`（迭代结束同步，释放 event ID） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 293-299 | `ClearAFullLoadFlag`（全载模式遗留同步标记清除） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 326-343 | `PreloadA`（扁平预载，对比 ND2NZ） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | 386-399 | `aL1Count_` / `aL1MaxHalfCount_` / `al1DbNum_` 决策 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 229-247 | `ComputeBasicBlockAic`（AIC 主循环，调用 `CopyAAndBiasGmToL1`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | 230-250 | `IterateNzKnWithKAic`（VCV AIC 循环，复用 `CopyAAndBiasGmToL1`） |
| `op_kernel/arch35/tool_arch35.h` | 45, 51 | `L1_SIZE=512`、`C0_SIZE_B8=32`、`BLOCK_CUBE`（注：`BLOCK_CUBE` 由 AscendC 提供） |

### 16.2 MSD / Custom 路径

| 文件 | 行号 | 函数/内容 |
|---|---|---|
| `op_kernel/weight_quant_batch_matmul_v2_msd_split_k.h` | 1544-1561 | `GetCopyInAL1Params`（MSD A 矩阵 ND2NZ 参数，含 INT4 处理） |
| `op_kernel/weight_quant_batch_matmul_v2_msd_split_k.h` | 1568-1609 | `CopyInAL1`（MSD A 矩阵 ND2NZ 搬运，含 PerGroup 预处理偏移） |
| `op_kernel/weight_quant_batch_matmul_v2_msd_split_k.h` | 1631-1672 | `CopyInBL1Nd`（MSD B 矩阵 ND2NZ，含转置/INT4/对齐处理） |
| `op_kernel/weight_quant_batch_matmul_v2_msd_multicore.h` | 79-108 | ND2NZ 参数约束常量与 `CheckDataCopyNd2nzParams` |
| `op_kernel/weight_quant_batch_matmul_v2_msd_multicore.h` | 110-120 | `SetDataCopyNd2nzParams`（ND2NZ 参数封装） |
| `op_kernel/weight_quant_batch_matmul_v2_msd_multicore.h` | 894-911 | `BL1PreLoad`（B 矩阵预加载入口，按 weightFormat 分派） |
| `op_kernel/weight_quant_batch_matmul_v2_msd_multicore.h` | 918-970 | `BL1PreLoadNd`（B 矩阵 ND 格式多块 ND2NZ 预加载） |
| `op_kernel/weight_quant_batch_matmul_v2_msd_multicore.h` | 977-1040+ | `BL1PreLoadNz`（B 矩阵 NZ 格式直接搬运，无格式转换） |
| `op_kernel/weight_quant_batch_matmul_v2_custom_nz_splitk.h` | 1073-1084 | `CopyInAL1`（Custom NZ Split-K A 矩阵 ND2NZ） |
| `op_kernel/weight_quant_batch_matmul_v2_custom_nz_splitk.h` | 1090-1103 | `CopyInAL1FullLoad`（全载变体，外部缓冲管理） |

### 16.3 软件格式转换路径

| 文件 | 行号 | 函数/内容 |
|---|---|---|
| `op_kernel/weight_quant_batch_matmul_v2_weight_nz_performance_base.h` | 617-646 | `TransNd2Nz`（软件 ND→NZ，V 管道 Muls stride 寻址） |
| `op_kernel/weight_quant_batch_matmul_v2_weight_nz_performance_base.h` | 652-690+ | `TransNz2Nd`（软件 NZ→ND 反向转换） |

### 16.4 Host 侧 Tiling 与常量

| 文件 | 行号 | 函数/内容 |
|---|---|---|
| `op_host/op_tiling/weight_quant_batch_matmul_v2_compute_matmul_tiling.cpp` | 290-296 | 转置 Kb 256 对齐 |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_compute_matmul_tiling.h` | 46 | `kbAlign` 字段定义 |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_weight_nz_tiling.cpp` | 998 | Weight-NZ 路径 256 对齐 |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_custom.cpp` | 194, 656 | Custom 路径 256 对齐 |
| `op_kernel/tool.h` | 175-176 | `INT4_BLOCK_SIZE=64`、`INT8_BLOCK_SIZE=32` |

---

## 17. 相关文档

- [arch35 平台总览](arch35_overview.md)——算子公式、硬件层级、Tiling 路径总览
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)——L1 缓冲布局、`CopyND2NZ` 在 L1 管理中的位置
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)——ND2NZ 产出的 NZ 格式如何被 MTE1 送入 L0A
- [arch35 双缓冲（Double Buffer）详细介绍](arch35_double_buffer.md)——ND2NZ 与 ping-pong 同步的详细分析
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)——MTE2 管道与 ND2NZ 指令的关系
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)——V 管道与软件 TransNd2Nz 的执行环境
- [arch35 A 预加载详细介绍](arch35_a_preload.md)——PreloadA 与 ND2NZ 的协作
- [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)——全载 A0/A1 交错布局
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)——PerGroup 反量化与 A 矩阵预处理的关联
- [arch35 寄存器详细介绍](arch35_registers.md)——`BLOCK_CUBE`、`C0_SIZE_B8` 等常量在寄存器层面的语义
- [arch35 MTE2 Bound 详细介绍](arch35_mte2_bound.md)——ND2NZ 搬运的带宽分析与瓶颈优化
- [arch35 Cacheline 对齐详细介绍](arch35_cacheline_align.md)——256 对齐与 cache line 的关系
