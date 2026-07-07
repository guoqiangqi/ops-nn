# arch35 A 矩阵预载（A Preload）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上的 **A 矩阵预载（A Preload）** 机制——一种在 kernel `Init` 阶段把 A 矩阵（左矩阵 x）的 per-core 分片提前从 GM 搬入 L1（TSCM）的优化策略，用于掩盖首轮 MMAD 的 MTE2 延迟、重叠 AIC 与 AIV 的流水线，并在 M 较小时让 A 常驻 L1 以减少重复搬运。
>
> 相关源码位置：
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：`CheckHighPerfScene`(`:515`)、`ComputeCubeSplit`(`:248`，置 `aPreloadSize=0`)、`ComputeHighPerfSceneCubeSplit`(`:290`)、`SetPreLoad`(`:779`)、`OptimizeMatmulTiling`(`:431`)
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：`WeightQuantBatchMatmulV2ASTilingDataParams::aPreloadSize`(`:55`)
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：`PreloadA`(`:326`)、`Init`(`:348`，调用 `PreloadA`)、`CopyAAndBiasGmToL1`(`:228`)、`CopyAGmToL1SingleBuffer`(`:186`)、`LaunchMatmul`(`:109`)
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：`Init`(`:75`，透传 `aPreloadSize` 给 `cubeCompute_`)
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`：`Init`(`:60`，从 tiling 取 `aPreloadSize`)
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：`Init`(`:105`，VCV 路径透传 `aPreloadSize`，**当前未被分派表实例化**，见 §1.3）
> - `op_kernel/arch35/cmct_convertor.h`：`ScmcKernel::operator()`(`:426`，把含 `aPreloadSize` 的 tiling 交给 CMCT 库 `KernelMatmulAPrefetchBAntiquant`)、`InvokeKernel`(`:467`)
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：`InvokeKernel` 调用处(`:168`)

---

## 1. 概述

### 1.1 什么是 A 预载

**A 预载（A Preload）** 是 arch35 上 Adaptive Split（N-first）高性能路径的一个可选优化：在立方体核（AIC）的 `Init` 阶段，趁矢量核（AIV）还在做 weight 反量化 prologue（`BlockPrologue`）时，AIC 提前把自己负责的那一份 A 矩阵分片从 GM 经 MTE2 搬入 L1 的 `aF16L1_` 区。

| 维度 | 说明 |
|---|---|
| **触发位置** | kernel `Init` 阶段（主 MMAD 循环之前） |
| **执行核** | 仅 AIC（AIV 在同期执行 weight 反量化 prologue） |
| **搬运管道** | MTE2（GM→L1） |
| **搬运指令** | `DataCopyPad` + `PipeBarrier<PIPE_MTE2>()` |
| **目标缓冲** | `aF16L1_`（L1/TSCM 中的 AL1 区） |
| **开关字段** | tiling data 中的 `aPreloadSize`（`uint32_t`，0 = 不预载） |
| **启用路径** | 仅 950 TailResplit 高性能路径（见 §1.3 分派现状） |
| **准入门槛** | `mSize < 512` 且 A 总大小 < 所有核 L1 容量之和 |

### 1.2 为什么需要 A 预载

arch35 的 `WeightQuantBatchMatmulV2` 是一个 **VCV（Vector-Cube-Vector）** 流水线算子：AIV 负责把低比特 weight 反量化为 FP16/BF16，AIC 负责 MMAD。两核通过 L1 中的 `weightHighBitL1`（反量化后的 B）与 `aF16L1`（A）协作：

```
AIV: GM(weight低比特) ──MTE2──▶ UB ──V(反量化)──▶ UB(FP16) ──MTE3──▶ L1(BL1)
AIC: GM(x FP16) ──MTE2──▶ L1(AL1) ──MTE1──▶ L0A ──MMAD──▶ L0C ──FIXP──▶ GM(y)
```

**问题**：首轮 MMAD 必须等 B（反量化后的 weight）进入 L1 才能开始，而 AIV 的反量化 prologue 有启动延迟（MTE2→V→MTE3 多级流水）。如果 AIC 不做任何事，就会**空等** AIV：

```
无 A 预载时序：
AIV: ▓▓▓▓▓▓▓▓▓▓ weight 反量化 prologue ▓▓▓▓▓▓▓▓▓▓│ MTE3 写 BL1
AIC: ░░░░░░░░░░ 空等 ░░░░░░░░░░░░░░░░░░░░░░│ MTE2 载 A → MTE1 → MMAD
                                                 ↑ 首轮 MMAD 才开始，A 的 MTE2 串行追加在后面
```

**解决**：A 预载让 AIC 在等待期间先把 A 搬好，把 A 的 MTE2 与 AIV 的反量化 prologue **并行**重叠：

```
有 A 预载时序：
AIV: ▓▓▓▓▓▓▓▓▓▓ weight 反量化 prologue ▓▓▓▓▓▓▓▓▓▓│ MTE3 写 BL1
AIC: ▓▓▓ PreloadA (MTE2 载 A 到 AL1) ▓▓▓▓▓▓▓▓▓▓▓│ MTE1 → MMAD  ← 首轮 MMAD 几乎无需等 A
```

此外，当 M 较小（`mSize < 512`）且 A 矩阵总大小能放入所有核的 L1 时，预载的 A **常驻 L1**，后续所有 K 步与 N 块切换都复用这一份 A，无需重复 MTE2，同时把 L2 Cache 空间腾给 weight（详见 `arch35_l2_cache.md`）。

### 1.3 运行时分派现状

A 预载的「代码存在」与「运行时生效」是两回事——自研 `PreloadA` 代码与 CMCT 库的 `APrefetch` 策略分别覆盖不同平台/路径，但**实际运行时只有 950 TailResplit 路径真正启用**：

```
                          DoOpTiling() 调度
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
           910-55 (DAV_310R6)              950 (DAV_3510)
     CheckHighPerfScene()≡false       CheckHighPerfScene()?
     → ComputeBasicTiling()           ├─ true  → ComputeTailResplitTiling() + SetPreLoad()
     → aPreloadSize 恒为 0            │         → InvokeKernel → CMCT KernelMatmulAPrefetchBAntiquant
     → BasicBlockController           │         → aPreloadSize 可能 > 0  ★ 唯一真正启用 ★
     → PreloadA() 空操作              └─ false → ComputeBasicTiling()
                                      → aPreloadSize = 0（SetPreLoad 未调用）
                                      → InvokeKernel → CMCT ScmcKernel
                                      → aPreloadSize = 0，库内不预取
```

| 平台 | 子算法 | kernel 入口 | `aPreloadSize` | A 预载实际生效？ |
|---|---|---|---|---|
| **950**（DAV_3510） | TailResplit（highPerf） | `InvokeKernel` → CMCT `KernelMatmulAPrefetchBAntiquant` | 由 `SetPreLoad` 计算，可能 > 0 | **是** ★ |
| **950**（DAV_3510） | BasicBlock（非 highPerf） | `InvokeKernel` → CMCT `ScmcKernel` | 0（`SetPreLoad` 未调用） | 否 |
| **910-55**（DAV_310R6） | BasicBlock | `BasicBlockController` → 自研 `PreloadA` | 0（`CheckHighPerfScene` 恒 false） | 否（空操作） |

> **VCV 路径（`WeightQuantVcvMatmulBasicBlock`）当前未被分派表实例化**：`vcv_basic_block.h` 头文件未被 `weight_quant_batch_matmul_v2.cpp` `#include`，其类模板未在任何 `if constexpr` 分支中实例化。它是为 perToken×perChannel 二维输出反量化场景预留的完整「V→C→V」实现（详见 `arch35_vcv.md` §2.4）。虽然其 `Init`（`:105-123`）中 `cubeCompute_.Init(512*1024, weightL1Space, aPreloadSize, ...)` 也会透传 `aPreloadSize` 并调用 `PreloadA`，但该路径当前不运行。NZ + A16 场景现行走 CMCT 库 `ScmcKernel`（仅「V→C」）。
>
> **950 上 BasicBlock 也走 CMCT**：主入口（`weight_quant_batch_matmul_v2.cpp:164-170`）对 `SUB_ALGORITHM == N_FIRST_TAIL_RESPLIT || N_FIRST_BASIC_BLOCK` 统一调用 `InvokeKernel`（CMCT 路径），且该调用被 `#if !defined(__DAV_310R6__)` 守卫。因此 950 上无论高性能与否都走 CMCT，自研 `BasicBlockController` 仅 910-55 使用。

---

## 2. 准入条件（Host 侧）

A 预载仅在**高性能（TailResplit）路径**上可能启用。启用需同时满足两层条件：先进入高性能路径，再满足预载自身的尺寸门槛。

### 2.1 第一层：进入高性能路径（`CheckHighPerfScene`）

`CheckHighPerfScene()`（`adaptive_split_tiling.cpp:515-531`）判定是否走 TailResplit 高性能路径。条件为 `socVersion != ASCEND910_55` && `!transA` && `cDtype != DT_INT8` && 以下之一：

| 场景 | 条件 | 适用算子 |
|---|---|---|
| A16W8/W4 ND 转置 | `transB && antiQuantType == PER_CHANNEL` | A16W8 / A16W4 ND |
| A16MxFp4 ND 转置 | `weightMxFp4Flag && transB && bFormat != NZ` | A16MxFp4 ND |
| A16W4/MxFp4 NZ 非转置 | `IsWeight4Nz()`（INT4 或 MxFp4 且 NZ 且 `!transB`） | A16W4 / A16MxFp4 NZ |

> **910-55 永不启用**：`socVersion != ASCEND910_55` 条件使 910-55 恒走 `ComputeBasicTiling()`（`:156-163`），既无 TailResplit 也无 A 预载。910-55 走自研 `BasicBlockController`，无 CMCT 库。

`DoOpTiling()`（`:154-169`）的调度逻辑：

```cpp
bool highPerfFlag = CheckHighPerfScene();
ComputeCubeTiling(highPerfFlag);          // 内部 ComputeCubeSplit 把 aPreloadSize 置 0
if (compileInfoPtr_->socVersion == SocVersion::ASCEND910_55) {
    ComputeBasicTiling();
} else {
    if (highPerfFlag) { ComputeTailResplitTiling(); }
    else              { ComputeBasicTiling(); }
}
if (highPerfFlag) {
    SetPreLoad();                          // ← 仅高性能路径才调用 SetPreLoad
}
```

注意 `ComputeCubeSplit`（`:250`）开头恒置 `tilingData_->aPreloadSize = 0`，因此非高性能路径（以及高性能路径未满足预载门槛时）`aPreloadSize` 保持 0，kernel 侧 `PreloadA` 直接 return。

### 2.2 第二层：预载尺寸门槛（`SetPreLoad`）

`SetPreLoad()`（`adaptive_split_tiling.cpp:779-795`）决定是否真正写入 `aPreloadSize`：

```cpp
void WeightQuantBatchMatmulV2TilingAS::SetPreLoad()
{
    uint64_t aSize = matmulInfoPtr_->mSize * matmulInfoPtr_->kSize * GetSizeByDataType(matmulInfoPtr_->aDtype);
    uint64_t aL1MaxSize = (matmulInfoPtr_->hasBias || matmulInfoPtr_->cDtype == ge::DT_INT8) ?
                              A_L1_MAX_SIZE_WITH_BIAS_QUANT :   // 240 KB
                              A_L1_MAX_SIZE;                    // 256 KB
    /*
     * 准入条件：
     * m < 512 && a矩阵size < cubeDimM * cubeDimN * aL1MaxSize
     */
    if (matmulInfoPtr_->mSize < 512 &&
        aSize < tilingData_->cubeNumBlocksM * tilingData_->cubeNumBlocksN * aL1MaxSize) {
        tilingData_->aPreloadSize = ops::CeilAlign(
            ops::CeilDiv(static_cast<uint64_t>(matmulInfoPtr_->mSize * matmulInfoPtr_->kSize),
                         static_cast<uint64_t>(tilingData_->cubeNumBlocksN * tilingData_->cubeNumBlocksM)),
            static_cast<uint64_t>(64)); // 64 表示128B的cacheline对齐
    }
}
```

**准入条件解读**：

| 条件 | 含义 |
|---|---|
| `mSize < 512` | M 维度较小（增量/解码场景典型），A 矩阵行数有限 |
| `aSize < cubeNumBlocksM * cubeNumBlocksN * aL1MaxSize` | A 矩阵总字节数 < 所有核的 AL1 可用容量之和，即每核都能放下自己的 A 分片 |

其中：
- `aSize = mSize × kSize × sizeof(aDtype)`：A 矩阵总字节（aDtype 为 FP16/BF16，2 字节）。
- `cubeNumBlocksM × cubeNumBlocksN`：立方体核总数（M 方向 × N 方向分核数，由 `ComputeHighPerfSceneCubeSplit` 求解）。
- `aL1MaxSize`：单核 AL1 可用上限。有 bias 或 INT8 输出时为 `A_L1_MAX_SIZE_WITH_BIAS_QUANT = 240KB`（预留 bias ping-pong 16KB），否则 `A_L1_MAX_SIZE = 256KB`（AL1 半区）。

> **为什么是 256KB / 240KB**：L1 总容量 512KB，AL1 与 WeightL1 各占约一半（见 `arch35_l1.md` §4.1 的 4 种 L1 布局）。`CubeCompute::Init`（`cube_compute.h:351-362`）按 `(yType, hasBias)` 分派四种布局：
>
> | 布局 | 条件 | AL1 可用（ping+pong 合计） | 额外占用 |
> |---|---|---|---|
> | 1 | `yType==int8` + bias | 240KB（120+120） | bias 8KB + quantScale 8KB |
> | 2 | `yType==int8` 无 bias | 248KB（124+124） | quantScale 8KB |
> | 3 | bias，`yType!=int8` | 248KB（124+124） | bias 8KB |
> | 4 | 其他 | 256KB（128+128） | 无 |
>
> `A_L1_MAX_SIZE = 256KB` 精确匹配布局 4（AL1 双缓冲 ping/pong 各 128KB）。`A_L1_MAX_SIZE_WITH_BIAS_QUANT = 240KB` 精确匹配布局 1（最紧场景：bias 双缓冲 8KB + quantScale 8KB 共占 16KB，AL1 降为 240KB）；对布局 2/3（实际 AL1 有 248KB）取 240KB 是**保守阈值**——以最紧布局为上限，避免 per-core A 分片超出任一布局的 AL1 容量。

### 2.3 `aPreloadSize` 的计算

满足准入后，`aPreloadSize` 按下式计算：

```
aPreloadSize = CeilAlign( CeilDiv(mSize × kSize, cubeNumBlocksM × cubeNumBlocksN), 64 )
```

- **`CeilDiv(mSize × kSize, cubeNumBlocksM × cubeNumBlocksN)`**：A 矩阵元素总数按核数均分，得到每核负责的 A 元素数（per-core 分片大小）。
- **`CeilAlign(..., 64)`**：向上对齐到 64 个元素。因 aDtype 为 FP16/BF16（2 字节/元素），64 元素 = 128 字节，即 arch35 的 L2 cache line（`MIN_CACHE_LINE_V100 = 128B`）对齐。注释「64 表示128B的cacheline对齐」即此意。

**`aPreloadSize` 的语义**：每核预载的 A 元素数。0 表示不预载。该值写入 tiling data 的 `uint32_t aPreloadSize` 字段，下传给 kernel。

---

## 3. Tiling 数据结构传递

`aPreloadSize` 存放于 `WeightQuantBatchMatmulV2ASTilingDataParams`（`weight_quant_batch_matmul_v2_arch35_tiling_data.h:44-63`）：

```cpp
struct WeightQuantBatchMatmulV2ASTilingDataParams {
    uint32_t cubeNumBlocksM = 0;
    uint32_t cubeNumBlocksN = 0;
    uint32_t hasBias = 0;
    // ... 尾块切分字段 ...
    uint32_t aPreloadSize = 0;   // ← A 矩阵预载大小（元素数），0 = 不预载
    uint64_t groupSize = 0;
    // ... mSize/kSize/nSize + TCubeTiling matmulTiling;
};
```

该结构体由 Host 侧 `PostTiling()`（`:56-74`）序列化为 raw tiling data 下传，kernel 侧通过 `GET_TILING_DATA_WITH_STRUCT` 宏解包。`aPreloadSize` 在两条 kernel 路径上的传递链路如下：

```
Host: SetPreLoad() ──写入──▶ tilingData->aPreloadSize
                                     │
            ┌────────────────────────┴────────────────────────┐
            ▼ (自研 BasicBlock 路径)              ▼ (CMCT 库托管路径)
   BasicBlockController::Init                    ScmcKernel::operator()
   (:60) tilingData->aPreloadSize                (:430) GET_TILING_DATA_WITH_STRUCT
            │                                              │
   WeightQuantMatmulBasicBlock::Init               Kernel::ToUnderlyingArguments
   (:90) cubeCompute_.Init(...,aPreloadSize,...)   (args, &tilingDataIn)  ← 含 aPreloadSize
            │                                              │
    CubeCompute::Init                              KernelMatmulAPrefetchBAntiquant
    (:389) PreloadA(aPreloadSize, aF16L1_, ...)    (CMCT 库内部消费 aPreloadSize)
```

> **路径选择由平台决定**（见 §1.3）：910-55 走左侧自研路径（`aPreloadSize` 恒 0，`PreloadA` 空操作）；950 走右侧 CMCT 路径（TailResplit 时 `aPreloadSize` 可能 > 0）。VCV 路径（`WeightQuantVcvMatmulBasicBlock`）设计上走左侧链路（`vcv_basic_block.h:117` 透传 `aPreloadSize`），但当前未实例化。

---

## 4. Kernel 侧消费：自研 BasicBlock 路径（`PreloadA`）

自研 `PreloadA` 代码存在于 `CubeCompute` 类中，经 `BasicBlockController` → `WeightQuantMatmulBasicBlock` → `CubeCompute` 调用链触达。**但如 §1.3 所述，该路径仅在 910-55 上运行（`aPreloadSize` 恒为 0，`PreloadA` 为空操作）；950 上 N-first 路径统一走 CMCT 库（§5），自研 `PreloadA` 不会被触达。** 此外 VCV 路径（`WeightQuantVcvMatmulBasicBlock`）虽也透传 `aPreloadSize` 给 `cubeCompute_.Init`，但该类当前未被分派表实例化。以下仍详细剖析 `PreloadA` 的实现，因其揭示了 A 预载的核心机制，且 VCV 路径上线后同样依赖此代码。

### 4.1 调用链

```
BasicBlockController::Init       (basic_block_controller.h:60)
  └─ wqmmBasicBlock_.Init(tilingData->aPreloadSize, ...)
       │  (basic_block.h:75-94, 仅 AIC)
       └─ cubeCompute_.Init(totalSize, weightL1Space, aPreloadSize, matmulTiling, tPipe)
            │  (cube_compute.h:348-407)
            └─ PreloadA(aPreloadSize, aF16L1_, matmulTiling)   ← :389，在 mmObj_.Init 之前
```

VCV 路径（`vcv_basic_block.h:105-123`）的设计同理——`cubeCompute_.Init(512*1024, weightL1Space, aPreloadSize, matmulTiling, tPipe)`（`:117`）同样透传 `aPreloadSize`，最终调用 `PreloadA`。但 VCV 当前未被分派表实例化（见 §1.3）。

> **调用时序约束**（`cube_compute.h:345-346` 注释）：
> - 场景 1（使能 a preload）：必须**先更新 GM 地址再 Init**——`PreloadA` 在 `Init` 内部、`mmObj_.Init` 之前执行，依赖 `xGlobal_` 已绑定。
> - 场景 2（GM 地址实时变化）：必须**先 Init 再更新地址**。
> `Init` 中 `PreloadA` 调用（`:389`）位于 `mmObj_.Init`（`:401`）之前，满足场景 1 的约束。

### 4.2 `PreloadA` 实现

`PreloadA`（`cube_compute.h:326-343`）：

```cpp
__aicore__ inline void WQBMM_CUBE_COMPUTE_CLASS::PreloadA(
    uint64_t aPreloadSize, const LocalTensor<xType>& perloadBuffer,
    const TCubeTiling* __restrict matmulTiling)
{
    uint64_t xOffset = GetBlockIdx() * aPreloadSize;        // 本核负责的 A 起始偏移
    uint64_t xSizeLimit = matmulTiling->M * matmulTiling->Ka;  // A 矩阵总元素数
    if (aPreloadSize == 0 || xOffset >= xSizeLimit) {
        return;                                             // 不预载 / 本核无 A 可载
    }
    DataCopyPadExtParams<xType> extParams;
    DataCopyExtParams param;
    param.blockCount = 1;
    // 尾核保护：最后一个核的 A 分片可能不足 aPreloadSize
    param.blockLen = (xOffset + aPreloadSize > xSizeLimit ? xSizeLimit - xOffset : aPreloadSize) * sizeof(xType);
    param.srcStride = 0;
    param.dstStride = 0;
    DataCopyPad(perloadBuffer, xGlobal_[xOffset], param, extParams);
    PipeBarrier<PIPE_MTE2>();                               // 阻塞至 MTE2 完成，保证 L1 可见
}
```

**逐行解析**：

| 代码 | 作用 |
|---|---|
| `xOffset = GetBlockIdx() * aPreloadSize` | 按核 ID 线性切分 A：核 0 取 `[0, aPreloadSize)`，核 1 取 `[aPreloadSize, 2*aPreloadSize)`，依此类推。这与 Host 侧 `CeilDiv(mSize*kSize, cubeNumBlocksM*cubeNumBlocksN)` 的均分逻辑对应 |
| `xSizeLimit = M * Ka` | A 矩阵总元素数（`M` = mSize，`Ka` = kSize） |
| `aPreloadSize == 0 \|\| xOffset >= xSizeLimit` | 不预载（开关关闭）或本核偏移已超出 A 总量（核数多于 A 分片数时，多余核直接返回） |
| `param.blockLen = ... ? xSizeLimit - xOffset : aPreloadSize` | **尾核保护**：最后一个核的 A 分片可能小于 `aPreloadSize`（因 `CeilDiv` 向上取整），取实际剩余量 |
| `DataCopyPad(perloadBuffer, xGlobal_[xOffset], ...)` | 用 `DataCopyPad` 把 A 的 per-core 分片从 GM 搬入 `aF16L1_`（即 `perloadBuffer`）。`blockCount=1` + 连续 `blockLen`，是一次**扁平（flat）1D 搬运**，不做 Nd2Nz 格式转换 |
| `PipeBarrier<PIPE_MTE2>()` | 阻塞 MTE2 管道直到搬运完成，确保后续 `mmObj_.Init` / `CopyAAndBiasGmToL1` 看到完整的 A 数据 |

**关键设计要点**：

1. **扁平搬运，非 Nd2Nz**：`PreloadA` 用 `DataCopyPad` 做扁平 GM→L1 拷贝，**不**做 NZ 格式化。NZ 格式化由主循环中的 `CopyAAndBiasGmToL1`（`Nd2Nz` 指令，`:228-270`）或全载路径 `CopyAGmToL1SingleBuffer`（`:186-226`）完成。预载的早期价值在于 **(a) 提前预热 L2 Cache**（A 数据进入 L2，后续 Nd2Nz 搬运命中 L2）+ **(b) 占用 AIC 的 MTE2 管道**，与 AIV 的反量化 prologue 并行。

2. **写入 `aF16L1_`**：预载目标就是 AL1 主缓冲。后续 `LaunchMatmul` 的 `mmObj_.SetTensorA(aF16L1_[...], aTrans)`（`:131-140`）从同一缓冲读取。

3. **尾核保护**：`CeilDiv` 使 `aPreloadSize × 核数 ≥ M×K`，末核实际数据量可能不足 `aPreloadSize`，`blockLen` 取 `xSizeLimit - xOffset` 避免越界读 GM。

4. **`PipeBarrier` 而非 `SetFlag/WaitFlag`**：预载发生在主循环之前，无需与 MTE1 做 ping-pong 事件同步，用 `PipeBarrier<PIPE_MTE2>()` 做全屏障即可，简单且足够。

### 4.3 `Init` 中的位置

`CubeCompute::Init`（`:348-407`）的执行顺序：

```cpp
__aicore__ inline void Init(uint64_t totalSize, uint64_t weightL1Space, uint64_t aPreloadSize,
                            const TCubeTiling* __restrict matmulTiling, TPipe* tPipe)
{
    // (1) 按 4 种布局计算 aF16L1_ / biasL1_ 的 TSCM 偏移与尺寸
    uint64_t biasL1Space = matmulTiling->isBias ? 4 * KB_UNIT : 0;
    uint64_t aF16L1Offset = weightL1Space + biasL1Space;
    // ... 计算 aF16L1DbOffset_ ...
    aF16L1_ = LocalTensor<xType>(TPosition::TSCM, aF16L1Offset * sizeof(xType), ...);
    aL1Count_ = matmulTiling->Ka / (matmulTiling->baseK * matmulTiling->stepKb);
    aL1MaxHalfCount_ = CeilDiv(aL1Count_, DOUBLE_BUFFER_NUM);

    PreloadA(aPreloadSize, aF16L1_, matmulTiling);   // ← (2) 预载 A，在 mmObj_.Init 之前

    // (3) 决定 AL1 单/双缓冲
    if (matmulTiling->stepKa > matmulTiling->stepKb) {
        al1DbNum_ = SINGLE_BUFFER_NUM;   // M 小 K 大 → 全载单缓冲
    } else {
        al1DbNum_ = DOUBLE_BUFFER_NUM;   // 常规双缓冲
    }
    mmObj_.SetSubBlockIdx(0);
    mmObj_.Init(matmulTiling, tPipe);     // (4) matmul 库初始化
    InitSync();
    // ...
}
```

`PreloadA` 在 L1 布局确定之后、`mmObj_.Init` 之前调用——此时 `aF16L1_` 已分配好偏移，且 AIV 同期正在执行 `vectorCompute_.Init`（`basic_block.h:92`）与其后的反量化 prologue，两者并行。

---

## 5. Kernel 侧消费：CMCT 库托管路径（`KernelMatmulAPrefetchBAntiquant`）

950 平台的高性能（TailResplit）路径走 CMCT（CANN Matmul Compute Template）库，kernel 执行体为 `KernelMatmulAPrefetchBAntiquant`。此路径下 A 预载由 CMCT 库内部托管，算子代码仅负责把 `aPreloadSize` 透传进库。

### 5.1 CMCT 调用链

```
weight_quant_batch_matmul_v2.cpp:168  InvokeKernel<...>(...)
  └─ cmct_convertor.h:467  InvokeKernel
       └─ cmct_convertor.h:488  ScmcKernel<...>{}(...)
            └─ cmct_convertor.h:426  ScmcKernel::operator()
                 ├─ GET_TILING_DATA_WITH_STRUCT(...WeightQuantBatchMatmulV2ASTilingDataParams, tilingDataIn, tiling)
                 │      // tilingDataIn.aPreloadSize 即 Host 下发的预载大小
                 ├─ 组装 BlockMmad::Arguments / BlockPrologue::Arguments / schedulerArgs
                 ├─ Kernel::Arguments args{ problemShape, mmad, prologue, scheduler };
                 ├─ auto kernelParams = Kernel::ToUnderlyingArguments(args, &tilingDataIn);
                 │      // ← tilingDataIn（含 aPreloadSize）传给库
                 └─ Kernel op;  op(kernelParams);   // 执行 KernelMatmulAPrefetchBAntiquant
```

`ScmcKernel::operator()`（`cmct_convertor.h:426-464`）的关键步骤：

```cpp
GET_TILING_DATA_WITH_STRUCT(wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams, tilingDataIn, tiling);
auto problemShape = AscendC::Std::make_tuple(tilingDataIn.mSize, tilingDataIn.nSize, tilingDataIn.kSize);
// ... 组装 mmadArgs / prologueArgs / schedulerArgs ...
typename Kernel::Arguments args{ .problemShape = problemShape, .mmad = mmadArgs,
                                 .prologue = prologueArgs, .scheduler = schedulerArgs };
auto kernelParams = Kernel::ToUnderlyingArguments(args, &tilingDataIn);  // ← 透传 tilingDataIn
Kernel op;
op(kernelParams);
```

### 5.2 「APrefetch」的含义

CMCT 库内核名 `KernelMatmulAPrefetchBAntiquant`（来自 `cmct/kernel/kernel_matmul_a_prefetch_b_antiquant.h`，`cmct_convertor.h:13`）中的 **「APrefetch」** 即 A 矩阵预取/预载策略：

- 库内部根据 `tilingDataIn.aPreloadSize` 决定是否在 prologue 阶段预取 A 到 L1。
- 调度策略 `MmadAPrefetchBAntiquantScmc<SUB_BLOCK_NUM>`（`cmct_convertor.h:415`）实现「A 预取 + B 反量化」的 MMAD 调度，`SUB_BLOCK_NUM = 2`（950，1:2 cube:vector）或 `1`（910-55，但 910-55 不走此路径）。
- **A 预载 + B 反量化 prologue 的并行**是 CMCT 内核性能的关键：AIC 的 A-MTE2 与 AIV 的 B-MTE2→V→MTE3 流水重叠，两核同时工作。

### 5.3 两条路径的对照

| 维度 | 自研 BasicBlock 路径 | CMCT 库托管路径 |
|---|---|---|
| **适用平台** | 910-55（`__DAV_310R6__`，`SUB_BLOCK_NUM=1`）；VCV 路径设计存在但**未实例化** | 950（`DAV_3510`，`SUB_BLOCK_NUM=2`）TailResplit + BasicBlock |
| **kernel 入口** | `WeightQuantBatchMatmulV2BasicBlockController` | `InvokeKernel` → `ScmcKernel` → `KernelMatmulAPrefetchBAntiquant` |
| **A 预载实现** | 自研 `PreloadA()`（`cube_compute.h:326`） | CMCT 库内置（`MmadAPrefetchBAntiquantScmc`） |
| **`aPreloadSize` 来源** | `tilingData->aPreloadSize`（controller `:60` 透传） | `tilingDataIn.aPreloadSize`（`ToUnderlyingArguments` 透传） |
| **预载开关** | 仅 `highPerfFlag` 路径，`SetPreLoad` 设值 | 同左（共用 Host 侧 `SetPreLoad`） |
| **搬运指令** | `DataCopyPad` + `PipeBarrier<PIPE_MTE2>` | CMCT 库内部封装 |
| **950 BasicBlock 是否走此路径** | 否（950 BasicBlock 走 CMCT `InvokeKernel`） | 是（950 上 N-first 统一走 CMCT） |
| **运行时 A 预载是否生效** | 否（910-55 `aPreloadSize` 恒 0） | 仅 TailResplit 生效（BasicBlock 子算法 `aPreloadSize` 亦为 0） |

> **三条关键事实**：
> 1. **910-55**：走自研 `BasicBlockController`，但 `CheckHighPerfScene()` 对 910-55 恒返回 false（`:524`），`SetPreLoad()` 不会被调用，`aPreloadSize` 保持 0，`PreloadA` 空操作。
> 2. **950 BasicBlock**：虽然也走 CMCT `InvokeKernel`（`weight_quant_batch_matmul_v2.cpp:164-170` 对 `N_FIRST_BASIC_BLOCK` 同样调用），但 `highPerfFlag` 为 false 时 `SetPreLoad` 未调用，`aPreloadSize` 为 0，库内不预取。
> 3. **950 TailResplit**：`highPerfFlag` 为 true → `SetPreLoad()` 设值 → CMCT 库 `KernelMatmulAPrefetchBAntiquant` 消费 `aPreloadSize` 执行预取。**这是 A 预载唯一真正生效的路径。**
>
> **VCV 路径**（`WeightQuantVcvMatmulBasicBlock`）的 `Init`（`:105-123`）同样透传 `aPreloadSize` 给 `cubeCompute_.Init`，但该类当前未被分派表实例化（见 §1.3），不运行。

---

## 6. 与 A 全载（Full Load）的关系

A 预载（Preload）与 A 全载（Full Load）是两个**正交但常配合**的概念，需区分清楚。

### 6.1 A 全载（`OptimizeMatmulTiling`）

`OptimizeMatmulTiling()`（`adaptive_split_tiling.cpp:431-478`）在 Host 侧独立判断 A 是否可全载入单核 L1：

```cpp
uint64_t aL1MaxSize = (hasBias || cDtype==INT8) ? A_L1_MAX_SIZE_WITH_BIAS_QUANT : A_L1_MAX_SIZE;
uint64_t kAlign = ops::CeilAlign(kSize, BLOCK_CUBE);
if (baseM * kAlign * sizeof(aDtype) <= aL1MaxSize) {
    // A 可全载：stepKa 覆盖整个 K，单缓冲
    tilingData_->matmulTiling.stepKa = ops::CeilDiv(kAlign, baseK);
    tilingData_->matmulTiling.depthA1 = tilingData_->matmulTiling.stepKa;  // 单缓冲
}
```

全载触发后，kernel 侧 `al1DbNum_ = SINGLE_BUFFER_NUM`（`cube_compute.h:395-396`，`stepKa > stepKb` 分支），主循环中 `CopyAGmToL1SingleBuffer`（`:186-226`）一次性把 A 按 Nd2Nz 格式搬入 L1 的 ping/pong 两半，后续 K 迭代通过 `SetTensorA` 的偏移计算（`:131-134`）复用，不再 MTE2。

### 6.2 二者对比

| 维度 | A 预载（Preload） | A 全载（Full Load） |
|---|---|---|
| **触发位置** | kernel `Init` 阶段 | 主循环首次 K 迭代（`kaGmOffset == 0`） |
| **判定方** | Host `SetPreLoad`（`mSize<512` 且 A 总量 < 核数×AL1 上限） | Host `OptimizeMatmulTiling`（`baseM×kAlign×dtype ≤ AL1 上限`） |
| **搬运格式** | 扁平 `DataCopyPad`（非 NZ） | `Nd2Nz` / `DataCopy`（NZ 格式化） |
| **目的** | 重叠 AIC 与 AIV prologue，预热 L2 | 避免 K 方向重复 MTE2，A 常驻 L1 |
| **缓冲模式** | 不改变 `al1DbNum_` | 强制 `al1DbNum_ = SINGLE_BUFFER` |
| **字段** | `aPreloadSize`（`WeightQuantBatchMatmulV2ASTilingDataParams`） | `stepKa == CeilDiv(kAlign, baseK)` + `depthA1 == stepKa`（`TCubeTiling`） |

### 6.3 配合场景

当 M 较小（`mSize < 512`）且 A 能全载时，二者同时生效：

1. `Init` 阶段：`PreloadA` 把 A 的 per-core 分片扁平搬入 `aF16L1_`，预热 L2、占用 AIC。
2. 主循环首次迭代（`kaGmOffset == 0`）：`CopyAGmToL1SingleBuffer` 把 A 按 Nd2Nz 重新格式化搬入 `aF16L1_` 的 ping/pong 两半（此时命中 L2，速度快）。
3. 后续 K 迭代：跳过 A 搬运（`al1DbNum_ == SINGLE_BUFFER && kaGmOffset != 0`），`LaunchMatmul` 从 L1 偏移读取，A 常驻 L1。

这样 A 的 GM→L1 总搬运仅发生一次（预载 + 一次 Nd2Nz 格式化），且预载与 AIV 反量化 prologue 并行，最大化隐藏了 A 的 MTE2 延迟。

### 6.4 Kernel 侧全载判定（`CheckMaxSpace`）

Host 侧 `OptimizeMatmulTiling` 通过 `stepKa > stepKb` 标记全载，kernel 侧 `Init`（`:395-399`）据此设 `al1DbNum_ = SINGLE_BUFFER_NUM`。但**主循环中实际是否走全载搬运路径，还由 `CheckMaxSpace`（`cube_compute.h:100-107`）运行时二次确认**：

```cpp
__aicore__ inline uint64_t CheckMaxSpace(const BasicBlockOffsetParam& param)
{
    uint64_t maxSpace = aL1MaxHalfCount_ * param.kbL1Size *
                        CeilAlign(param.mL1Size, static_cast<uint64_t>(BLOCK_CUBE));
    if (param.kbL1Size > 0 && param.kSize % param.kbL1Size == 0 && !wqmmConfig.aTrans &&
        maxSpace <= aF16L1DbOffset_) {
        return maxSpace;   // 全载可行：A 的所有 K 块可放入单个 AL1 半区
    }
    return 0;               // 不可全载：退化为常规单 buffer 逐块搬运
}
```

**判定条件解读**：

| 条件 | 含义 |
|---|---|
| `param.kbL1Size > 0` | K 块大小非零（合法值） |
| `param.kSize % param.kbL1Size == 0` | K 能被 `kbL1Size` 整除（无尾块，A 可均分为整数块） |
| `!wqmmConfig.aTrans` | A 非转置（转置 A 的布局不同，不走此全载路径） |
| `maxSpace <= aF16L1DbOffset_` | A 的所有 K 块总大小 ≤ AL1 单半区容量（`aF16L1DbOffset_` 即 ping/pong 偏移） |

其中 `maxSpace = aL1MaxHalfCount_ * kbL1Size * CeilAlign(mL1Size, BLOCK_CUBE)`：`aL1MaxHalfCount_`（`Init:387` = `CeilDiv(aL1Count_, 2)`）是半区可容纳的 K 块数，乘以单块大小得半区总 A 需求。`aL1Count_ = Ka / (baseK * stepKb)`（`:386`）是 K 方向总块数。

**`CheckMaxSpace` 的两个消费点**：

1. **`CopyAGmToL1SingleBuffer`（`:186-226`）**：`maxSpace > 0` 时走「双半区交错全载」——两次 `DataCopy(Nd2Nz)` 分别把 A 的前半 K 块写入 `aF16L1_[P0]`、后半写入 `aF16L1_[P1]`（`:203,206`）；`maxSpace == 0` 时退化为单次 `DataCopy` 逐块搬运（`:209-224`）。
2. **`LaunchMatmul`（`:109-160`）**：`al1DbNum_ == SINGLE_BUFFER_NUM` 时调用 `CheckMaxSpace`，`maxSpace > 0` 则 `SetTensorA` 按块内偏移 `(kbOffset / (kbL1Size*2)) * kbL1Size` 从 P0/P1 交错读取（`:131-134`）；否则按 `kbOffset` 线性偏移读取（`:136-137`）。

> **与 A 预载的关系**：`PreloadA` 的扁平搬运不改变 `al1DbNum_`，也不经过 `CheckMaxSpace`。预载把 A 数据拉入 L2 Cache，后续 `CopyAGmToL1SingleBuffer` 的 Nd2Nz 搬运**命中 L2**，从而加速。两者正交：预载负责「预热 + 占用 AIC」，全载负责「K 方向免重复搬运」。

### 6.5 全载标记清理（`ClearAFullLoadFlag`）

A 全载（`al1DbNum_ == SINGLE_BUFFER_NUM`）时，`LaunchMatmul` 不再每轮 `SetFlag/WaitFlag<MTE1_MTE2>`（因 A 不换 buffer）。但 `SetMTE1ToMTE2`（`:175-183`）在双 buffer 时会 `SetFlag`。若一个 N 块的计算结束后残留了未消耗的 flag，下一个 N 块的 `WaitMTE1ToMTE2` 可能误等。

`ClearAFullLoadFlag`（`cube_compute.h:293-299`）在每个 basic block 计算结束后调用（`basic_block.h:246`、`vcv_basic_block.h:182`），清理全载场景的遗留标记：

```cpp
__aicore__ inline void ClearAFullLoadFlag()
{
    if (al1DbNum_ == SINGLE_BUFFER_NUM) {
        SetFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(cubeEventIdsMte1ToMte2_[0]);
    }
    // 双 buffer 时为空操作
}
```

> **注意**：此函数仅在全载（单 buffer）时执行 Set+Wait 自消耗，双 buffer 时跳过（双 buffer 的 flag 由 `WaitMTE1ToMTE2`/`SetMTE1ToMTE2` 在正常流水线中配对消费）。

---

## 7. 端到端时序与数据流

### 7.1 完整数据流（TailResplit 高性能路径，A 预载启用）

```
【Init 阶段 —— AIC 与 AIV 并行】
AIV: vectorCompute_.Init() ──▶ [准备反量化 prologue]
AIC: CubeCompute::Init()
       ├─ 计算 L1 布局 (aF16L1_ / biasL1_ 偏移)
       ├─ PreloadA(): GM[x] ──MTE2──▶ L1(aF16L1_)   ← A 预载，扁平搬运
       │    └─ PipeBarrier<PIPE_MTE2>()
       └─ mmObj_.Init()

【主循环 —— 首轮】
AIV: GM(weight低比特) ──MTE2──▶ UB ──V(Cast+Add+Mul)──▶ UB(FP16) ──MTE3──▶ L1(weightHighBitL1, P0)
AIC: [跨核同步等待 B 就绪]
     CopyAAndBiasGmToL1(): GM[x] ──MTE2(Nd2Nz)──▶ L1(aF16L1_, 命中 L2)   ← 全载场景；否则 ping/pong
     LaunchMatmul(): L1(aF16L1_) ──MTE1──▶ L0A ──┐
                    L1(weightHighBitL1) ──MTE1──▶ L0B ──┤──▶ MMAD ──▶ L0C ──FIXP──▶ GM(y)

【主循环 —— 后续 K 迭代（全载场景）】
AIC: 跳过 A 的 MTE2（A 已在 L1），仅 SetTensorA(偏移) ──▶ MMAD
```

### 7.2 时序对比

```
未启用 A 预载：
t: 0────────1────────2────────3────────4────────5────────
AIV │░░ prologue ░░░░░░░░░░░░░░│ MTE3 B │
AIC │░░░░░░░░ 空等 ░░░░░░░░░░░░│ MTE2 A │ MTE1 │ MMAD │
                                          ↑ 首轮 MMAD 晚

启用 A 预载：
t: 0────────1────────2────────3────────4────────
AIV │░░ prologue ░░░░░░░░░░░░░░│ MTE3 B │
AIC │ PreloadA(MTE2 A→L1) │(L2)│ MTE1 │ MMAD │
                                       ↑ 首轮 MMAD 提前，A 的 MTE2 已在 prologue 期间完成
```

### 7.3 主循环中 A 的搬运与消费（`ComputeBasicBlockAic`）

A 预载完成后，主循环（`basic_block.h:229-247`）的每个 K 步通过 `CopyAAndBiasGmToL1` → `LaunchMatmul` 消费 A。**预载的 A 是扁平（非 NZ）数据，主循环首次迭代仍需 Nd2Nz 格式化搬运**——但此时命中 L2 Cache（预载已预热），GM 带宽压力大幅降低。

```
ComputeBasicBlockAic 主循环（basic_block.h:232-244）：
for (kbL1Offset = 0; kbL1Offset < kSize; kbL1Offset += kbL1Size, cvLoopIdx_++) {
    ┌─ WaitMTE1ToMTE2(cvLoopIdx_)      // 等上一轮 MTE1 读完 AL1，MTE2 可写
    ├─ CopyAAndBiasGmToL1(...)          // GM A → L1 AL1（Nd2Nz）
    ├─ WaitAivToAic()                   // 等 AIV 的 weight 进入 L1
    ├─ LaunchMatmul(...)                // L1 AL1 → L0A → MMAD
    ├─ SetMTE1ToMTE2(cvLoopIdx_)       // 通知 MTE2 可复用 AL1 buffer
    └─ SetAicToAiv()                    // 通知 AIV 可写下一块 weight
}
GetTensorC(...)                          // L0C → GM
ClearAFullLoadFlag()                     // 清理全载遗留标记（见 §6.5）
```

**`CopyAAndBiasGmToL1`（`cube_compute.h:228-270`）的 A 搬运分支**：

| `al1DbNum_` | `kaGmOffset` | 行为 | A 搬运指令 |
|---|---|---|---|
| `DOUBLE_BUFFER_NUM`（双缓冲） | 任意 | 每轮 K 都搬一块 A 到 ping/pong | `DataCopy(Nd2Nz)` → `aF16L1_[(cv&1)*dbOffset]` |
| `SINGLE_BUFFER_NUM`（全载） | `== 0`（首轮） | 一次性全载 A 到 P0/P1 两半 | `CopyAGmToL1SingleBuffer`（两次 `DataCopy(Nd2Nz)`） |
| `SINGLE_BUFFER_NUM`（全载） | `!= 0`（后续） | **跳过 A 搬运**，A 常驻 L1 | 无 MTE2，仅 bias 首轮搬运 |

> **预载与主循环首次搬运的关系**：预载（`PreloadA`）用扁平 `DataCopyPad` 把 A 拉入 L1+L2，但此数据格式是 ND（非 NZ），matmul 库无法直接消费。主循环首轮 `CopyAGmToL1SingleBuffer`（全载场景）或 `DataCopy(Nd2Nz)`（双缓冲场景）重新按 NZ 格式从 GM 搬入 L1——此时 A 数据已在 L2，实际走 L2→L1 而非 GM→L1，速度更快。因此**预载的 A 数据在 L1 中会被首轮 Nd2Nz 搬运覆盖**，预载的 L1 数据是「临时的」，其真正价值是 **L2 预热** + **占用 AIC 的 MTE2 管道**。

### 7.4 与 `weightL2Cacheable` 的协同

`ComputeCubeSplit`（`:248-259`）在高性能路径中同时设置 `aPreloadSize`（经 `SetPreLoad`）与 `weightL2Cacheable`：

```cpp
void ComputeCubeSplit(bool highPerfFlag) {
    tilingData_->aPreloadSize = 0;
    if (highPerfFlag) {
        ComputeHighPerfSceneCubeSplit();
        int32_t minCacheLine = (weightMxFp4Flag_ || weightInt4Flag_) ? 256 : 128;
        tilingData_->weightL2Cacheable =
            tilingData_->cubeNumBlocksM > 1 || tilingData_->kSize % minCacheLine != 0;
        return;
    }
    tilingData_->weightL2Cacheable = 1;  // 非高性能默认开 L2 缓存
}
```

`weightL2Cacheable` 控制 weight 在 L2 Cache 中的驻留策略（详见 `arch35_l2_cache.md`）。A 预载与 `weightL2Cacheable` 的协同在于**L2 空间分配**：

- A 预载把 A 数据拉入 L2，后续 Nd2Nz 搬运命中 L2。
- `weightL2Cacheable` 让 weight（低比特）也在 L2 中驻留，多核 M 方向分核时复用同一份 weight。
- 当 M 方向分核（`cubeNumBlocksM > 1`）时，A 按 per-core 分片预载，各核 A 分片不同；weight 各核共享，`weightL2Cacheable` 让 weight 在 L2 中只保留一份供多核复用。
- 两者配合使 L2 同时服务 A（预载命中）与 weight（多核共享），最大化 L2 利用率。

---

## 8. 性能原理小结

A 预载的核心收益来自三点流水线重叠与复用：

1. **AIC/AIV 并行**：AIC 的 A-MTE2 与 AIV 的 B 反量化 prologue（MTE2→V→MTE3）并行，消除 AIC 空等。
2. **L2 预热**：预载把 A 数据拉入 L2 Cache，后续 Nd2Nz 格式化搬运命中 L2，GM 带宽压力降低。
3. **A 常驻 L1**（配合全载）：M 较小时 A 一次载入 L1 后跨 K/N 复用，避免重复 MTE2，同时把 L2 空间让给 weight（`weightL2Cacheable`，见 `arch35_l2_cache.md`）。

**适用边界**：
- 仅 950 TailResplit 高性能路径真正启用（910-55 / BasicBlock 基础路径 `aPreloadSize` 恒为 0）。
- 仅 `mSize < 512` 且 A 总大小 < 核数×AL1 上限时启用——这是增量/解码等小 M 场景的典型特征。
- 大 M 场景 A 无法全载，预载失去「常驻复用」价值，故不启用。

---

## 9. 源码索引

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | `:39` | `M_MAX_SIZE = 256` |
| 同上 | `:48-51` | `A_L1_MAX_SIZE = 256KB`、`A_L1_MAX_SIZE_WITH_BIAS_QUANT = 240KB`、`L1_MAX_SIZE`、`L1_MAX_SIZE_WITH_BIAS_QUANT` |
| 同上 | `:135-172` | `DoOpTiling`：`CheckHighPerfScene` → `ComputeTailResplitTiling` → `SetPreLoad` 调度 |
| 同上 | `:248-260` | `ComputeCubeSplit`：开头置 `aPreloadSize = 0`；高性能路径设 `weightL2Cacheable` |
| 同上 | `:290-349` | `ComputeHighPerfSceneCubeSplit`：求解 `cubeNumBlocksM`/`cubeNumBlocksN` |
| 同上 | `:431-478` | `OptimizeMatmulTiling`：A 全载判定（与预载正交） |
| 同上 | `:515-531` | `CheckHighPerfScene`：高性能路径准入（910-55 恒 false） |
| 同上 | `:779-795` | `SetPreLoad`：A 预载准入与 `aPreloadSize` 计算 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `:45-63` | `WeightQuantBatchMatmulV2ASTilingDataParams`（含 `:55 aPreloadSize`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | `:67-68` | `PreloadA` 声明 |
| 同上 | `:100-107` | `CheckMaxSpace`：全载空间运行时判定（见 §6.4） |
| 同上 | `:109-160` | `LaunchMatmul`：`SetTensorA` 从 `aF16L1_` 读取（全载 P0/P1 交错 / 线性偏移） |
| 同上 | `:163-183` | `WaitMTE1ToMTE2` / `SetMTE1ToMTE2`：AL1 buffer 轮转同步 |
| 同上 | `:186-226` | `CopyAGmToL1SingleBuffer`：全载 Nd2Nz 搬运（双半区交错 / 单块退化） |
| 同上 | `:228-270` | `CopyAAndBiasGmToL1`：主循环 A 搬运入口（双缓冲 / 全载首轮 / 全载跳过） |
| 同上 | `:293-299` | `ClearAFullLoadFlag`：全载遗留标记清理（见 §6.5） |
| 同上 | `:326-343` | `PreloadA`：A 预载实现（`DataCopyPad` + `PipeBarrier`） |
| 同上 | `:345-346` | 场景 1/2 注释（先更新地址再 Init / 先 Init 再更新地址） |
| 同上 | `:348-407` | `Init`：L1 布局（4 种）+ `PreloadA`(`:389`) + `al1DbNum_` 判定(`:395-399`) + `mmObj_.Init`(`:401`) |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | `:75-94` | `Init`：透传 `aPreloadSize` 给 `cubeCompute_.Init`（`:90`） |
| 同上 | `:229-247` | `ComputeBasicBlockAic`：主循环 K 迭代（见 §7.3）+ `ClearAFullLoadFlag`(`:246`) |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h` | `:60` | `Init`：从 `tilingData->aPreloadSize` 取值 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | `:105-123` | VCV 路径 `Init`：透传 `aPreloadSize`（`:117`，**当前未实例化**） |
| `op_kernel/arch35/cmct_convertor.h` | `:13` | `#include kernel_matmul_a_prefetch_b_antiquant.h` |
| 同上 | `:28` | `using MmadAPrefetchBAntiquantScmc` |
| 同上 | `:32` | `using KernelMatmulAPrefetchBAntiquant` |
| 同上 | `:389-393` | `SUB_BLOCK_NUM`：`__DAV_310R6__` → 1，否则 → 2 |
| 同上 | `:415` | `DispatchPolicyMmad = MmadAPrefetchBAntiquantScmc<SUB_BLOCK_NUM>` |
| 同上 | `:423-424` | `Kernel = KernelMatmulAPrefetchBAntiquant<...>` |
| 同上 | `:426-464` | `ScmcKernel::operator()`：解包 tiling（`:430`）+ `ToUnderlyingArguments(args, &tilingDataIn)`(`:461`) |
| 同上 | `:467-491` | `InvokeKernel`：CMCT 路径入口 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | `:153-176` | 950 分派（`!defined(__DAV_310R6__)`）：TailResplit + BasicBlock 统一走 `InvokeKernel` |
| 同上 | `:164-170` | `InvokeKernel<...>(KERNEL_PARAMS)` 调用（`:168`） |
| 同上 | `:177+` | 910-55 分派（`__DAV_310R6__`）：`BasicBlockController`（自研路径） |
