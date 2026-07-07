# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（N-first BasicBlock 基础块路径）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上**矢量核软件反量化**路径族中**最核心的 N-first BasicBlock（基础块）路径**的专题分析。
>
> BasicBlock 路径（`SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK`，即 3）是 arch35 上矢量核反量化的**通用主力路径**：AIV 在 UB 内把低比特 weight 反量化为 FP16/BF16，经 L1 送入 L0B，AIC 做 FP16×FP16→FP32 的 MMAD。它支持全部反量化粒度（PerTensor/PerChannel/PerGroup/MX）、全部 weight dtype（INT8/INT4/FP8/FP4）、ND 与 NZ 两种格式，并能选配 offset 与 bias。
>
> 本文从「类层次 → N-first 切分 → AIC/AIV 双核流水 → 跨核同步 → 反量化微核 → VCV/CMCT 变体 → Host Tiling」逐层展开，旨在让读者建立对基础块路径实现机制的完整认知。
>
> 相关源码位置（`op_kernel/arch35/n_first/`）：
> - `weight_quant_batch_matmul_v2_basic_block_controller.h`：基础块控制器，核间任务分派与 N/M 循环
> - `weight_quant_batch_matmul_v2_basic_block.h`：基础块主体，AIC/AIV 双核协同总调度
> - `weight_quant_batch_matmul_v2_cube_compute.h`：AIC 侧 MMAD 驱动、L1 布局、A 预加载
> - `weight_quant_batch_matmul_v2_vec_compute.h`：AIV 侧反量化驱动、UB 布局、MTE2/V/MTE3 流水
> - `basic_block_vf_nd.h` / `basic_block_vf_nz.h` / `basic_block_vf_mx.h`：ND/NZ/MX 反量化寄存器级微核
> - `anti_quant_y_vf.h`：Y 输出反量化微核（VCV 路径专用）
> - `weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV 变体（NZ + INT8 输出 + Y 反量化）
> - `basic_block_config.h`：`WqmmConfig`/`VecAntiQuantConfig`/`UbBufferInfo`/`VfConfig` 等配置结构
> - `../cmct_convertor.h`：CMCT 库托管变体（`N_FIRST_TAIL_RESPLIT`）
>
> Host 侧（`op_host/op_tiling/arch35/`）：
> - `weight_quant_batch_matmul_v2_basic_block_tiling.cpp/.h`：BasicBlock tiling 求解器
> - `weight_quant_batch_matmul_v2_basic_block_table.h`：基本块形状表 + 带宽建模常量
> - `weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：AS 调度器，分派 BasicBlock / TailResplit

---

## 1. 路径定位与核心思想

### 1.1 在五条 Tiling 路径中的位置

arch35 上算子按 `ALGORITHM` × `SUB_ALGORITHM` 两个 tiling key 字段分派到多条路径，BasicBlock 是其中矢量核反量化路径的「通用主力」：

| 路径 | `SUB_ALGORITHM` | 反量化执行 | AIV 参与 | 核心特点 |
|---|---|---|---|---|
| **RegBase** | `ANTI_REG_SCSC` (5) | AIV UB | 是（双子核 N/K 切分） | PerGroup 专用 9 微核，ND/NZ + INT4/INT8/FP4 |
| **N-first BasicBlock** | `N_FIRST_BASIC_BLOCK` (3) | AIV UB | 是 | **本文主角**，通用矢量核反量化，全 dtype/粒度/格式覆盖 |
| **N-first TailResplit** | `N_FIRST_TAIL_RESPLIT` (2) | AIV UB（CMCT 库托管） | 是（`SUB_BLOCK_NUM=2`） | BasicBlock 的 CMCT 库托管变体，尾块重切分由库实现 |
| **VCV** | BasicBlock 变体 | AIV UB + Y 反量化 | 是（切 N + 切 M） | NZ + INT8 输出，AIV 额外做 INT32→FP16 的 Y 反量化 |
| **ASW / IterBatch** | `ASW` (4) / `ITERATE_BATCH` (6,8) | FixPipe 硬件 | **否**（`AIC_ONLY`） | 不支持 offset / PerGroup / MX / NZ |

> BasicBlock 与 TailResplit 共享同一套 AIV 反量化微核与 UB 布局，差异仅在「块调度与尾块切分」是否由自研代码（BasicBlock）还是 CMCT 库（TailResplit）实现。VCV 则是 BasicBlock 的「INT8 输出 + Y 反量化」特化变体。三者构成 arch35 矢量核反量化路径的**基础块路径族**。

### 1.2 核心思想：N-first + 双核 ping-pong 流水

BasicBlock 路径的核心设计有三：

1. **N-first 迭代序**：核内循环以 N 为外轴、K 为内轴（ND TransB=False 时反之）。N 方向被切成「主块 + 一级尾块 + 二级尾块」三级，保证 L1 上 weight 块尺寸规整、MTE2 带宽高效。

2. **AIV 反量化 → L1 → AIC MMAD 的 ping-pong 流水**：AIV 把低比特 weight 反量化为 FP16/BF16 写入 L1 的 P0/P1 双缓冲，AIC 从 L1 读取做 MMAD。两核通过 `CrossCoreSetFlag/CrossCoreWaitFlag` 同步——AIV 写完一块通知 AIC，AIC 消费完通知 AIV 可覆盖。

3. **编译期特化的微核**：反量化的「cast + add + mul」三步以 `MicroAPI` 寄存器级指令实现，按 `(weight dtype, weight format, transB, antiQuantType)` 编译期特化为 ND/NZ/MX 三组微核，零运行期分派开销。

### 1.3 支持能力

| 能力 | BasicBlock | VCV | CMCT (TailResplit) |
|---|---|---|---|
| PerTensor / PerChannel | ✓ | —（仅 S8S4 PerGroup） | ✓ |
| PerGroup | ✓ | ✓(S8S4) | ✓ |
| MX | ✓ | ✗ | ✓ |
| offset | ✓ | ✓ | ✓ |
| INT8 / INT4 weight | ✓ | ✓(S8S4) | ✓ |
| FP8 / FP4 weight | ✓ | ✗ | ✓ |
| ND 格式 | ✓ | ✗ | ✓ |
| NZ 格式 | ✓ | ✓ | ✓ |
| Y 输出 INT8 | ✗ | ✓（Y 反量化） | ✗ |
| AIC:AIV 配比 | 1:2 / 1:1 | 1:2 | 1:2 |

> 配比说明：BasicBlock 自研路径同时支持 1:2（`KERNEL_TYPE_MIX_AIC_1_2`）与 1:1（`KERNEL_TYPE_MIX_AIC_1_1`，310R6/910-55 专用，`basic_block_controller.h` 的 `__DAV_310R6__` 分支）。VCV 仅用于 1:2（`vcv_basic_block.h` 中无 310R6 守卫，且 `cv` 切分固定为两子核）。CMCT 库托管（TailResplit）虽在 `ScmcKernel`（`cmct_convertor.h:389-393`）中保留了 `__DAV_310R6__` 分支令 `SUB_BLOCK_NUM=1`，但主入口（`weight_quant_batch_matmul_v2.cpp:164-170`）的 `InvokeKernel` 调用被 `#if !defined(__DAV_310R6__)` 守卫，310R6 不走 CMCT，故实际仅 1:2。

---

## 2. 类层次与职责划分

BasicBlock 路径采用**控制器-主体-双计算单元**的三层结构，AIC 与 AIV 共享同一份模板参数但分别实例化各自的计算逻辑：

```
WeightQuantBatchMatmulV2BasicBlockController         ← 核间任务分派（n_first/..._basic_block_controller.h）
  ├─ BasicBlockOffsetParam basicBlockOffsetParam_    ← 当前块的 M/N/K 偏移与尺寸
  └─ WeightQuantMatmulBasicBlock wqmmBasicBlock_     ← 基础块主体（n_first/..._basic_block.h）
       ├─ WeightQuantBatchMatmulV2CubeCompute cubeCompute_        ← AIC 侧（..._cube_compute.h）
       │     └─ MatmulImpl mmOBJ_                                 ← CANN Matmul 库对象
       └─ BasicBlockLibVectorAntiQuantCompute vectorCompute_      ← AIV 侧（..._vec_compute.h）
             ├─ AntiQuantB8CommonNdKn/NdNk (basic_block_vf_nd.h)  ← INT8/FP8/INT4 ND 微核
             ├─ AntiQuantInt4NzKnVf / S8S4NzKnGroupVf (basic_block_vf_nz.h) ← NZ 微核
             ├─ MxKnWeightVf / MxNkWeightVf / AntiQuantFp4NzKnVf (basic_block_vf_mx.h) ← MX 微核
             └─ AntiQuantYB32 (anti_quant_y_vf.h)                 ← Y 反量化微核（VCV 专用）
```

### 2.1 控制器：`WeightQuantBatchMatmulV2BasicBlockController`

（`weight_quant_batch_matmul_v2_basic_block_controller.h`）

模板参数：`<xType, wType, antiQuantScaleType, biasType, yType, WqmmConfig& wqmmCfg, VecAntiQuantConfig& vecCfg>`，其中 `wqmmCfg` 与 `vecCfg` 为编译期常量引用（由 tiling key 的 `TEMPLATE_CUSTOM` 字段在主入口 `weight_quant_batch_matmul_v2.cpp:74-82` 的 `VEC_ANTIQUANT_CONFIGS[]` 7 选 1 确定）。

职责：
- **`Init`**（`:44-70`）：计算当前核的 `curBlockIdx_`（AIV 上需除以 `GetTaskRation()` 得到逻辑核号），将其映射为 `(mDimIdx_, nDimIdx_)` 二维坐标——`mDimIdx_ = curBlockIdx_ / cubeNumBlocksN`，`nDimIdx_ = curBlockIdx_ % cubeNumBlocksN`。填充 `BasicBlockOffsetParam` 的全局 M/K/N 尺寸与 L1 单块 K 步长（`kaL1Size = baseK * stepKa`，`kbL1Size = baseK * stepKb`）。
- **`Process`**（`:74-124`）：三重循环驱动基础块计算——外层 M 维（`mInnerOffset` 遍历 `singleCoreM`，每次 `baseM`），中层主块 N（`mainBasicBlockIdx` 以 `cubeNumBlocksN` 为步长遍历 `mainBlockCount`），尾块分两段（`firstTailBlockCount` + `secondTailBlockCount`）。每个 `(mOffset, nOffset, mL1Size, nL1Size)` 组合调用 `wqmmBasicBlock_.ComputeBasicBlock(basicBlockOffsetParam_)`。

> **三段 N 切分**（`:92-121`）是 N-first 路径的标志：
> - **主块**（`mainBlockCount × mainBlockL1Size`）：规整大块，尺寸由 tiling 求解，MTE2 带宽最优。
> - **一级尾块**（`firstTailBlockCount × firstTailBlockL1Size`）：N 不能被主块整除时的余量，尺寸较小。
> - **二级尾块**（`secondTailBlockCount × secondTailBlockL1Size`）：一级尾块仍可进一步重切分以均衡核间负载（TailResplit 的核心优化）。
>
> 三段尺寸均在 Host 侧 `weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` 的 `ComputeBasicTiling()`（`:797-828`）中求解并下发到 `WeightQuantBatchMatmulV2ASTilingDataParams`。

### 2.2 主体：`WeightQuantMatmulBasicBlock`

（`weight_quant_batch_matmul_v2_basic_block.h`）

AIC 与 AIV **同一份模板**、**同一份二进制**，通过 `if ASCEND_IS_AIC / ASCEND_IS_AIV` 在运行期分叉到不同分支（`ComputeBasicBlock`，`:253-264`）。

- **`Init`**（`:74-94`）：分配 L1 上 weight 双缓冲 `weightF16L1_`（总 512KB，int8 输出时 504KB 预留 quantScale 空间），`weightF16L1DbOffset_` 为第二块相对首块的偏移。AIC 调 `cubeCompute_.Init`，AIV 调 `vectorCompute_.Init`。
- **`UpdateGlobalAddr`**（`:96-110`）：AIC 绑定 `x/y/bias/quantScale`，AIV 绑定 `weight/antiquantScale/antiquantOffset` 与 `weightL2Cacheable`（不缓存时调 `wGlobal_.SetL2CacheHint(CACHE_MODE_DISABLE)`）。
- **`ComputeBasicBlock`**（`:253-264`）：按 `weightFormat` 与 `bTrans` 分派到三种 AIV 模式或 AIC 模式（详见第 4、5 节）。
- **`End`**（`:266-282`）：AIC 调 `cubeCompute_.EndSync`，AIV 等待最后的 AIC→AIV 同步并调 `vectorCompute_.End` 释放 event。

### 2.3 AIC 计算单元：`WeightQuantBatchMatmulV2CubeCompute`

（`weight_quant_batch_matmul_v2_cube_compute.h`）

模板参数：`<xType, biasType, yType, WqmmConfig& wqmmConfig, MatmulImplType>`。`MatmulImplType` 在 `basic_block.h:60-63` 定义为 `MatmulImpl<L1GmType<TSCM,NZ,xType,aTrans>, L1GmType<TSCM,NZ,xType,bTrans>, GMType<ND,yType>, TSCMType<ND,biasType>, CFG_MDL>`——A/B 在 L1 以 NZ 排布（来自 GM 的 ND 经 `Nd2Nz` 转换），C 直写 GM。

核心成员与方法见第 4 节。

### 2.4 AIV 计算单元：`BasicBlockLibVectorAntiQuantCompute`

（`weight_quant_batch_matmul_v2_vec_compute.h`）

模板参数：`<xType, wType, antiQuantScaleType, yType, WqmmConfig&, VecAntiQuantConfig&>`。

核心成员与方法见第 5 节。

---

## 3. N-first 块切分与迭代策略

### 3.1 核间切分：M × N 网格

整个 `(M, N)` 输出平面被切为 `cubeNumBlocksM × cubeNumBlocksN` 个核任务（`tiling_->cubeNumBlocksM/N`）。每个核负责 `singleCoreM × singleCoreN` 的子区域（`singleCoreM = CeilDiv(mSize, cubeNumBlocksM)`）。核内再沿 M 切 `baseM` 步长、沿 N 切三段块。**K 维不分核**，所有核遍历完整 K。

```
M轴: cubeNumBlocksM 个核, 每核 singleCoreM, 核内步长 baseM
      ┌──────────┬──────────┬──────────┐
      │  core 0  │  core 1  │  core 2  │  ... N轴: cubeNumBlocksN 个核
      ├──────────┼──────────┼──────────┤
      │ core N   │ core N+1 │ core N+2 │
      └──────────┴──────────┴──────────┘
```

### 3.2 核内 N 三段切分

每个核沿 N 的循环（`basic_block_controller.h:92-121`）：

```cpp
// 1) 主块: cubeNumBlocksN 个核轮流取, 步长 cubeNumBlocksN, 共 mainBlockCount 块
for (mainBasicBlockIdx = nDimIdx_; mainBasicBlockIdx < mainBlockCount;
     mainBasicBlockIdx += cubeNumBlocksN) {
    nOffset = mainBasicBlockIdx * mainBlockL1Size;
    nL1Size = mainBlockL1Size;   // 主块尺寸固定
    ComputeBasicBlock(...);
}
// 2) 一级尾块: 紧接主块之后, 尺寸 firstTailBlockL1Size (<= mainBlockL1Size)
mainBlockNOffset = mainBlockCount * mainBlockL1Size;
for (tailBasicBlockIdx = nDimIdx_; tailBasicBlockIdx < firstTailBlockCount;
     tailBasicBlockIdx += cubeNumBlocksN) {
    nOffset = mainBlockNOffset + tailBasicBlockIdx * firstTailBlockL1Size;
    nL1Size = min(firstTailBlockL1Size, nSize - nOffset);  // 尾块可能截断
    ComputeBasicBlock(...);
}
// 3) 二级尾块: 一级尾块之后, 尺寸 secondTailBlockL1Size (< firstTailBlockL1Size)
firstTailBlockNOffset = mainBlockNOffset + firstTailBlockCount * firstTailBlockL1Size;
for (; tailBasicBlockIdx < totalTailBlockCount; tailBasicBlockIdx += cubeNumBlocksN) {
    nOffset = firstTailBlockNOffset + (tailBasicBlockIdx - firstTailBlockCount) * secondTailBlockL1Size;
    nL1Size = min(secondTailBlockL1Size, nSize - nOffset);
    ComputeBasicBlock(...);
}
```

> **为什么需要二级尾块？** 当 N 不能被 `cubeNumBlocksN × mainBlockL1Size` 整除时，余量若直接作为尾块会让部分核空转。将尾块进一步细分为两级（例如主块 128、一级尾 64、二级尾 32），可让余量被多个核分担，提升核间负载均衡。CMCT 库变体（TailResplit）即用 `BlockSchedulerTailResplitExpanded` 实现同样的尾块重切分逻辑。

### 3.3 尾块截断保护

所有 N 尺寸计算都带 `min(blockL1Size, nSize - nOffset)` 保护（`:103-106`、`:116-119`），防止尾块越界读取 GM。M 维同理（`:83-91`）：`singleCoreRealM = (mDimIdx_ == cubeNumBlocksM-1) ? mSize - mDimIdx_*singleCoreM : singleCoreM`。

---

## 4. AIC 计算流（Cube Core）

`ComputeBasicBlockAic`（`basic_block.h:225-247`）是 AIC 侧的主循环。对每个 `(mL1Size, nL1Size, mOffset, nOffset)` 块，沿 K 以 `kbL1Size` 步长迭代：

```
for (kbL1Offset = 0; kbL1Offset < kSize; kbL1Offset += kbL1Size, cvLoopIdx_++) {
    kbL1RealSize = min(kbL1Size, kSize - kbL1Offset);   // 尾 K 块截断
    cubeCompute_.WaitMTE1ToMTE2(cvLoopIdx_);            // 等 A 的上一轮 MTE1 完成（双缓冲）
    cubeCompute_.CopyAAndBiasGmToL1(...);               // GM(A,bias) → L1, Nd2Nz
    WaitAivToAic();                                      // 等 AIV 反量化的 weight 写入 L1
    cubeCompute_.LaunchMatmul(weightF16L1_[...], ...);  // SetTensorA/B + MMAD + FixPipe
    cubeCompute_.SetMTE1ToMTE2(cvLoopIdx_);             // 通知下一轮 MTE2 可用
    SetAicToAiv();                                       // 通知 AIV: weight 已消费, 可覆盖
}
cubeCompute_.GetTensorC(offsetParam);                    // L0C → GM(y)
cubeCompute_.ClearAFullLoadFlag();                       // 清除 A 全载时的残留同步标记
```

### 4.1 L1 布局（512KB）

L1 在 `CubeCompute::Init`（`cube_compute.h:347-407`）中按场景静态分配，**weight 与 A 共享 512KB**，weight 占双缓冲各 128KB，A 占剩余空间。`Init` 中的注释（`:351-362`）列出四种布局，按 `yType==int8_t` 与 `isBias` 两维组合：

```
场景1: y=int8 + 有 bias (需 8KB quantScale)
  L1(0~512KB): WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(120KB) | AL1_P1(120KB) | Bias_P1(4KB) | WeightL1_P1(128KB) | quantScale(8KB)
场景2: y=int8 + 无 bias (需 8KB quantScale)
  L1(0~512KB): WeightL1_P0(128KB) | AL1_P0(124KB) | AL1_P1(124KB) | WeightL1_P1(128KB) | quantScale(8KB)
场景3: y≠int8 + 有 bias
  L1(0~512KB): WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(124KB) | AL1_P1(124KB) | Bias_P1(4KB) | WeightL1_P1(128KB)
场景4: y≠int8 + 无 bias
  L1(0~512KB): WeightL1_P0(128KB) | AL1_P0(128KB) | AL1_P1(128KB) | WeightL1_P1(128KB)
```

> 四种布局的差异仅在「是否预留 8KB quantScale」与「是否各预留 4KB bias」：y=int8 时 L1 可用空间从 512KB 降为 504KB（`basic_block.h:82-83`，`totalSize = 504 * 1024`），由 `quantScaleValue_`/`quantScaleGlobal_` 在 FixPipe 阶段消费；有 bias 时 A 的双缓冲各缩 4KB 给 `biasL1_`。`biasL1DbOffset_` 还按 `biasType` 分支（`:372-380`）：`float` 时 bias 紧贴 WeightL1_P0 之后（`weightL1Space >> 1` 处），其他类型时 bias 在 A 之后。

- **`weightF16L1_`**（`basic_block.h:68`）：反量化后 weight 的 L1 双缓冲，`weightF16L1DbOffset_ = 512KB - weightL1Space`，第二块紧接第一块之后。
- **`aF16L1_`**（`cube_compute.h:92`）：A 矩阵 L1 缓冲，双缓冲偏移 `aF16L1DbOffset_`。
- **`biasL1_`**（`:95`）：bias L1 缓冲，仅与 N 有关，K 循环中只搬运一次（`kaGmOffset == 0` 时）。

### 4.2 A 的单/双缓冲自适应

`al1DbNum_`（`cube_compute.h:75`）由 `stepKa` 与 `stepKb` 的关系决定（`:395-399`）：

```cpp
if (matmulTiling->stepKa > matmulTiling->stepKb) {
    al1DbNum_ = SINGLE_BUFFER_NUM;   // A 全载（m 小 k 大时），无需 ping-pong
} else {
    al1DbNum_ = DOUBLE_BUFFER_NUM;   // A 双缓冲（默认），ping-pong 掩盖 MTE2 延迟
}
```

> **第三种隐式场景——gmm 保守策略**（`cube_compute.h:394` 注释）：group matmul（gmm）场景下 Host tiling 不知道真实的 m 值，采取保守策略恒定走 db 分支（`al1DbNum_ = DOUBLE_BUFFER_NUM`），即便 `stepKa > stepKb` 也不切到全载。这是因为全载的准入条件依赖 `mL1Size`（`CheckMaxSpace` 用 `CeilAlign(mL1Size, BLOCK_CUBE)`），m 未知时无法安全判定半区容量是否够用。
>
> **`stepKa > stepKb` 的含义**：`stepKa` 是 A 在 K 方向的 L1 块数因子，`stepKb` 是 B（weight）的。A 全载发生在「m 小 k 大」时——此时 A 单块尺寸小（`mL1Size × kbL1Size` 小），可一次性把多块 K 铺到 L1A 的两个半区，省去 ping-pong 的同步开销。

- **双缓冲**（`al1DbNum_ == 2`）：每次 `CopyAAndBiasGmToL1` 写入 `aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_]`，`WaitMTE1ToMTE2`/`SetMTE1ToMTE2` 用 `cubeEventIdsMte1ToMte2_[cvLoopIdx & 1]` 双 event 同步。
- **单缓冲全载**（`al1DbNum_ == 1`，`kaGmOffset == 0` 时一次性搬入）：走 `CopyAGmToL1SingleBuffer`（`:186-226`），用 `CheckMaxSpace`（`:100-107`）判断能否把多块 K 一次性铺到 A0/A1 两个半区。

  `CheckMaxSpace` 的准入条件有三个（`:103`）：`param.kbL1Size > 0`、`param.kSize % param.kbL1Size == 0`（K 必须被 `kbL1Size` 整除，否则无法等分铺入）、`!wqmmConfig.aTrans`（转置 A 不支持全载），且计算出的 `maxSpace = aL1MaxHalfCount_ * kbL1Size * CeilAlign(mL1Size, BLOCK_CUBE)` 不得超过 `aF16L1DbOffset_`（半区容量）。

  全载时 A0/A1 两半区交替铺入（`:193-207`）：`nd2nzParams.ndNum = aL1MaxHalfCount_`（前半区块数），写入 `aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_]`；剩余 `aL1Count_ - aL1MaxHalfCount_` 块写入 `aF16L1_[((cvLoopIdx+1) & 1) * aF16L1DbOffset_]`（另一半区）。其中 `aL1Count_ = Ka / (baseK * stepKb)`（K 总块数，`:386`），`aL1MaxHalfCount_ = CeilDiv(aL1Count_, 2)`（`:387`）。

  读取时按 `kbOffset / (kbL1Size * 2)` 选择半区（`:131-133`）：块号 `block = kbOffset / kbL1Size`，半区内块号 `blockOffset = block / 2`，元素偏移 `k = blockOffset * kbL1Size`，最终地址 `aF16L1_[(cvLoopIdx & 1) * aF16L1DbOffset_ + CeilAlign(mL1Size, BLOCK_CUBE) * k]`。

  > **A0/A1 交替铺入示意**（`cube_compute.h:128-133`）：
  > ```
  > L1A: |0|2|4|      |1|3|
  >      |A0:0~128KB  |A1:128KB~256KB|
  > ```
  > 第 5 块（block=5）在 A1 中偏移为 3（blockOffset=3），块内偏移 `m * (3 * kbL1Size)`。

  `ClearAFullLoadFlag`（`:293-299`）在块结束时清理残留的 MTE1_MTE2 同步标记——全载模式下 `SetMTE1ToMTE2` 不发 flag（`:180` 的 `al1DbNum_ > SINGLE_BUFFER_NUM` 条件不满足），但 `EndSync` 仍可能 Wait 残留标记，故需显式 Set+Wait 一次清空。

### 4.3 `LaunchMatmul`（MMAD + FixPipe）

（`cube_compute.h:109-160`）

```cpp
mmOBJ_.SetOrgShape(align(mL1Size,16), align(nL1Size,16), align(kbL1RealSize,16),
                   align(kbL1RealSize,16), nSize);
mmOBJ_.SetTensorA(aF16L1_[...], wqmmConfig.aTrans);   // A: L1 → L0A
mmOBJ_.SetTensorB(weightF16L1, wqmmConfig.bTrans);    // B: L1 → L0B (反量化后的 FP16)
if (isBias_) { mmOBJ_.SetBias(biasL1_[...]); }
mmOBJ_.SetTail(mL1Size, nL1Size, kbL1RealSize);
if constexpr (yType == int8_t) {
    if (quantType == PER_TENSOR) mmOBJ_.SetQuantScalar(quantScaleValue_);
    else                          mmOBJ_.SetQuantVector(quantScaleGlobal_[nOffset]);
}
mmOBJ_.Iterate(kbOffset != 0);   // 首次清 L0C, 后续累加
```

- **MMAD 类型**：`FP16×FP16→FP32`（`yType != int8_t`）或 `FP16×FP16→INT32`（VCV 路径，`yType == int32_t`）。
- **`kbOffset != 0`**：首次迭代清 L0C，后续迭代累加（K 维分段累加）。
- **输出量化**：仅 `yType == int8_t` 时配置 `SetQuantScalar`/`SetQuantVector`（FixPipe 硬件量化，沿 N 的 vector 或标量）。

### 4.4 A 预加载（PreloadA）

（`cube_compute.h:326-343`）

当 `aPreloadSize > 0` 且 `m < 512` 时（准入条件见 `adaptive_split_tiling.cpp:779-795`），AIC 在 `Init` 阶段提前把 A 的首块从 GM 搬到 L1，用 `DataCopyPad` + `PipeBarrier<PIPE_MTE2>` 阻塞确保完成。这能掩盖首轮 MMAD 的 MTE2 延迟。`aPreloadSize` 在 Host 侧按核数均分并对齐到 64（128B cacheline）。

### 4.5 `GetTensorC`（L0C → GM）

（`cube_compute.h:409-416`）

块结束时 `mmOBJ_.GetTensorC(yGlobal_[mOffset * nSize + nOffset])` 把 L0C 累加结果直写 GM。VCV 路径则重载为 `GetTensorC(yUb)`（`:418-424`），把 INT32 结果写到 AIV 的 UB 供 Y 反量化。

---

## 5. AIV 计算流（Vector Core）

AIV 侧按 `weightFormat` 与 `bTrans` 分派到两种计算模式（`basic_block.h:255-260`）：

```cpp
if ASCEND_IS_AIV {
    if constexpr (weightFormat != NZ && !bTrans) {
        ComputeBasicBlockAivNdKn(offsetParam);    // ND + TransB=False: K 为内轴
    } else {
        ComputeBasicBlockAivNdNkNzKn(offsetParam); // ND+TransB=True 或 NZ+TransB=False: N 为内轴
    }
}
```

### 5.1 UB 布局（~192-248KB）

AIV 的 UB 由 `GetBufferConfig<xType, wqmmConfig, vecConfig>`（`basic_block_config.h:176-196`）按场景编译期选择 5 种布局之一。每个 buffer 又按 `vecConfig.ubMte2BufferNum`（2 或 4）切分：

| 布局函数 | 适用场景 | weight 低比特 | weight 高比特(F16) | scale | offset | scale-after-cast | 高比特 buffer 数 |
|---|---|---|---|---|---|---|---|
| `GetNdBufferInfo` | ND 非 MX | 174KB | 66KB | 4KB | 4KB | 0 | 2（DOUBLE） |
| `GetNzBufferInfo` | NZ 非 MX 非 S8S4 | 112KB | 128KB | 4KB | 4KB | 0 | 4（QUAD） |
| `GetS8S4NzBufferInfo` | NZ + S8S4（int8 输出） | 96KB | 128KB(int8) | 12KB | 0 | 0 | 4（QUAD） |
| `GetMxFp4NdBufferInfo` | MX + ND | 128KB | 66KB | 8KB(e8m0) | 0 | 32KB | 2（DOUBLE） |
| `GetMxFp4NzBufferInfo` | MX + NZ | 64KB | 128KB | 8KB(e8m0) | 0 | 16KB | 4（QUAD） |

> **NZ 用 4 buffer、ND 用 2 buffer** 的原因：NZ 格式反量化后 weight 在 UB 内需跳写（`WEIGHT_F16_UB_NZ_STRIDE=65`）以规避 bank 冲突，且 NZ 微核一次产出 `VEC_MAX_ELEM_B16=128` 个元素需更大输出缓冲；4 buffer 让 MTE3 搬运与 V 计算深度解耦。ND 路径规整、用 2 buffer 即可流水。

### 5.2 `VfConfig`：标准计算单元

（`basic_block_config.h:198-221`）

每次 V 管道反量化的标准粒度 `(vfNStandardLen, vfKStandardLen)`：

| 场景 | vfN | vfK | 说明 |
|---|---|---|---|
| ND + TransB=True | 64 | 256 | N 为外轴，每轮 64 行 |
| ND + TransB=False | 256 | 64 | K 为外轴，每轮 64 列 |
| NZ 非 MX 非 S8S4 | 64 | 256 | NZ C0=16，64 即 4 个 C0 |
| NZ + S8S4 | 64 | 512 | S8S4 两步 cast，K 加倍 |
| NZ + MX | `32*KB/inner` | `inner` | MX 按 group(32) 组织 |

### 5.3 模式一：`ComputeBasicBlockAivNdKn`（ND + TransB=False）

（`basic_block.h:175-223`）

ND TransB=False 时 **K 为内轴**，1:2 配比下两个 AIV 子核**沿 K 切分**：

```cpp
kMte2BaseSize = kbL1Size >> 1;   // 1:2 时每个 vec 核负责一半 K; 1:1(310R6) 时负责全部
for (kMte2Offset = 0; kMte2Offset < kSize; kMte2Offset += kbL1Size, cvLoopIdx_++) {
    // 子核 0 搬 [0, kMte2BaseSize), 子核 1 搬 [kMte2BaseSize, kbL1Size)
    mte2RealK = (subBlockIdx==0) ? min(kMte2BaseSize, l1RealExternalLen)
               : max(0, l1RealExternalLen - kMte2BaseSize);
    vectorCompute_.CopyGmToUb(nL1Size, mte2RealK, nOffset, kMte2Offset + subBlockIdx*kMte2BaseSize, ...);
    if (cvLoopIdx_ > 1) WaitAicToAiv();   // 等 AIC 消费完上一轮 weight
    vectorCompute_.WeightAntiQuantCompute(..., weightF16L1_[(cvLoopIdx_&1)*weightF16L1DbOffset_], ...);
    SetAivToAic();                         // 通知 AIC: weight 已就绪
    vectorCompute_.SetVToMTE2();           // 通知 MTE2: 上一块 UB 可覆盖
}
```

> **搬运消费比 1:1**（ND Kn 场景，`:181`）：每个 vec 核搬的 K 与算的 K 一致，无跨核拼合。1:2 配比下两子核的 K 拼起来正好等于 `kbL1Size`（AIC 一轮 MMAD 所需）。

### 5.4 模式二：`ComputeBasicBlockAivNdNkNzKn`（ND TransB=True 或 NZ）

（`basic_block.h:117-169`）

ND TransB=True 或 NZ TransB=False 时 **N 为内轴**，1:2 配比下两个 AIV 子核**沿 N 切分**：

```cpp
curVecCoreMte2RealN = nL1Size >> 1;   // 默认一半 N
if (NZ) curVecCoreMte2RealN = CeilAlign(nL1Size/2, BLOCK_CUBE);  // NZ 对齐到 16
l1RequireVfComputeRealN = (subBlockIdx==0) ? curVecCoreMte2RealN : nL1Size - curVecCoreMte2RealN;
l1SplitTwoVecExternalOffset = subBlockIdx * curVecCoreMte2RealN;

for (kMte2Offset = 0; kMte2Offset < kSize; kMte2Offset += ubMte2InnerSize) {
    mte2RealK = min(ubMte2InnerSize, kSize - kMte2Offset);
    vectorCompute_.CopyGmToUb(l1RequireVfComputeRealN, mte2RealK,
                              nOffset + l1SplitTwoVecExternalOffset, kMte2Offset, ...);
    for (kWeightLowBitUbOffset = 0; kWeightLowBitUbOffset < mte2RealK;
         kWeightLowBitUbOffset += kbL1Size, cvLoopIdx_++) {
        l1RequireVfComputeRealK = min(kbL1Size, mte2RealK - kWeightLowBitUbOffset);
        if (cvLoopIdx_ > 1) WaitAicToAiv();
        vectorCompute_.WeightAntiQuantCompute(..., weightF16L1_[(cvLoopIdx_&1)*weightF16L1DbOffset_], ...);
        SetAivToAic();
    }
    vectorCompute_.SetVToMTE2();
}
```

> **两层 K 循环**：外层 `kMte2Offset` 按 `ubMte2InnerSize`（256/512/1024）搬运到 UB，内层 `kWeightLowBitUbOffset` 按 `kbL1Size` 反量化并写入 L1。UB 内一次 MTE2 搬运可供给多轮 L1 写入，提升 MTE2 带宽利用率。

### 5.5 AIV 三管道流水：MTE2 → V → MTE3

`BasicBlockLibVectorAntiQuantCompute` 内部维护三套同步 event（`vec_compute.h:126-127`）：

- `vecEventIdVToMte2_[ubMte2BufferNum]`：V → MTE2，UB 中 weight 低比特 buffer 可被 MTE2 覆盖。
- `vecEventIdMte3ToV_[ubWeightOutputHighBitBufferNum]`：MTE3 → V，UB 中 weight 高比特 buffer 已搬走，V 可写入。
- `WaitVToMTE2`/`SetVToMTE2`（`:324-354`）：用 `ubMte2LoopIdx_` 计数器循环复用 `ubMte2BufferNum` 个 event。

> **两种 MTE2→V 同步模式**：AIV 内部存在两类不同的 MTE2→V 同步，需注意区分：
> 1. **持久多缓冲同步**（`vecEventIdVToMte2_[]`，`Init` 时 `AllocEventID` 预分配）：由 `WaitVToMTE2`/`SetVToMTE2` 驱动，跨多次 MTE2 搬运循环复用，控制「上一轮 V 计算完毕后才允许下一轮 MTE2 覆盖 UB」。
> 2. **即时单次同步**（`FetchEventID<MTE2_V>`，`CopyGmToUb` 内 `:378-380`）：每次 MTE2 搬运后立即 `SetFlag`+`WaitFlag`，确保 MTE2 写入的数据对 V 管道可见后才进入 V 计算。这是**同一次调用内的 MTE2→V 先后序**，不跨调用。
>
> 二者协同：`WaitVToMTE2`（调用前）保证 UB buffer 可覆盖 → `CopyGmToUb` 搬运 → 即时 `MTE2_V` 同步保证数据可见 → V 计算 → `SetVToMTE2`（下一轮调用前）通知可覆盖。

`WeightAntiQuantCompute`（`:595-646`）是 V 管道主循环，按 `(vfNStandardLen, vfKStandardLen)` 标准单元遍历 L1 所需的 `(l1RequireVfComputeRealN, l1RequireVfComputeRealK)`：

```cpp
for (antiQuantKOffset = 0; antiQuantKOffset < l1RequireVfComputeRealK; antiQuantKOffset += vfKStandardLen) {
    for (antiQuantNOffset = 0; antiQuantNOffset < l1RequireVfComputeRealN; antiQuantNOffset += vfNStandardLen) {
        if (ubComputeLoopIdx_ > bufferNum-1) WaitFlag<MTE3_V>(vecEventIdMte3ToV_[ubComputeLoopIdx_ & (bufNum-1)]);
        nRealLen = min(vfNStandardLen, l1RequireVfComputeRealN - antiQuantNOffset);
        kRealLen = min(vfKStandardLen, l1RequireVfComputeRealK - antiQuantKOffset);
        WeightAntiQuantProcess(nRealLen, kRealLen, antiQuantNOffset, antiQuantKOffset, ubConsumeConfig);  // V 计算
        SetFlag<V_MTE3>(...); WaitFlag<V_MTE3>(...);
        WeightHighBitUbToL1(weightHighBitL1Offset, nRealLen, kRealLen, weightHighBitL1, ...);  // MTE3: UB→L1
        SetFlag<MTE3_V>(vecEventIdMte3ToV_[ubComputeLoopIdx_ & (bufNum-1)]);
        ubComputeLoopIdx_++;
    }
}
```

### 5.6 `CopyGmToUb`：weight 与反量化参数搬运

（`vec_compute.h:356-423`）

> **空任务保护**（`:365-368`）：当 `ubMte2NSize == 0 || ubMte2KSize == 0`（例如 ND Kn 场景子核 1 的 K 段为 0 时），函数仅 `ubMte2LoopIdx_++` 后返回，不做搬运也不发 MTE2_V flag。这避免了对同一 flag ID 重复 `SetFlag` 的问题——因为 `SetVToMTE2` 用 `(ubMte2LoopIdx_ - 1) & (bufNum-1)` 索引 flag，若空任务不发 flag 却不自增计数器，会导致后续 `SetVToMTE2` 错位。

> **MX 场景搬运顺序**（`:370-376`）：非 MX 场景先搬 weight 后搬 scale/offset；MX 场景**先搬 scale 后搬 weight**。因为 MX 的 E8M0 scale 搬入后需立即调 `MxScaleProcess`（`:502`）做 E8M0→BF16/FP16 位级转换，转换后的 FP16 scale 存入 `ubAntiQuantScaleAfterCastTotalBuffer_`，供后续 weight 微核读取。即 MX 的 scale 经历「GM → UB(E8M0) → V(位级转换) → UB(FP16)」两阶段。

按 `weightFormat` 与 `bTrans` 选择 `DataCopyPad2D` 的源步长与目的跳写：

- **ND TransB=False**（`:401-406`）：`src = wGlobal_[kMte2Offset * nSize + nMte2NOffset]`，外轴 K、内轴 N，UB 步长 `ubMte2InnerSize`。
- **ND TransB=True**（`:407-413`）：`src = wGlobal_[nMte2NOffset * kSize + kMte2KOffset]`，外轴 N、内轴 K。
- **NZ**（`:414-422`）：`src = wGlobal_[nMte2NOffset * kAlign + kMte2KOffset * C0_SIZE]`，按 `(CeilDiv(n, C0), CeilAlign(k,16)*C0)` 二维搬运，目的步长 `ubMte2InnerSize * C0_SIZE`。其中 `C0_SIZE` 在 `vec_compute.h:154` 按 `xType` 选择——INT8 输出（VCV）时为 `C0_SIZE_B8=32`，否则为 `BLOCK_CUBE=16`。

反量化参数搬运 `CopyAntiQuantParamsGmToUb`（`:436-469`）按 `antiQuantType` 分派：
- **PerChannel**：搬 `[1, ubMte2NSize]`，按 `VECTOR_REG_WIDTH`（256B）对齐写入 UB。
- **PerTensor**：`scaleValue_ = antiQuantScaleGlobal_.GetValue(0)` 标量读取，V 管道用 `Duplicate` 广播。
- **PerGroup**：搬 `[CeilDiv(k, groupSize), n]`，N 方向按 `VEC_MAX_ELEM_B16=128` 对齐写入 UB（`:465`），即每行 128 个 FP16（256B），与 `DIST_BLK` 广播粒度匹配。
- **MX**：走 `CopyMxAntiQuantParamsGmToUb`（`:471-503`），搬 E8M0 scale 并立即调 `MxScaleProcess` 做位级转换。TransB=True 时 scale 按 `(N, K/32)` 排布；TransB=False 时按 `(K/32, N)` 排布，NZ 场景内轴固定对齐到 128。

### 5.7 `WeightHighBitUbToL1`：UB → L1 搬运

（`vec_compute.h:999-1037`）

反量化后的 FP16/BF16 weight 从 UB 搬到 L1 的 `weightF16L1_`。按 `weightFormat` 分两条路径：

- **ND 路径**（`:1009-1022`）：用 `DataCopyParams` 配 `WEIGHT_F16_UB_NZ_STRIDE=65` 跳写规避 bank 冲突。`blockCount = CeilDiv(外轴, BLOCK_CUBE)`，`blockLen = 内轴实际长度`，`srcStride = 65 - blockLen`（UB 跳写），`dstStride = CeilAlign(l1RealExternalLen, 16) - blockLen`（L1 连续）。

- **NZ 路径**（`:1023-1036`）：进一步分两条子路径：
  - **`CopyWeightHighBitForAligned`**（`:1041-1059`）：当 K 对齐到 `BLOCK_CUBE(16)`，或 MX 场景下 K 同时对齐到 `BLOCK_CUBE` 与 `MX_GROUPSIZE(32)` 时走此路径。`blockCount = CeilAlign(K, 16) * CeilAlign(N, C0) / VEC_MAX_ELEM_B16`，`blockLen = VEC_MAX_ELEM_B16 / BLOCK_CUBE`（FP16 时为 8），`srcStride = (bufNum-1) * blockLen`（跳过其他 buffer 的数据），`dstStride = 0`（L1 目的连续）。
  - **`CopyWeightHighBitForUnaligned`**（`:1063-1089`）：**仅 MX 场景**，当 `CeilAlign(K, 16) != CeilAlign(K, 32)`（K 对齐到 16 但不对齐到 32）时走此路径。按 C0 段（`CeilDiv(N, C0)` 次）逐段搬运，每段内 `blockCount = CeilAlign(K, 16) / (VEC_MAX_ELEM_B16/BLOCK_CUBE)`，源地址按 `MX_GROUPSIZE` 对齐步进（`mxGroupSizeAlignOfk / (VEC_MAX_ELEM_B16/BLOCK_CUBE) * innerDstStride`），目的地址按 `BLOCK_CUBE` 对齐步进。

> **MX 对齐判定**（`:1024-1027`）：`antiQuantRealK < MX_GROUPSIZE` 或 `CeilAlign(K, 16) == CeilAlign(K, 32)` 走 Aligned；否则走 Unaligned。这是因为 MX 微核按 32 元素 group 组织输出，当 K 不对齐到 32 时，UB 中各 group 的输出间距与 L1 期望的 16 对齐间距不一致，需逐 C0 段调整源步长。

### 5.8 `End()`：事件回收与边界保护

（`vec_compute.h:1166-1201`）

AIV 计算结束后，`End()` 负责回收所有预分配的 `HardEvent` event ID。关键在于 Wait 与 Release 都带**实际循环次数与缓冲数取小**的边界保护：

```cpp
// Wait: 只 wait 实际使用过的 buffer 数 (不超过预分配数)
for (idx = 0; idx < ubComputeLoopIdx_ && idx < UB_BUFFER_INFO.ubWeightOutputHighBitBufferNum; idx++) {
    WaitFlag<MTE3_V>(vecEventIdMte3ToV[idx]);
}
for (idx = 0; idx < ubMte2LoopIdx_ && idx < vecConfig.ubMte2BufferNum; idx++) {
    WaitFlag<V_MTE2>(vecEventIdVToMte2[idx]);
}
// VCV 额外 wait Y 反量化的 event
if constexpr (IsSameType<xType, int8_t>::value) {
    for (idx = 0; idx < ubMte2AntiquantYLoopIdx_ && idx < UB_ANTI_QUANT_Y_BUFFER_NUM; idx++) {
        WaitFlag<V_MTE2>(vecEventIdAntiQuantYVToMte2[idx]);
    }
}
// Release: 全部释放 (按预分配数)
for (idx = 0; idx < vecConfig.ubMte2BufferNum; idx++) {
    GetTPipePtr()->ReleaseEventID<V_MTE2>(vecEventIdVToMte2[idx]);
}
// ... MTE3_V 与 Y 同理
```

> **为何 `min(actualCount, bufferNum)`？** 当一个 `(mOffset, nOffset)` 块的 K 较小、或子核无任务（空任务保护自增了计数器但未实际 Set flag），实际使用的 buffer 数可能少于预分配数。若直接 `Wait` 预分配数的 flag，会死等从未 Set 过的 flag。故 Wait 用 `min(ubComputeLoopIdx_, bufferNum)` 保护；而 Release 用预分配数全量释放（event ID 无论是否使用都需归还）。

> **主体 `End()` 的同步等待**（`basic_block.h:266-282`）：AIC 侧调 `cubeCompute_.EndSync(cvLoopIdx_)` 等待 A 的 MTE1_MTE2 双缓冲 flag；AIV 侧在 `cvLoopIdx_ > 0` 与 `cvLoopIdx_ > 1` 时各 `WaitAicToAiv()` 一次——对应双缓冲 P0/P1 的最后两块 weight 需等 AIC 消费完才能释放。这保证块结束时 L1 的 weight 双缓冲无残留引用，下一块的 `ComputeBasicBlock` 可安全覆盖。

---

## 6. 跨核同步机制

BasicBlock 路径的 AIC-AIV 协同通过 `CrossCoreSetFlag`/`CrossCoreWaitFlag`（`tool_arch35.h:26-27`）实现，使用 `SYNC_MODE4` 模式与两类 flag：

### 6.1 两类 flag 与数据流方向

| flag 常量 | 值 | setter（管道） | waiter（管道） | 含义 | 对应函数 |
|---|---|---|---|---|---|
| `SYNC_AIC_AIV_FLAG` | 9 | AIV（MTE3） | AIC（MTE1） | AIV 反量化 weight 已写入 L1，AIC 可读取 | `SetAivToAic`/`WaitAivToAic`（`basic_block.h:287-305`） |
| `SYNC_AIV_AIC_FLAG` | 8 | AIC（MTE1） | AIV（MTE3） | AIC 已消费 L1 中 weight，AIV 可覆盖写下一块 | `SetAicToAiv`/`WaitAicToAiv`（`basic_block.h:310-328`） |

> flag 命名约定 `SYNC_<waiter>_<setter>_FLAG`：`AIC_AIV` = AIC 等 AIV（AIV→AIC 数据流），`AIV_AIC` = AIV 等 AIC（AIC→AIV 应答）。

### 6.2 双子核扩展：`FLAG_ID_MAX`

1:2 配比（非 310R6）下有 2 个 AIV 子核，AIC 必须等**两个子核都完成**才能读 L1。为此用 `FLAG_ID_MAX = 16`（`tool_arch35.h:59`）扩展 flag 通道：

```cpp
// AIC 等待 AIV（WaitAivToAic, basic_block.h:297-305）
#ifndef __DAV_310R6__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG + FLAG_ID_MAX);  // 等 flag 25 (子核1)
#endif
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);                // 等 flag 9  (子核0)

// AIC 通知 AIV（SetAicToAiv, basic_block.h:310-318）
#if !defined(__DAV_310R6__)
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);   // 置 flag 24 (通知子核1)
#endif
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);                 // 置 flag 8  (通知子核0)
```

- **flag 9 / flag 25**：子核 0 / 子核 1 的 weight-ready 信号。
- **flag 8 / flag 24**：通知子核 0 / 子核 1 可覆盖 L1。
- **310R6（1:1）**：只有 1 个 AIV 子核，仅需 flag 9 与 flag 8，故 `#ifndef __DAV_310R6__` 跳过 `+FLAG_ID_MAX` 分支。

> **VCV 的 flag 差异**：上述 `#ifndef __DAV_310R6__` 守卫仅存在于普通 BasicBlock（`basic_block.h:300-318`）。VCV 路径（`vcv_basic_block.h:54-86`）的 `SetAivToAic`/`WaitAivToAic`/`SetAicToAiv`/`WaitAicToAiv` 是**模板函数**（带 `<pipe>` 参数），无 `#ifndef __DAV_310R6__` 守卫——因为 VCV 仅用于 1:2 配比（`KERNEL_TYPE_MIX_AIC_1_2`），不存在 310R6 场景。但四个函数对 `+FLAG_ID_MAX` 的处理**不对称**（与库的子核派发语义一致）：
>
> | 函数 | 调用侧 | `+FLAG_ID_MAX` | 原因 |
> |---|---|---|---|
> | `SetAivToAic` | AIV（setter） | 仅 `syncFlag` | AIV 子核调用 `CrossCoreSetFlag(syncFlag)` 时，库内部按 `GetSubBlockIdx()` 自动派发到 `syncFlag`（子核 0）或 `syncFlag + FLAG_ID_MAX`（子核 1） |
> | `WaitAivToAic` | AIC（waiter） | `syncFlag + FLAG_ID_MAX` **与** `syncFlag` | AIC 为单核（`GetSubBlockIdx()=0`），库只派发到 `syncFlag`；需等两个子核时必须显式 Wait 两个 flag |
> | `SetAicToAiv` | AIC（setter） | `syncFlag + FLAG_ID_MAX` **与** `syncFlag` | AIC 单核的 `CrossCoreSetFlag(syncFlag)` 只命中 `syncFlag`；需通知两个子核时必须显式 Set 两个 flag |
> | `WaitAicToAiv` | AIV（waiter） | 仅 `syncFlag` | AIV 子核的 `CrossCoreWaitFlag(syncFlag)` 由库派发到各自 flag |
>
> 普通 BasicBlock（`basic_block.h:287-328`）遵循同样的不对称规律，只是 AIV 侧的 `SetAivToAic`/`WaitAicToAiv` 没有 `+FLAG_ID_MAX`，AIC 侧的 `WaitAivToAic`/`SetAicToAiv` 才带 `+FLAG_ID_MAX`（且用 `#ifndef __DAV_310R6__` 守卫）。
>
> 此外 VCV 的 weight L1 同步虽复用 `SYNC_AIC_AIV_FLAG`/`SYNC_AIV_AIC_FLAG` 两个常量，但**用法与普通 BasicBlock 相反**：VCV 的 `SetAivToAic` 传 `SYNC_AIV_AIC_FLAG`（8）、`SetAicToAiv` 传 `SYNC_AIC_AIV_FLAG`（9）（见 `vcv_basic_block.h:214`/`:222`/`:241`/`:248`）；普通 BasicBlock 的 `SetAivToAic` 传 `SYNC_AIC_AIV_FLAG`（9）、`SetAicToAiv` 传 `SYNC_AIV_AIC_FLAG`（8）。因 VCV 与普通 BasicBlock 不会同核共存，flag ID 互换不影响正确性，仅是两套代码的命名约定差异。VCV 额外的 Y 反量化 L0C 同步用 `SYNC_AIC_FIX_AIV_VF_FLAG`/`SYNC_AIV_MTE3_AIC_FIX_FLAG`，与 weight L1 同步的 flag 通道独立。

### 6.3 流水时序

AIC 与 AIV 的 ping-pong 流水时序（`cvLoopIdx_` 为 K 块计数，两核共享）：

```
cvLoopIdx:    0         1         2         3
AIV MTE2:  [搬w0]    [搬w1]    [搬w0]    [搬w1]     (ubMte2BufferNum 个 UB buffer 循环)
AIV V:       [反量化0] [反量化1] [反量化0] [反量化1]
AIV MTE3:    [写L1_0] [写L1_1] [写L1_0] [写L1_1]
             ↓flag9   ↓flag9   ↓flag9   ↓flag9     (SetAivToAic, weight ready)
AIC MTE2:  [搬A0]   [搬A1]   [搬A0]   [搬A1]
AIC MTE1:    [A→L0]  [A→L0]  [A→L0]  [A→L0]
             ↑flag9   ↑flag9   ↑flag9   ↑flag9     (WaitAivToAic)
AIC MMAD:        [mmad0]  [mmad1]  [mmad2]  [mmad3]
AIC FIXP:        [out0]   [out1]   [out2]   [out3]
             ↓flag8   ↓flag8   ↓flag8   ↓flag8     (SetAicToAiv, weight consumed)
AIV MTE3:        [写L1_1]  ←↑flag8 (WaitAicToAiv, 可覆盖 L1_0)
```

`cvLoopIdx_ > 1` 时 AIV 才 `WaitAicToAiv`（`basic_block.h:160-162`、`:214-216`），因为前两轮 AIC 还在搬 A、尚未消费 weight，无需等待。

---

## 7. 反量化微核

反量化的寄存器级实现在 `basic_block_vf_nd.h` / `basic_block_vf_nz.h` / `basic_block_vf_mx.h` 三个文件，按 `(weightFormat, bTrans, antiQuantType, wType)` 编译期特化。所有微核统一遵循三步（MX 除外无 offset）：

```cpp
MicroAPI::Cast<xType, wType, ...>(weightF16, weightLow, mask);   // 1) 低比特 → FP16/BF16
if constexpr (hasAntiQuantOffset) {
    MicroAPI::Add(weightF16, weightF16, offset, mask);            // 2) + offset
}
MicroAPI::Mul(weightF16, weightF16, scale, mask);                 // 3) × scale
```

### 7.1 ND 微核（`basic_block_vf_nd.h`）

按 `wType` 分派：

| 函数 | wType | cast 路径 | 关键技巧 |
|---|---|---|---|
| `AntiQuantB8CommonNdKn` / `NdNk` | INT8 / HIFLOAT8 | INT8→FP16（直接）或 INT8→FP16→BF16（两步） | `DIST_UNPACK_B8` 加载；`CastS8RegTensorToF16RegTensor`（`:255-268`）按 `xType` 是否为 `vector_f16` 决定是否经 FP16 中转 |
| `AntiQuantFP8NdKnVf` / `NdNkVf` | FP8_E4M3 | FP8→FP32→FP16（奇偶拆分 + Or 合并） | `FP8_TO_FP32_TRAIT_0`/`_2` 取奇偶位置，`FP32_TO_F16_ODD`/`EVEN` 转 FP16，`Or<ZEROING>` 合并（`:120-135`） |
| `AntiQuantInt4NdKn` / `NdNk` | INT4 | INT4→FP16（`CAST_S4_TO_F16_TRAIT`） | `DIST_UNPACK4_B8` 拆包（1 字节→2 个 4-bit），每条指令处理 128 个数（`VECTOR_REG_WIDTH >> 2 = 64B`） |

**FP8 奇偶拆分巧思**（`:120-135`）：FP8→FP16 无直接打包 cast 指令。先用 `FP8_TO_FP32_TRAIT_0`/`_2` 把 256B FP8 拆成两个半满 FP32 寄存器（各 128 个有效元素），再 `FP32_TO_F16_ODD`/`EVEN` 转为两个半满 FP16，最后 `Or<ZEROING>` 位或合并——利用 `ZEROING` 模式下空 lane 为 0 的特性重建满寄存器。

### 7.2 NZ 微核（`basic_block_vf_nz.h`）

NZ 格式 weight 在 UB 内按 `(n1, k0=C0, n0=C0)` 排布，微核需按 C0 块组织循环：

| 函数 | 场景 | 关键特点 |
|---|---|---|
| `AntiQuantInt4NzKnVf` | NZ + INT4 非 PerGroup | `loopN1 = CeilDiv(n, C0)`，`loopInnerNum = CeilAlign(k,16)*C0 / VEC_MAX_ELEM_B16`；`DIST_BLK` 广播 scale（16 数→128 数）；`useVag` 模板参数控制用 `AddrReg` 还是直接地址 |
| `AntiQuantS8S4NzKnGroupVf` | NZ + S8S4 + PerGroup | **两步 cast**：S4→FP16→S8（`CAST_S4_TO_F16_TRAIT` + `CAST_F16_TO_S8_TRAIT`），中间 FP16 乘 scale 后转回 INT8；`Select` + `maskSelect` 处理 group 边界 |

> **S8S4 两步 cast**（`basic_block_vf_nz.h:148-154`）：VCV 路径要求 L0B 是 INT8，但 weight 是 INT4。直接 S4→S8 无指令，遂 S4→FP16→(×scale)→S8，借 FP16 中转完成反量化与类型转换。这是 VCV 路径「INT4 weight + INT8 L0B」的核心技巧。

### 7.3 MX 微核（`basic_block_vf_mx.h`）

MX（Microscaling）场景：weight 为 `fp4x2_e2m1_t`，scale 为 `fp8_e8m0_t`（8 位纯指数，值 = $2^e$），`MX_GROUPSIZE=32`，**无 offset**。公式 $w_{fp16} = \text{cast}(FP4) \times \text{cast}(E8M0)$。

**E8M0→BF16 位级转换巧思**（`MxScaleVf`，`:74-113`）：
- E8M0 是 8 位无符号指数 $e$，值 = $2^e$。
- BF16 布局 `{sign(1)|exp(8)|mantissa(7)}` = 16 bit。把 E8M0 字节 `0xAB` 放入 BF16 高字节得 `0xAB00` = `{sign=0, exp=0xAB, mantissa=0}` = $2^{(0xAB-127)}$，正是 MX scale 应有的值。

实现（`SHIFT_FOR_BF16=1`，`basic_block_config.h:30`）：
```cpp
MicroAPI::Duplicate(zeroVreg, 0);
MicroAPI::Interleave(e8m0_v0, e8m0_v1, zeroVreg, e8m0_v0);   // [s1,0,s2,0,...] 交错
MicroAPI::ShiftRights(f16_v0, e8m0_v0, SHIFT_FOR_BF16, mask); // 逻辑右移1位对齐 BF16 指数域
// xType 为 FP16 时再 BF16→FP16
```

`DIST_US_B8`（NK 场景，`:145`）与 `DIST_NORM`（KN 场景，`:174`）两种加载模式分别对应 scale 沿 N 或 K 的排布。两个 weight 微核 `MxKnWeightVf`/`MxNkWeightVf`（`:237`/`:190`）的 scale 加载策略**不同**：

- **`MxNkWeightVf`**（NK，scale 沿 N 排布）：用 `DIST_E2B_B16`（`:207`/`:210`）把单个 FP16 scale 扩展为 16 个（一份 scale 覆盖 16 个 FP4），配合外层 `ubLoopExternalAxis` 循环覆盖完整 MX group。
- **`MxKnWeightVf`**（KN，scale 沿 K 排布）：用 `DIST_NORM`（`:250`/`:252`）整寄存器加载 128 个 FP16 scale（一行 scale），内层 `for (groupIdx = 0; groupIdx < MX_GROUPSIZE; groupIdx++)`（`:255`）循环 32 次，每次用 `DIST_UNPACK4_B8` 加载 128 个 FP4 并 cast 后乘**同一份 scale**——即「1 行 scale × 32 行 weight」对应 MX 的 group 复用语义（一个 scale 对应 `MX_GROUPSIZE=32` 个 weight 元素）。

两微核的 weight 加载均用 `DIST_UNPACK4_B8` 拆包 FP4，cast 后与 scale 相乘。NZ 场景的 `AntiQuantFp4NzKnVf`（`:279`）按 C0 段组织循环，用 `AddrReg` 三段地址（loopN1/loopGroup/loopInner）索引跳写的 UB 输出。

### 7.4 Y 输出反量化微核（`anti_quant_y_vf.h`，VCV 专用）

VCV 路径中 AIC 的 MMAD 产出 INT32 存 UB，AIV 需将其反量化为 FP16/BF16：

$$y_{fp16} = \text{cast\_to\_fp16}\Big( \text{cast\_to\_fp32}(y_{int32}) \times cScale \times kScale + bias \Big)$$

`AntiQuantYB32`（`anti_quant_y_vf.h:46-92`）：

```cpp
for (nId = 0; nId < ubLoopN; nId++) {
    DataCopy<float, DIST_NORM>(biasVreg, biasPhyAddr + nId*nRealVRegSize);       // cScale (沿 N)
    DataCopy<float, DIST_NORM>(antiQuantCScaleVreg, cScalePhyAddr + ...);
    MicroAPI::MaskReg yResultMask = MicroAPI::UpdateMask<float>(nRealL0Temp);    // 尾 N 块掩码
    for (mId = 0; mId < ubLoopM; mId++) {
        DataCopy<int32_t, DIST_NORM>(yOriginVreg, yOriginPhyAddr + yOffset);     // INT32 Y
        DataCopy<float, DIST_BRC_B32>(antiQuantKScaleVreg, kScalePhyAddr + mId); // kScale (沿 M, 广播)
        Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);    // INT32→FP32
        Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);                          // × cScale
        Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);                          // × kScale
        if constexpr (hasBias) Add(yVreg, yVreg, biasVreg, maskAll);              // + bias
        Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);                // FP32→FP16/BF16
        DataCopy<yType, DIST_PACK_B32>(yPhyAddr + ubYOffset*2, yF16Vreg, yResultMask);
    }
}
```

关键实现细节：

- **`yResultMask`**（`:69`）：用 `UpdateMask<float>(nRealL0Temp)` 生成尾 N 块掩码。当 `nRealL0Size` 不是 `ANTIQUANT_Y_STANDARD_N_SIZE(64)` 的整数倍时，最后一个 N 块的有效元素不足 64，用此掩码控制 `DataCopy` 只写有效元素，避免越界写 UB。
- **`DIST_BRC_B32`**（`:75`）：kScale 沿 M 排布（每 M 行 1 个标量），用 `DIST_BRC_B32` 广播加载模式将 1 个 FP32 标量广播到整个 256B 寄存器（64 个 FP32），供 64 行 M 共用。
- **`ubYOffset * 2`**（`:88`）：Y 反量化的输入是 INT32（4B/元素），输出是 FP16/BF16（2B/元素）。`ubHighBitTotalBuffer_` 被复用为 INT32 输入区，输出 FP16 直接覆盖原 INT32 区域。因 INT32 占 4B 而 FP16 占 2B，输出地址需 `ubYOffset * 2`——这是「同一 UB 区域 INT32→FP16 原地转换」的地址换算（`yPhyAddr` 与 `yOriginPhyAddr` 实为同一物理地址，`ubYOffset = (nId * nRealVRegSize >> 1) + mId * nRealL0Size`，`>> 1` 因 INT32→FP16 元素数翻倍）。
- **`DIST_PACK_B32`**（`:87`）：FP16 结果以「每 4B 打包 2 个 FP16」的方式写回 UB，与 INT32 的 4B 对齐写入模式兼容，确保原地覆盖时不破坏相邻数据。

`ANTIQUANT_Y_STANDARD_N_SIZE = VECTOR_REG_WIDTH / sizeof(int32_t) = 64`（`vec_compute.h:178`），即 Y 反量化按 64 列粒度处理。

---

## 8. VCV 变体（NZ + INT8 输出 + Y 反量化）

`WeightQuantVcvMatmulBasicBlock`（`weight_quant_batch_matmul_v2_vcv_basic_block.h`）是 BasicBlock 的特化变体，用于 **NZ 格式 + INT8 输出 + S8S4 PerGroup** 场景。其核心差异是 AIV 额外承担 Y 反量化。

### 8.1 MMAD 类型变化

```cpp
// basic_block.h (普通 BasicBlock): FP16×FP16→FP32
using MMImpl = MatmulImpl<L1GmType<TSCM,NZ,xType>, L1GmType<TSCM,NZ,xType>, GMType<ND,yType>, ...>;

// vcv_basic_block.h (VCV): FP16×INT8→INT32, C 写 UB
using MMImpl = MatmulImpl<L1GmType<TSCM,NZ,xType>, L1GmType<TSCM,NZ,xType>,
                          MatmulType<VECIN, ND_ALIGN, int32_t>,           // C → UB (VECIN)
                          MatmulType<TSCM, ND, int32_t>, CFG_MDL, ..., WQBmmCustomPolicy>;
```

- A 仍是 FP16/BF16（L1）。
- B 经 S8S4 反量化后为 **INT8**（`AntiQuantS8S4NzKnGroupVf` 的 S4→FP16→S8 两步 cast）。
- MMAD 做 `FP16×INT8→INT32`，结果写 `ubOutputS32Buffer_`（AIV UB，248KB，`vcv_basic_block.h:100`）而非 GM。

### 8.2 UB 复用：weight S8 与 C S32 共享

VCV 的 UB 布局（`InitKCG`，`vec_compute.h:281-322`）让 weight 反量化的 INT8 输出与 MMAD 的 INT32 结果**复用同一块 UB**：

```
ubOutputS32Buffer_ (248KB, int32_t)
  ├─ [0, 128KB):  weight S8 反量化工作区 (复用为 ubHighBitTotalBuffer_, int8)
  ├─ [128KB, 140KB): weight 低比特 + scale (96KB + 12KB, 经 InitKCG 重分配)
  ├─ [140KB, 142KB): perTokenScale (2KB)
  ├─ [142KB, 144KB): perChannelScale (2KB)
  ├─ [144KB, 146KB): bias (2KB)
  └─ [146KB+, ...): scale mask (32B, 4 个 uint64, 全 0x00000000ffffffff)
```

> **生命周期复用**：weight 反量化（V 管道）完成后，weight S8 已写入 L1，UB 的 `[0, 128KB)` 不再需要，随即被 AIC 的 `GetTensorC(ubOutputS32Buffer_)` 覆盖写入 INT32 的 MMAD 结果。这避免了为 INT32 C 额外分配 UB。

### 8.3 双重切分：N 切 + M 切

VCV 的 AIV 同时承担 weight 反量化（沿 N 切）与 Y 反量化（沿 M 切），`ComputeBasicBlockNzKn`（`:142-186`）：

```cpp
if ASCEND_IS_AIV {
    // weight 反量化: 两子核沿 N 切 (与普通 BasicBlock NZ 一致)
    // 注意: VCV 用 C0_SIZE_B8=32 对齐, 而非普通 BasicBlock 的 BLOCK_CUBE=16
    mte2RealN = CeilAlign(nL1Size >> 1, C0_SIZE_B8);
    nL1Offset = subBlockIdx * mte2RealN;
    // 阶段一: 仅搬前 2*kbL1Size 的 K (双缓冲填满即可)
    IterateNzKnWithKAiv(kMte2Offset, Min(kSize, 2 * kbL1Size), ...);

    if (curCvLoopIdx > 0) {
        // Y 反量化: 两子核沿 M 切 (上一块的 M 输出)
        // subBlockIdx==0 取上半 (mL1Size - mL1Size/2), subBlockIdx==1 取下半 (mL1Size/2)
        lastBasicBlockMSize = lastOffsetParam.mL1Size - (lastOffsetParam.mL1Size >> 1);
        lastBasicBlockMOffset = (subBlockIdx == 0) ? 0 : lastBasicBlockMSize;
        lastBasicBlockMSize = (subBlockIdx == 0) ? lastBasicBlockMSize : (lastOffsetParam.mL1Size >> 1);
        SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);   // 通知 AIC: 上一块 C 已读走
        WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);        // 等 AIC: 上一块 L0C 写完
        vecCompute_.AntiQuantYWithKc(lastOffsetParam.nL1Size, lastBasicBlockMSize);
        vecCompute_.CopyYUbToGm(...);                           // Y 反量化结果 → GM
    }
    // 阶段二: 搬剩余 K, 预搬当前块 Y 反量化参数
    IterateNzKnWithKAiv(kMte2Offset, kSize, ...);
    vecCompute_.CopyKcScaleBiasGmToUb(...);
} else {
    // AIC: 取上一块 L0C(INT32) → UB, 通知 AIV 可做 Y 反量化
    if (cvLoopIdx_ > 0) {
        WaitAivToAic<PIPE_FIX>(SYNC_AIV_MTE3_AIC_FIX_FLAG);
        cubeCompute_.GetTensorC(ubOutputS32Buffer_);
        SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG);
    }
    IterateNzKnWithKAic(curOffsetParam);
}
```

> **两阶段 K 迭代**（`:155-174`）：VCV 的 weight 反量化分两阶段执行——阶段一只搬 `Min(kSize, 2 * kbL1Size)` 的 K（刚好填满 weight L1 双缓冲 P0/P1），让 AIC 尽快开始首轮 MMAD；阶段二搬剩余 K。两阶段之间插入上一块的 Y 反量化，实现「当前块 weight 反量化 ‖ 上一块 Y 反量化」的并行。这比普通 BasicBlock 的纯 weight 反量化循环多了 Y 反量化的交错，是 VCV 的核心时序优化。

> **`C0_SIZE_B8=32` 对齐**（`:149-151`）：VCV 的 MMAD 输入 B 是 INT8，其 NZ 格式的 C0 为 32（`C0_SIZE_B8`，`tool_arch35.h:51`），而非普通 FP16/BF16 路径的 `BLOCK_CUBE=16`。因此 N 方向子核切分时需对齐到 32 而非 16，否则 `GetTensorC(ubOutputS32Buffer_)` 写入的 INT32 结果与 AIV 读取的 INT8 weight 会因 C0 不匹配而错位。

> **`End()` 末块 Y 反量化**（`vcv_basic_block.h:254-283`）：普通 BasicBlock 的 `End()` 仅做同步等待与事件释放；VCV 的 `End()` 额外处理**最后一块的 Y 反量化**——因为 `ComputeBasicBlockNzKn` 中 Y 反量化处理的是「上一块」的输出，最后一块的 Y 反量化在循环中无人触发，必须在 `End()` 中补做一次。AIV 侧先 `SetAivToAic(SYNC_AIV_MTE3_AIC_FIX_FLAG)` 通知 AIC 可覆盖 L0C，再 `WaitAicToAiv(SYNC_AIC_FIX_AIV_VF_FLAG)` 等 AIC 写完最后一块 L0C，然后执行 `AntiQuantYWithKc` + `CopyYUbToGm`。

### 8.4 VCV 专用 flag

VCV 用 4 个 flag 通道（`tool_arch35.h:56-57`）：

| flag | 值 | 含义 |
|---|---|---|
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | AIV MTE3 → AIC FIXP：AIV 已读完 L0C(INT32)，AIC 可覆盖 |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | AIC FIXP → AIV V：AIC 已把 L0C(INT32) 写入 UB，AIV 可做 Y 反量化 |

> 普通BasicBlock 的 flag 8/9 用于 weight L1 同步；VCV 额外的 flag 3/4 用于 L0C/UB 的 INT32 C 同步。两套 flag 通道独立，不冲突。

---

## 9. CMCT 库托管变体（N-first TailResplit）

`SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT`（2）是 BasicBlock 的 **CMCT 库托管变体**（`cmct_convertor.h`）。它与 BasicBlock 共享同一套反量化微核与 UB/L1 布局策略，但块调度与尾块重切分由 CANN 的 CMCT 库实现。

### 9.1 库组件

（`cmct_convertor.h:25-33`）

```cpp
using MmadAPrefetchBAntiquantScmc;          // MMAD + A 预取 + B 反量化调度策略
using BlockMmad;                              // MMAD 块实现
using BlockSchedulerTailResplitExpanded;      // 尾块重切分调度器
using BlockPrologue;                          // B 反量化 prologue（含 ConfigBAntiquantScmc 策略）
using KernelMatmulAPrefetchBAntiquant;        // 顶层 kernel: A 预取 + B 反量化
```

### 9.2 `ConfigBAntiquantScmc`：5 种特化

按 `(IsWeightNz, bTrans, AntiQuantType)` 编译期特化 UB 布局与 VF 粒度（`cmct_convertor.h:273-384`）：

| 特化 | IsNz | AntiQuantType | UB_IN(KB) | UB_OUT(KB) | VF_N | VF_K | OUT_BUF |
|---|---|---|---|---|---|---|---|
| 1 | true | PerChannel | 112 | 128 | 64 | 256 | 4 |
| 2 | true | PerGroup | 128 | 64 | 32 | 512 | 2 |
| 3 | false | PerChannel/PerTensor | 174 | 66 | bTrans?64:256 | bTrans?256:64 | 2 |
| 4 | false | MX | 128 | 66 | bTrans?64:256 | bTrans?256:64 | 2 |
| 5 | true | MX | 64 | 128 | `32*KB/inner` | `inner` | 4 |

> 这些常量与 `basic_block_config.h` 的 `GetBufferConfig` / `GetVfConfig` **一一对应**——CMCT 变体与自研 BasicBlock 共享同一套经验证的 UB 布局参数。

### 9.3 `InvokeKernel`：模板参数解码

（`cmct_convertor.h:467-491`）

```cpp
template <int TemplateCustom, bool TransA, bool TransB, int AntiquantType, bool HasAntiquantOffset,
          bool IsBiasFp32, bool IsWeightNz>
__aicore__ inline void InvokeKernel(...) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // TemplateCustom(0~6) → (ubMte2InnerSize, ubMte2BufNum) 映射
    static constexpr uint32_t UB_MTE2_INNER_SIZE = (TemplateCustom==0||1||4) ? 512 :
                                                   (TemplateCustom==2||6) ? 1024 : 256;
    static constexpr uint32_t UB_MTE2_BUF_NUM = (TemplateCustom==0||2||(4&&B8)||5) ? 2 : 4;
    ScmcKernel<UB_MTE2_INNER_SIZE, UB_MTE2_BUF_NUM, ...>{}(...);
}
```

`ScmcKernel::operator()`（`:426-464`）构造 `BlockMmad::Arguments`（A/C/bias layout）、`BlockPrologue::Arguments`（B/scale/offset layout + groupSize）、`BlockSchedulerTailResplitExpanded::Arguments`，调 `Kernel::ToUnderlyingArguments` 转为底层参数后执行 `Kernel op; op(kernelParams);`。

### 9.4 BasicBlock vs TailResplit 选择

Host 侧 `WeightQuantBatchMatmulV2TilingAS`（`adaptive_split_tiling.cpp`）根据 `transB` 与 `socVersion` 决定（`ComputeBasicTiling`，`:797-828`）：

- **TransB=True 且非 910-55**：走 `N_FIRST_TAIL_RESPLIT`（CMCT 库），`mte2Config = MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT`，并执行 `ResplitTail()` 尾块重切分。
- **TransB=False 或 910-55**：走 `N_FIRST_BASIC_BLOCK`（自研），N 为内轴无法重切分，`mte2Config` 按场景选 256 或 512。

> 910-55（310R6，1:1 配比）**只走自研 BasicBlock**（`weight_quant_batch_matmul_v2.cpp:177-285` 的 `__DAV_310R6__` 分支），不走 CMCT 库。

---

## 10. Host 侧 Tiling

### 10.1 TilingData 结构

BasicBlock 路径使用 `WeightQuantBatchMatmulV2ASTilingDataParams`（`arch35_tiling_data.h:45-63`）：

```cpp
struct WeightQuantBatchMatmulV2ASTilingDataParams {
    uint32_t cubeNumBlocksM, cubeNumBlocksN;        // 核间 M/N 切分
    uint32_t hasBias;
    uint32_t firstTailBlockCount, secondTailBlockCount;   // 尾块段数
    uint32_t weightL2Cacheable;                     // weight 是否缓存 L2
    uint32_t mainBlockL1Size, firstTailBlockL1Size, secondTailBlockL1Size;  // 三段 N 块尺寸
    uint32_t aPreloadSize;                          // A 预加载量
    uint64_t groupSize;                             // PerGroup 分组大小
    uint64_t mainBlockCount;                        // 主块段数
    uint64_t mSize, kSize, nSize;                   // 全局 M/K/N
    AscendC::tiling::TCubeTiling matmulTiling;      // baseM/baseN/baseK/stepKa/stepKb/singleCoreM/...
};
```

### 10.2 TilingKey 16 字段中的关键字段

BasicBlock 路径的 tiling key 约束（`arch35_tiling_key.h`）：

| 字段 | BasicBlock 取值 | 说明 |
|---|---|---|
| `ALGORITHM` | `WQBMMV2_ALGO_VECTOR_ANTIQUANT` (0) | 矢量核反量化 |
| `SUB_ALGORITHM` | `WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK` (3) | 基础块路径 |
| `TEMPLATE_CUSTOM` | 0/1/2/3/4/5/6 | 7 种 `(ubMte2InnerSize, ubMte2BufferNum)` 组合 |
| `ANTIQUANT_TYPE` | 1/2/3/4 | PerTensor/PerChannel/PerGroup/MX |
| `HAS_ANTIQUANT_OFFSET` | 0/1 | 是否有 offset |
| `IS_WEIGHT_NZ` | 0/1 | weight 格式 |

> `TEMPLATE_CUSTOM` 的 7 种取值（`arch35_tiling_key.h:102-109`）：
> - 0: `(512, 2)`，1: `(512, 4)`，2: `(1024, 2)`，3: `(256, 4)`
> - 4: `(512, default)`（int8 时 2 buffer，int4 时 4 buffer）
> - 5: `(256, 2)`，6: `(1024, 4)`

### 10.3 基本块形状表（`basic_block_table.h`）

Host 侧预计算了一张 **constexpr 基本块形状表**（`basic_block_table.h:176-202`），按 `(aDtypeBits, bDtypeBits)` 分两张表：

- `A16W8_ROW_VIEWS`：A=16bit, B=8bit，`StartM=96`。
- `A16W4_ROW_VIEWS`：A=16bit, B=4bit，`StartM=48`（4bit 数据量小，起始 baseM 更小）。

表项通过 `CalcMte2Bw` / `CalcMinMte2Bw`（`:84-104`）建模 MTE2 带宽与 cube 理论带宽，只保留 `bwRatio > 1.0`（MTE2 带宽超过 cube 理论下限）的 `(baseM, baseN, baseK, mDim, nDim)` 组合。每行对应一个 `mDim`（1, 2, 4, 8, 16, 32），共 6 行 `RowView`。

**带宽建模常量**（V100 平台，`basic_block_table.h:59-61`）：
- `FREQUENCY_v100 = 0.0016`（GHz）
- `HBM_BW_V100 = 1.6`（TB/s）
- `L2_BW_V100 = 5.4`（TB/s）
- `BLOCK_NUM = 32`（核数）

### 10.4 Tiling 求解流程

`WeightQuantBatchMatmulV2BasicBlockTiling::GetBasicBlockTiling`（`basic_block_tiling.h:116`）：

1. **查表**：按 `(aBits, bBits)` 选表，按 `mDim × nDim`（核间切分）选行。
2. **枚举候选**：对每个 `(baseM, baseN, baseK)`，结合 L1/UB/L0C 容量约束枚举 `(stepM, stepN, stepKa, stepKb)`。
3. **分两类求解**：
   - **cube bound 解**（`DoL1TilingForCubeBoundResult`）：MMAD 是瓶颈，优先最大化 `mDim × nDim`（分核数）与无尾块。
   - **mte2 bound 解**（`DoL1Tiling`）：MTE2 带宽是瓶颈，优先 cacheline 对齐、BL1 载入量、`mte2BWRatio`。
4. **排序选优**（`CompareCubeBoundResult` / `CompareMTE2BoundResult`，`:151-449`）：按 dtype 分支（A16W4 vs A16W8）、按 `bSize > aSize` 分支（B 优先 vs A 优先），多级比较选最优解。
5. **输出**：填充 `BasicBlockParam`，由 `adaptive_split_tiling.cpp` 转为 `WeightQuantBatchMatmulV2ASTilingDataParams` 下发。

### 10.5 AS 调度器（`adaptive_split_tiling.cpp`）

`WeightQuantBatchMatmulV2TilingAS` 是 BasicBlock / TailResplit 的统一调度器，注册于 `REGISTER_TILING_TEMPLATE_WITH_ARCH(..., ADAPTIVE_SPLIT_PRIORITY)`（`:876-877`）。其 `ComputeBasicTiling`（`:797-828`）：

1. 调 `BasicBlockTiling` 求解 `baseM/baseN/baseK/stepM/stepN/stepKa/stepKb`。
2. 按 `transB` 与 `socVersion` 选 BasicBlock 或 TailResplit。
3. TransB=True 时调 `ResplitTail()` 计算三段尾块；否则 N 为内轴，`firstTailBlockL1Size = singleCoreN`，`secondTailBlock = 0`。
4. 可选 `ExtendBaseN`（`:680-712`）：在 UB/L1/L0C 空间允许时扩展 `baseN`（减半 `baseK`、翻倍 `stepKa/stepKb/depthA1/depthB1`）以提升 B 矩阵 MTE2 效率。
5. `SetPreLoad`（`:779-795`）：m<512 且 A 较小时设置 `aPreloadSize`。

---

## 11. 主入口分派

`weight_quant_batch_matmul_v2.cpp` 的主入口按 `SOC_VERSION_TYPE` 与 `SUB_ALGORITHM` 分派（简化）：

```cpp
if constexpr (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ANTI_REG_SCSC) {
    INVOKE_WEIGHT_QUANT_BMM_OP_REG_BASE_IMPL(...);                    // RegBase
} else if (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT ||
           SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK) {
    InvokeKernel<TEMPLATE_CUSTOM, ...>(KERNEL_PARAMS);                // CMCT (TailResplit + BasicBlock)
}
// __DAV_310R6__ 分支: 只走 BasicBlock (INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL)
// __CUBE_S8S4_S4S4__ 分支: 走 ASW / IterBatch
```

> 310R6（910-55）的主入口（`:177-285`）用一长串 `if constexpr` 按 16 个 tiling key 字段的笛卡尔积显式实例化 `WeightQuantBatchMatmulV2BasicBlockController`——这是因为 310R6 为 1:1 配比（`KERNEL_TYPE_MIX_AIC_1_1`），不支持 CMCT 库，只走自研 BasicBlock，且 `VEC_ANTIQUANT_CONFIGS` 仅用 idx 0 与 idx 5（`(512,2)` 与 `(256,2)`）。

---

## 12. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `L1_SIZE` | 512 | `tool_arch35.h:45` | L1/TSCM 容量（KB） |
| `MX_GROUPSIZE` | 32 | `tool_arch35.h:48` | MX 分组大小 |
| `VEC_MAX_ELEM_B16` | 128 | `tool_arch35.h:49` | B16 寄存器元素数（256B/2B） |
| `C0_SIZE_B8` | 32 | `tool_arch35.h:51` | int8 立方体路径 C0 |
| `BLOCK_CUBE` | 16 | AscendC | NZ C0（FP16/BF16/INT8） |
| `VECTOR_REG_WIDTH` | 256 | AscendC | 矢量寄存器宽度（字节） |
| `WEIGHT_F16_UB_NZ_STRIDE` | 65 | `basic_block_config.h:29` | NZ weight F16 UB 跳写步长（规避 bank 冲突） |
| `SHIFT_FOR_BF16` | 1 | `basic_block_config.h:30` | E8M0→BF16 右移位数 |
| `DOUBLE_BUFFER_NUM` | 2 | `tool_arch35.h:43` | 双缓冲数 |
| `QUADRUPLE_BUFFER_NUM` | 4 | `tool_arch35.h:42` | 四缓冲数 |
| `UB_AVAILABLE_SIZE` | 248KB | `vec_compute.h:156` | AIV UB 可用容量 |
| `ANTIQUANT_Y_STANDARD_N_SIZE` | 64 | `vec_compute.h:178` | Y 反量化标准 N 粒度 |
| `SYNC_AIC_AIV_FLAG` | 9 | `tool_arch35.h:55` | AIV→AIC weight-ready 信号 |
| `SYNC_AIV_AIC_FLAG` | 8 | `tool_arch35.h:54` | AIC→AIV weight-consumed 信号 |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | `tool_arch35.h:56` | AIC FIXP→AIV V（VCV L0C 写完） |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | `tool_arch35.h:57` | AIV MTE3→AIC FIXP（VCV C 已读） |
| `FLAG_ID_MAX` | 16 | `tool_arch35.h:59` | flag 通道扩展基数（双子核） |
| `SYNC_MODE4` | 4 | `tool_arch35.h:58` | 跨核同步模式 |
| `BASE_BLOCK_MIN` | 96 | `basic_block_table.h:31` | 表中 baseM 最小值（A16W8） |
| `BASE_BLOCK_MAX` | 512 | `basic_block_table.h:32` | 表中 baseM/baseN 最大值 |
| `BASE_MN_LIMIT` | 256×256 | `basic_block_table.h:28` | baseM×baseN 上限 |
| `BASE_MK_LIMIT` | 256×64 | `basic_block_table.h:29` | max(baseM,baseN)×baseK 上限 |

---

## 13. 源码索引

### 13.1 Kernel 侧（`op_kernel/arch35/n_first/`）

| 文件 | 关键内容 |
|---|---|
| `weight_quant_batch_matmul_v2_basic_block_controller.h` | 控制器 `WeightQuantBatchMatmulV2BasicBlockController`，`Init`(`:44`)、`Process`(`:74`)，三段 N 循环(`:92-121`) |
| `weight_quant_batch_matmul_v2_basic_block.h` | 主体 `WeightQuantMatmulBasicBlock`，`ComputeBasicBlock`(`:253`)，三种 AIV 模式(`:117`/`:175`)、AIC 模式(`:225`)、跨核同步(`:287-328`) |
| `weight_quant_batch_matmul_v2_cube_compute.h` | AIC `WeightQuantBatchMatmulV2CubeCompute`，L1 布局(`:347-407`)、`LaunchMatmul`(`:109`)、A 单/双缓冲(`:186`/`:229`)、`CheckMaxSpace`(`:100`)、`PreloadA`(`:326`)、`EndSync`(`:273`)、`ClearAFullLoadFlag`(`:293`) |
| `weight_quant_batch_matmul_v2_vec_compute.h` | AIV `BasicBlockLibVectorAntiQuantCompute`，UB 布局(`:210-272`)、`CopyGmToUb`(`:356`)、MX scale 即时转换(`:471-503`)、`WeightAntiQuantCompute`(`:595`)、`WeightHighBitUbToL1`(`:999`)、`CopyWeightHighBitForAligned/Unaligned`(`:1041`/`:1063`)、Y 反量化(`:1093`)、`End` 事件回收(`:1166`) |
| `basic_block_vf_nd.h` | ND 反量化微核：`AntiQuantB8CommonNdKn/NdNk`(`:365`/`:414`)、`AntiQuantFP8NdKnVf/NdNkVf`(`:211`/`:105`)、`AntiQuantInt4NdKn/NdNk`(`:510`/`:459`)；FP8 奇偶拆分(`:120-135`) |
| `basic_block_vf_nz.h` | NZ 反量化微核：`AntiQuantInt4NzKnVf`(`:62`)、`AntiQuantS8S4NzKnGroupVf`(`:111`)；S8S4 两步 cast(`:148-154`) |
| `basic_block_vf_mx.h` | MX 反量化微核：`MxScaleVf`(`:74`)、`MxKnScaleVf`/`MxNkScaleVf`(`:161`/`:132`)、`MxKnWeightVf`/`MxNkWeightVf`(`:237`/`:190`)、`AntiQuantFp4NzKnVf`(`:279`)；E8M0→BF16 位级转换(`:82-99`) |
| `anti_quant_y_vf.h` | Y 输出反量化 `AntiQuantYB32`(`:46`)，INT32→FP32→×cScale×kScale+bias→FP16 |
| `basic_block_config.h` | `WqmmConfig`(`:32`)、`BasicBlockOffsetParam`(`:41`)、`VecAntiQuantConfig`(`:58`)、`UbConsumeConfig`/`L1ConsumeConfig`、5 种 `UbBufferInfo`(`:91-174`)、`VfConfig`(`:198`) |
| `weight_quant_batch_matmul_v2_vcv_basic_block.h` | VCV 变体 `WeightQuantVcvMatmulBasicBlock`，`ComputeBasicBlockNzKn`(`:142`)，双重切分(N+M)，flag 3/4 同步 |
| `../cmct_convertor.h` | CMCT 库托管变体，`ScmcKernel`(`:386`)、`InvokeKernel`(`:467`)、`ConfigBAntiquantScmc` 5 特化(`:273-384`) |
| `../tool_arch35.h` | 平台常量、`DataCopyPad2D`(`:85`)、`GetKBUnit`(`:111`)、`CeilAlign/CeilDiv`、`MatmulL1GmType`(`:125`) |
| `../weight_quant_batch_matmul_v2.cpp` | 主入口，`VEC_ANTIQUANT_CONFIGS` 7 配置(`:74-82`)，分派逻辑(`:159-176`/`:177-285`) |

### 13.2 Host 侧（`op_host/op_tiling/arch35/`）

| 文件 | 关键内容 |
|---|---|
| `weight_quant_batch_matmul_v2_basic_block_tiling.h` | `WeightQuantBatchMatmulV2BasicBlockTiling` 类，`BasicBlockParam`/`L1TilingParam`/`PlatformParam`，比较函数 `CompareCubeBoundResult`/`CompareMTE2BoundResult*`(`:151-449`) |
| `weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | tiling 求解实现，`GetBasicBlockTiling`、`DoL1Tiling`、`DoL1TilingForCubeBoundResult`、`GetFinalResult` |
| `weight_quant_batch_matmul_v2_basic_block_table.h` | constexpr 基本块形状表 `A16W8_ROW_VIEWS`/`A16W4_ROW_VIEWS`，带宽建模 `CalcMte2Bw`/`CalcMinMte2Bw`(`:84-104`) |
| `weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | AS 调度器 `WeightQuantBatchMatmulV2TilingAS`，`ComputeBasicTiling`(`:797`)、`ResplitTail`、`ExtendBaseN`(`:680`)、`SetPreLoad`(`:779`)、`GetTilingKey`(`:831`) |
| `../weight_quant_batch_matmul_v2_tiling_key.h` | `OptimizationAlgorithmSubCategory::N_FIRST_BASIC_BLOCK = 3`(`:50`) |

---

## 14. 阅读建议

1. **先读总览**：[arch35 总览](arch35_overview.md)——建立算子公式、反量化原理、五条 Tiling 路径的整体认知。
2. **再读本文**：理解 BasicBlock 路径的类层次、N-first 切分、AIC/AIV 双核流水、跨核同步。
3. **按需读专题**：
   - [arch35 反量化详细介绍](arch35_antiquant.md)：本文第 7 节微核的反量化原理补充、RegBase 9 个 PerGroup 微核对照。
   - [arch35 矢量核详细介绍](arch35_vector_core.md)：AIV 硬件、UB 多缓冲、HardEvent 同步细节。
   - [arch35 立方体核详细介绍](arch35_cube_core.md)：AIC 硬件、MMAD、FixPipe 管道、MatmulImpl 用法。
   - [arch35 L1 详细介绍](arch35_l1.md)：L1 缓冲布局、weight L1 双缓冲、bank 冲突规避、A 单/双缓冲策略。
   - [arch35 UB 详细介绍](arch35_ub.md)：AIV UB 布局、5 种 `UbBufferInfo`、MTE2/V/MTE3 三管道流水、多缓冲同步。
   - [arch35 L0 详细介绍](arch35_l0.md)：L0A/L0B/L0C 驱动、FixPipe、L0C→GM/UB（VCV 的 `GetTensorC(yUb)`）。
   - [arch35 Tiling 详细介绍](arch35_tiling.md)：五条 Tiling 路径的 TilingData/TilingKey 全貌、Host 求解流程。
4. **API 调用参考**：[aclnnWeightQuantBatchMatmulV2](aclnnWeightQuantBatchMatmulV2.md)、[aclnnWeightQuantBatchMatmulV3](aclnnWeightQuantBatchMatmulV3.md)、[aclnnWeightQuantBatchMatmulNz](aclnnWeightQuantBatchMatmulNz.md)。

---

## 15. 相关文档

- [arch35 平台总览](arch35_overview.md)
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)
- [arch35 UB（Unified Buffer）详细介绍](arch35_ub.md)
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
- [arch35 FixPipe 详细介绍](arch35_fixpipe.md)
