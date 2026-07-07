# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（N-first 策略）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上**矢量核软件反量化路径族的顶层策略文档**，专门介绍 **N-first 策略**——即以 N 轴（weight 所在轴）为切分与生产主线的反量化 + 矩阵乘协同方案。
>
> N-first 策略包含两条子路径：`N_FIRST_BASIC_BLOCK`（自研基础块）与 `N_FIRST_TAIL_RESPLIT`（CMCT 库托管 + 尾块重切分）。两者共享同一套 AIV 反量化微核、同一种「AIV 反量化 → L1 → AIC MMAD」ping-pong 数据流，差异仅在尾块调度方式与执行体归属。
>
> 本文从「为什么叫 N-first → 策略分层 → Host 决策 → 切分与缓存 → 数据流与同步 → 变体与对照」逐层展开。各实现组件的深入细节见文末「相关文档」所列的专题文档。
>
> 相关源码位置：
> - **Kernel 侧**（`op_kernel/arch35/`）：
>   - `weight_quant_batch_matmul_v2.cpp`：算子主入口，`ALGORITHM` / `SUB_ALGORITHM` 路径分派（`:164-176`）
>   - `n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`：自研基础块控制器，核间任务分派
>   - `n_first/weight_quant_batch_matmul_v2_basic_block.h`：AIC/AIV 双核协同总调度
>   - `n_first/weight_quant_batch_matmul_v2_cube_compute.h`：AIC 侧 MMAD 驱动、L1 布局、A 预加载
>   - `n_first/weight_quant_batch_matmul_v2_vec_compute.h`：AIV 侧反量化驱动、UB 布局、三管道流水
>   - `n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：VCV 变体（NZ + INT8 输出 + Y 反量化）
>   - `cmct_convertor.h`：CMCT 库托管变体（TailResplit 执行体）
>   - `weight_quant_batch_matmul_v2_arch35_tiling_key.h`：Tiling Key 16 字段与路径约束
>   - `weight_quant_batch_matmul_v2_arch35_tiling_data.h`：4 种 TilingData 结构
>   - `tool_arch35.h`：平台常量、同步 flag、`DataCopyPad2D`
> - **Host 侧**（`op_host/op_tiling/arch35/`）：
>   - `weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：**N-first 策略的主求解器**（分派 BasicBlock / TailResplit）
>   - `weight_quant_batch_matmul_v2_basic_block_tiling.cpp`：RegBase 路径的基本块求解器（带宽建模）

---

## 1. 算子定位与反量化背景

`WeightQuantBatchMatmulV2` 完成**伪量化场景的批量矩阵乘**：

$$
y = x @ ANTIQUANT(weight) + bias
$$

其中 $weight$ 以低比特存储（INT8/INT4/INT32/FP8/FP4），需先**反量化**为高精度浮点（FP16/BF16）才能与 $x$ 做矩阵乘：

$$
ANTIQUANT(weight) = (weight + antiquantOffset) \times antiquantScale
$$

arch35 上有两条反量化硬件路径：

| 反量化路径 | 发生位置 | weight 进 L0B 时类型 | MMAD 累加类型 |
|---|---|---|---|
| **矢量核软件反量化** | AIV 的 UB 内，**B 进 L0B 之前** | FP16/BF16 | FP32 |
| **FixPipe 硬件反量化** | AIC 的 L0C→GM 阶段，**MMAD 累加之后** | INT8/INT4 | INT32 |

**N-first 策略属于矢量核软件反量化路径**：AIV 把低比特 weight 在 UB 内提前反量化为 FP16/BF16，再经 L1 送入 L0B，AIC 做 FP16×FP16→FP32 的纯浮点乘累加。这使得该路径能支持全部反量化粒度（PerTensor/PerChannel/PerGroup/MX）、全部 weight dtype 与 offset，是**精度最高、灵活性最强**的反量化方案，也是 arch35 矢量核反量化的**通用主力**。

> FixPipe 路径（ASW / IterBatch）不支持 offset、不支持 PerGroup/MX、要求 weight 为 ND，是「吞吐优先、受限较多」的另一条路径，不属于本文范围。

---

## 2. 什么是 N-first 策略

### 2.1 命名由来：「N 轴优先」的数据流

「N-first」并非指 cube 的循环迭代序（cube 在 N-first 路径上恒定采用 `iterateOrder=0`，即 M 外 N 内，见 §6.3），而是指**整体数据流与切分策略以 weight 所在的 N 轴为主线**：

1. **weight 沿 N 轴布局**：weight（右矩阵 B）的通道维是 N。反量化的 scale/offset 也沿 N 轴分布（PerChannel）或沿 (N, K/group) 分布（PerGroup/MX）。
2. **N 轴优先反量化**：AIV 先把沿 N 切分的 weight 块在 UB 内反量化为 FP16，再 `UB → MTE3 → L1 → L0B`，**先于** AIC 的 cube 计算。即「weight 先生产、cube 后消费」。
3. **N 轴优先切分**：核间切分以 N 轴为主轴（`cubeNumBlocksN`），并在 N 轴上做多级尾块重切分；M 轴为辅（`cubeNumBlocksM`），按 `M_MAX_SIZE` 粒度粗切。
4. **N 轴优先缓存**：`iterateOrder=0`（M 外 N 内）使得 A 矩阵全载一次、weight 沿 N 被多个 M 块重复读，因此 weight 是 L2 cache 的受益方，`weightL2Cacheable` 成为该路径的关键缓存开关。

### 2.2 核心设计三要素

| 设计要素 | 说明 |
|---|---|
| **AIV 反量化 → L1 → AIC MMAD 的 ping-pong 流水** | AIV 把低比特 weight 反量化为 FP16/BF16 写入 L1 的 P0/P1 双缓冲；AIC 从 L1 读取做 MMAD。两核通过 `CrossCoreSetFlag/CrossCoreWaitFlag` 同步。 |
| **N 轴三级切分（主块 + 一级尾块 + 二级尾块）** | N 方向被切成规整的「主块」+ 平衡尾负载的「一级尾块」+「二级尾块」，保证 L1 上 weight 块尺寸规整、MTE2 带宽高效、多核尾波不空转。 |
| **编译期特化的反量化微核** | 反量化的「cast + add + mul」三步以 `MicroAPI` 寄存器级指令实现，按 `(weight dtype, weight format, transB, antiQuantType)` 编译期特化，零运行期分派开销。 |

### 2.3 在五条 Tiling 路径中的位置

arch35 上算子按 `ALGORITHM` × `SUB_ALGORITHM` 两个 tiling key 字段分派：

| 路径 | `SUB_ALGORITHM` | 反量化执行 | AIV 参与 | 适用场景 |
|---|---|---|---|---|
| **N-first BasicBlock** | `N_FIRST_BASIC_BLOCK` (3) | AIV UB | 是 | **N-first 主力**，通用矢量核反量化 |
| **N-first TailResplit** | `N_FIRST_TAIL_RESPLIT` (2) | AIV UB（CMCT 库托管） | 是（`SUB_BLOCK_NUM=2`） | 高性能场景的 CMCT 库托管变体 |
| **VCV** | BasicBlock 变体 | AIV UB + Y 反量化 | 是（切 N + 切 M） | NZ + INT8 输出，AIV 额外做 Y 反量化 |
| RegBase | `ANTI_REG_SCSC` (5) | AIV UB | 是（双子核 N/K 切分） | PerGroup 专用 9 微核 |
| ASW / IterBatch | `ASW` (4) / `ITERATE_BATCH` (6,8) | FixPipe 硬件 | 否（`AIC_ONLY`） | 不支持 offset / PerGroup / MX |

**BasicBlock、TailResplit、VCV 三者构成 arch35 矢量核反量化路径的「N-first 基础块路径族」**：共享同一套 AIV 反量化微核与 UB 布局，差异仅在块调度与尾块切分的实现归属。

> 子路径常量定义：`op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_key.h:46-55`（`OptimizationAlgorithmSubCategory` 枚举）；kernel 侧宏定义：`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h:94-95`。

---

## 3. 两条 N-first 子路径：BasicBlock vs TailResplit

### 3.1 共同点

两者共享：

- **同一套 AIV 反量化微核**：ND/NZ/MX 三组寄存器级微核（`basic_block_vf_nd.h` / `basic_block_vf_nz.h` / `basic_block_vf_mx.h`）。
- **同一种数据流**：`GM(weight 低比特) → AIV UB → V(反量化) → UB(FP16) → MTE3 → L1 → L0B(FP16) → MMAD → L0C(FP32) → FIXP → GM(y)`。
- **同一份 TilingData 结构**：`WeightQuantBatchMatmulV2ASTilingDataParams`（`arch35_tiling_data.h:45-62`）。
- **同一组跨核同步 flag**：`SYNC_AIC_AIV_FLAG=9`（AIC→AIV）、`SYNC_AIV_AIC_FLAG=8`（AIV→AIC），见 `tool_arch35.h:54-55`。

### 3.2 差异点

| 维度 | N_FIRST_BASIC_BLOCK | N_FIRST_TAIL_RESPLIT |
|---|---|---|
| **执行体** | 自研 `WeightQuantBatchMatmulV2BasicBlockController`（`n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`） | CMCT 库托管（`cmct_convertor.h` 的 `InvokeKernel` → `ScmcKernel` + `BlockSchedulerTailResplitExpanded`） |
| **尾块重切分** | 由自研控制器的 `Process()` 在 kernel 侧遍历 `mainBlockCount` / `firstTailBlockCount` / `secondTailBlockCount`（见 §5.4） | 由 CMCT 库的 `BlockSchedulerTailResplitExpanded` 调度器实现同样的三级遍历 |
| **AIV 子核数** | 标准 `KERNEL_TYPE_MIX_AIC_1_2`（1:2，`SUB_BLOCK_NUM=2`）；910-55 为 1:1 | `SUB_BLOCK_NUM=2`（强制双 AIV 子核） |
| **准入门槛** | 通用场景（默认） | 高性能场景（`CheckHighPerfScene()` 通过） |
| **A 预加载** | 不启用 | 启用 `aPreloadSize`（`SetPreLoad()`） |
| **`TEMPLATE_CUSTOM` 选择** | 非 transB ND 场景多为 `MTE2_INNER_SIZE_256_BUF_NUM_4`；transB 场景为 `MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT` | 由 `SetInnerSize()` 在 `{256,512,1024}×{2,4}` 组合中择优 |
| **baseN 重算** | 不做 | 调用 `RecalculateBaseBlockSize()` 在 N 刚超过一波核时扩 baseN、缩 baseK |
| **Kernel 任务类型** | 950：`KERNEL_TYPE_MIX_AIC_1_2`（1 AIC : 2 AIV）；910-55：`KERNEL_TYPE_MIX_AIC_1_1`（1:1） | `KERNEL_TYPE_MIX_AIC_1_2`（强制 1:2，`SUB_BLOCK_NUM=2`） |
| **CMCT 库依赖** | 910-55 无 CMCT 库，走 `INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL` 宏直接实例化自研控制器 | 950 由 `InvokeKernel` → `ScmcKernel` → `KernelMatmulAPrefetchBAntiquant` 托管 |

### 3.3 kernel 侧分派

主入口 `weight_quant_batch_matmul_v2.cpp:164-176` 按 `SUB_ALGORITHM` 分派：

```cpp
if constexpr (SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT ||
              SUB_ALGORITHM == WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK) {
    InvokeKernel<TEMPLATE_CUSTOM, TRANS_A, TRANS_B, ANTIQUANT_TYPE, HAS_ANTIQUANT_OFFSET,
                 IS_BIAS_FP32, IS_WEIGHT_NZ>(KERNEL_PARAMS);   // cmct_convertor.h 托管
}
```

> 注意：`InvokeKernel`（`cmct_convertor.h`）会根据 `TEMPLATE_CUSTOM` 在编译期决定是实例化 CMCT 库的 `KernelMatmulAPrefetchBAntiquant`（TailResplit）还是自研的 `WeightQuantBatchMatmulV2BasicBlockController`（BasicBlock）。910-55（`__DAV_310R6__`）走独立的 `INVOKE_WEIGHT_QUANT_BMM_ADAPTIVE_SPLIT_OP_IMPL` 宏直接实例化自研控制器（`weight_quant_batch_matmul_v2.cpp:177-232`），因为该平台无 CMCT 库支持。

---

## 4. Host 侧路径决策

N-first 策略的路径选择、切分参数、缓存策略全部在 Host 侧的 **AS（Adaptive Split）求解器** 中完成，入口为 `WeightQuantBatchMatmulV2TilingAS::DoOpTiling()`。

### 4.1 决策总流程

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp:135-172`：

```
DoOpTiling():
  ├─ 设置 l1NMaxSize_ (950=256; 910-55: transB?128:256)
  ├─ highPerfFlag = CheckHighPerfScene()        // 高性能准入
  ├─ ComputeCubeTiling(highPerfFlag)            // 核间 M×N 切分 + weightL2Cacheable
  ├─ if (910-55):
  │     ComputeBasicTiling()                    // -> N_FIRST_BASIC_BLOCK
  │  else:
  │     if (highPerfFlag):
  │        ComputeTailResplitTiling()           // -> N_FIRST_TAIL_RESPLIT
  │     else:
  │        ComputeBasicTiling()                 // -> N_FIRST_BASIC_BLOCK
  └─ if (highPerfFlag): SetPreLoad()            // A 预加载
```

### 4.2 高性能准入：`CheckHighPerfScene()`

`adaptive_split_tiling.cpp:515-531`。高性能（→ TailResplit）需同时满足：

1. **`transACDtypeRestriction`**：`!transA && cDtype != INT8`（A 不转置、输出非 INT8）；
2. 且属于以下之一：
   - **a16w8w4NdHighPerfScene**：`transB && PER_CHANNEL`（A16W8/W4 ND 转置 + PerChannel）
   - **a16MxFp4NdHighPerfScene**：`mxFp4 && transB && !NZ`（MX FP4 ND 转置）
   - **`IsWeight4Nz()`**：`(int4 || mxFp4) && nzSceneFlag`（W4/FP4 NZ 非转置）

> `CheckHighPerfScene()` 在 910-55 上恒返回 false（`adaptive_split_tiling.cpp:524`），因此 910-55 永远走 BasicBlock。

### 4.3 平台 × 场景 → 子路径对照

| 平台 | 场景 | 子路径 |
|---|---|---|
| **910-55**（1:1 mix） | 任意 | `N_FIRST_BASIC_BLOCK`（自研，无 CMCT 库） |
| **950** + 高性能（transB+PerChannel / mxFp4-ND / W4·FP4-NZ） | — | `N_FIRST_TAIL_RESPLIT`（CMCT 库托管） |
| **950** + 非高性能（如 PerTensor/PerGroup ND-transB、非 transB ND） | — | `N_FIRST_BASIC_BLOCK`（自研） |

### 4.4 `ComputeTailResplitTiling()` 三步

`adaptive_split_tiling.cpp:542-554`：

1. **`ResplitTail()`**（`:547`）——N 轴三级尾块重切分（见 §5）。
2. **`SetInnerSize()`**（`:550`，`:614-661`）——根据 `weightL1K`、`kSize`、`blockL1MaxSize` 在 `{256,512,1024}×{2,4}` 中挑选 MTE2 内轴 K 配置（对应 `TEMPLATE_CUSTOM`）。
3. **`RecalculateBaseBlockSize()`**（`:553`，`:668-712`）——当 N 刚超过一波核（`aicNum * l1NMaxSize_ < nSize ≤ 2 * aicNum * l1NMaxSize_`）且为 PerChannel/PerGroup 时，扩 baseN、缩 baseK、加倍 stepKa/stepKb/depthA1/depthB1，提升 B 矩阵 MTE2 效率（`ReSetTilingAfterExtendedBaseN()` `:714-737`）。

### 4.5 `ComputeBasicTiling()` 两分支

`adaptive_split_tiling.cpp:797-828`：

- **transB 且非 910-55**：仍调用 `ResplitTail()` 做三级尾块重切分，但 `mte2Config = MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT`（`:800-805`）。
- **非 transB 或 910-55**：**N 为内轴，无法重切分**——`mainBlockL1Size = singleCoreN`，`firstTailBlockL1Size = singleCoreN`，`secondTailBlock* = 0`（`:807-818`）。`mte2Config` 取 `MTE2_INNER_SIZE_256_BUF_NUM_4`（950）或 `MTE2_INNER_SIZE_{512,256}_BUF_NUM_2`（910-55，按 transB 选）。

> 关键理解：**transB 决定 N 是否为「可重切分的外轴」**。transB=True 时 N 是外轴，可做多级尾块重切分；transB=False 时 N 是内轴（cube 内层循环），细粒度切分会破坏搬运效率，故不重切分。

### 4.6 路径准入约束：`IsCapable()`

AS 求解器在被注册到 `DAV_3510` 平台（优先级 `ADAPTIVE_SPLIT_PRIORITY=7`）后，框架会先调用 `IsCapable()`（`adaptive_split_tiling.cpp:76-113`）判断当前 shape/dtype 是否可由 N-first 路径承接。以下场景会被**拒绝**并回退到其它 tiling 模板：

| 约束 | 条件 | 失败原因 |
|---|---|---|
| **scale dtype** | `antiQuantScaleDtype == DT_UINT64` | DAV3510 上不支持 UINT64 scale（报错退出） |
| **INT4 + NZ + 转置** | `bDtype==INT4 && bFormat==NZ && (transA \|\| transB)` | INT4 NZ 不允许任何转置 |
| **NZ c0** | `bFormat==NZ && c0Size != 16` | AS 模板仅支持 NZ 的 c0=16 |
| **PerGroup 迁移场景** | `antiQuantType==PER_GROUP` 且非 `(INT4 + NZ + groupSize∈{32,64,128,256})` | PerGroup 仅从 RegBase 迁移 INT4+NZ 的 4 种 groupSize |

> 通过 `IsCapable()` 后才进入 `DoOpTiling()`。这些约束保证了 N-first 路径只在硬件能高效处理的 shape 上启用。

### 4.7 cube tiling 优化：`OptimizeMatmulTiling()` 与 baseK 放大

`ComputeCubeTiling()` 内部在分核（`ComputeCubeSplit`）之后调用 `OptimizeMatmulTiling()`（`adaptive_split_tiling.cpp:431-478`），对 `baseM/baseN/baseK/stepK/depth` 做精细化修正，这是决定 cube 流水深度的关键一步：

1. **`singleCoreM`/`baseM` 收敛**（`:434-439`）：按实际 `cubeNumBlocksM` 重算 `singleCoreM = CeilDiv(mSize, cubeNumBlocksM)`，`baseM = min(baseM, CeilAlign(singleCoreM, 16))`——M 较小时不会浪费 L0A 空间。
2. **`singleCoreN` 收敛**（`:442-445`）：`singleCoreN = min(l1NMaxSize_, CeilAlign(CeilDiv(nSize, cubeNumBlocksN), 16))`。
3. **A16W4-NZ-PerGroup 特殊路径**（`:447-451`）：走 `OptimizeMatmulTilingInA16W4Nz()`，在 `{512,256}×{512,256,128,64}` 的 `(L1_K, L0_BASE_K)` 组合中遍历寻找可容纳的最优 baseK（分 A 全载 / 非全载两条子路径 `EnlargeBaseKInFullloadA` / `EnlargeBaseKNotFullloadA`）。
4. **baseK 放大 `EnlargeBaseK()`**（`:352-375`，910-55 跳过）：
   - 默认 `baseK=64`（L0_BASE_K_LIST 末位）。
   - 当 `transB && antiQuantType != PER_TENSOR`，或 `mxFp4 && NZ` 时，在 `{256,128,64}`（mxFp4-NZ 为 `{128,64}`）中从大到小找第一个同时满足 L0A 与 L0B 容量的 baseK。
   - **目的**：baseK 越大，K 方向的 MMAD 迭代次数越少、L0A/L0B 搬运头开销越低；但受 L0A（64KB）和 L0B 容量约束。
5. **A 全载判定**（`:470-477`）：当 `baseM * kAlign * sizeof(aDtype) <= aL1MaxSize`（无 bias 256KB / 有 bias 240KB）时，A 矩阵可在 L1 全载——此时 `stepKa = CeilDiv(kAlign, baseK)`、`depthA1 = stepKa`（单 buffer，不再 ping-pong）。这直接决定 kernel 侧 `al1DbNum_` 取 `SINGLE_BUFFER_NUM` 还是 `DOUBLE_BUFFER_NUM`（见 §8.7）。

> baseK 放大与 A 全载判定共同决定 cube 侧的流水深度，是 N-first 路径吞吐调优的核心。详见 [arch35 Tiling 详细介绍](arch35_tiling.md)。

---

## 5. N 轴多级尾块重切分

这是 N-first 策略的**核心调度巧思**，由 `ResplitTail()`（`adaptive_split_tiling.cpp:556-612`）实现，目标是让 N 方向的尾块在多核间尽可能均衡，避免尾波部分核空转。

### 5.1 三级块结构

N 轴被切分为三段：

| 块类型 | tiling 字段 | 大小 | 数量 | 用途 |
|---|---|---|---|---|
| **主块**（mainBlock） | `mainBlockL1Size` / `mainBlockCount` | `l1NMaxSize_`（256，或 128） | `mainBlockCount`（向下对齐到 `cubeNumBlocksN` 的倍数，匀出一波给尾块） | 规整主体，MTE2 效率最高 |
| **一级尾块**（firstTailBlock） | `firstTailBlockL1Size` / `firstTailBlockCount` | `tailSize / tailBlockCount` | `tailBlockCount - tailSize % tailBlockCount` | 尾部主体，与二级尾块搭配均衡负载 |
| **二级尾块**（secondTailBlock） | `secondTailBlockL1Size` / `secondTailBlockCount` | `firstTailBlockL1Size + 1` | `tailSize % tailBlockCount` | 余数块，比一级尾块多 1 个元素，吸收 N 不能整除的部分 |

其中 `tailSize = nSize - mainBlockCount * mainBlockL1Size`（`:583`），`tailBlockCount = (mainBlockCountDefault >= cubeNumBlocksN) ? 2*cubeNumBlocksN : cubeNumBlocksN`（`:599-600`）——主块多时用两波核扫尾，主块少时用一波。

### 5.2 均衡原理

将 `tailSize` 尽量均分到 `tailBlockCount` 块：大多数块大小为 `floor(tailSize / tailBlockCount)`（一级尾块），剩余 `tailSize % tailBlockCount` 块各多 1 个元素（二级尾块）。这样所有核在尾波都有活干，且单块不超过基本块最大规格。

### 5.3 NZ 场景的 16 倍缩放

W4/FP4 NZ 场景下，N 轴实际是 `n1`（N 已按 `BLOCK_CUBE=16` 折叠）。`ResplitTail()` 先在 `n1` 维度上切分（`mainL1SizeDefault = l1NMaxSize_ / 16`，`nSize = CeilDiv(nSize, 16)`，`:562-565`），最后把所有块大小乘回 16（`:586, 608-611`）。

### 5.4 kernel 侧的三级遍历

自研控制器 `WeightQuantBatchMatmulV2BasicBlockController::Process()`（`n_first/weight_quant_batch_matmul_v2_basic_block_controller.h:75-124`）按 `cubeNumBlocksN` 步长轮流遍历三段：

```cpp
// 主块：步长 cubeNumBlocksN 轮流领取
for (mainBasicBlockIdx = nDimIdx; mainBasicBlockIdx < mainBlockCount;
     mainBasicBlockIdx += cubeNumBlocksN) {
    nL1Size = mainBlockL1Size;  nOffset = mainBasicBlockIdx * mainBlockL1Size;
    ComputeBasicBlock(...);
}
// 一级尾块
for (tailBasicBlockIdx = nDimIdx; tailBasicBlockIdx < firstTailBlockCount;
     tailBasicBlockIdx += cubeNumBlocksN) {
    nOffset = mainBlockNOffset + tailBasicBlockIdx * firstTailBlockL1Size;
    nL1Size = min(firstTailBlockL1Size, nSize - nOffset);
    ComputeBasicBlock(...);
}
// 二级尾块
for (; tailBasicBlockIdx < totalTailBlockCount; tailBasicBlockIdx += cubeNumBlocksN) {
    nOffset = firstTailBlockNOffset + (tailBasicBlockIdx - firstTailBlockCount) * secondTailBlockL1Size;
    nL1Size = min(secondTailBlockL1Size, nSize - nOffset);
    ComputeBasicBlock(...);
}
```

每个核按 `curBlockIdx = mDimIdx * cubeNumBlocksN + nDimIdx` 领取任务（`:68-69`），`blockDim = cubeNumBlocksM * cubeNumBlocksN`（`PostTiling()` `:66`）。CMCT 库的 `BlockSchedulerTailResplitExpanded` 实现同样的三级遍历逻辑。

---

## 6. 核间切分与缓存策略

### 6.1 M×N 核间网格

`ComputeCubeSplit()`（`adaptive_split_tiling.cpp:248-288`）决定 `cubeNumBlocksM` × `cubeNumBlocksN`：

- **非高性能 / 910-55**（`:262-287`）：`cubeNumBlocksN = min(aicNum, CeilDiv(nSize, l1NMaxSize_))`；`cubeNumBlocksM = min(CeilDiv(mSize, M_MAX_SIZE=256), aicNum / cubeNumBlocksN)`。transB 场景若分核只用一半，会尝试把 L1 粒度减半重新切分（`:267-282`）。
- **高性能**（`ComputeHighPerfSceneCubeSplit()` `:290-350`）：当 M 较小（≤256，或 ≤240 带 bias）且 N 较小时，**遍历所有可能的 `mBlkNum`**，按理论搬运量 `mte2Cost = sizeof(aDtype)*mSize*nBlkNum + sizeof(bDtype)*nSize*mBlkNum`（4-bit 折半）选最小解（`:322-327`）；M 较大时用固定 `4:8` 风格切分。

> `M_MAX_SIZE = 256`、`M_MAX_SIZE_WITH_BIAS_QUANT` 见 `SetDefaultMatmulTiling()` `:208-212`。

### 6.2 `weightL2Cacheable`：weight 的 L2 缓存开关

`ComputeCubeSplit()` 同时决定 `weightL2Cacheable`：

- **高性能**（`:258`）：`weightL2Cacheable = (cubeNumBlocksM > 1) || (kSize % minCacheLine != 0)`。
  - `cubeNumBlocksM > 1`：多个 M 核共享同一 N 列 weight → L2 复用收益高。
  - `kSize % minCacheLine != 0`：K 不按 cacheline 对齐 → 开 L2 规避碎片。
  - `minCacheLine = 128`（8-bit）或 `256`（4-bit，对应 128B cacheline）。
- **非高性能**（`:262`）：`weightL2Cacheable = 1`（默认开）。

kernel 侧，AIV 在 `UpdateGlobalAddr()` 中根据该标志决定是否对 weight 关闭 L2 cache（`n_first/weight_quant_batch_matmul_v2_vec_compute.h:199-201`）：

```cpp
if (!weightL2Cacheable) {
    wGlobal_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
}
```

### 6.3 `iterateOrder=0`：M 外 N 内，让 weight 享受 L2

N-first 路径上 cube 的 `iterateOrder` **恒为 0**（`SetDefaultMatmulTiling()` `adaptive_split_tiling.cpp:238`），即 **M 外 N 内**：

- M 外：A 矩阵全载一次，沿 N 重复读 weight。
- N 内：weight 沿 N 被多个 M 块重复读 → **weight 是 L2 复用受益方**。

这与 `weightL2Cacheable` 互补：N-first 把 weight 放在 L2 受益侧，`iterateOrder=0` 让 weight 成为 L2 复用张量。两者共同保证 weight 的 MTE2 带宽。

> 注意：另一个 `iterateOrder`（RegBase 路径上由 `basic_block_tiling.cpp:295` 动态计算）是独立概念，不要混淆。N-first 路径不复用它。

---

## 7. A 矩阵预加载

仅高性能（TailResplit）路径启用，由 `SetPreLoad()`（`adaptive_split_tiling.cpp:779-795`）计算 `aPreloadSize`：

```
准入：m < 512 且 aSize < cubeNumBlocksM * cubeNumBlocksN * aL1MaxSize
aPreloadSize = CeilAlign(CeilDiv(mSize*kSize, cubeNumBlocksM*cubeNumBlocksN), 64)
```

- 值为 A 矩阵每核应分摊的元素数，对齐到 64（=128B cacheline）。
- `0` 表示不预加载。
- kernel 侧由 `WeightQuantBatchMatmulV2CubeCompute::PreloadA()`（`n_first/weight_quant_batch_matmul_v2_cube_compute.h:326-343`）在 `Init()` 阶段用 `DataCopyPad` 把 A 的对应分片提前搬入 L1，`PipeBarrier<PIPE_MTE2>()` 保证可见性。

预加载的目的是在 AIV 反量化 weight 的 prologue 期间，AIC 不空等，而是先把 A 搬好，与后续 `CopyAAndBiasGmToL1` 配合减少 A 的重复搬运。

---

## 8. 端到端数据流与双核 ping-pong 流水

### 8.1 总数据流

```
GM(weight 低比特, scale, offset) ──MTE2──▶ AIV UB ──V(Cast+Add+Mul)──▶ AIV UB(FP16)
                                                                      │
                                                                      ▼ MTE3
                                                                   L1(weightF16L1 P0/P1)
                                                                      │
                                          [跨核同步: AIV NotifyCube]   │ MTE1
                                                                      ▼
AIC: GM(x FP16) ──MTE2──▶ L1(aF16L1) ──MTE1──▶ L0A(FP16) ─┐
                                                            ├──MMAD──▶ L0C(FP32) ──FIXP──▶ GM(y)
                              L1(weightF16L1) ──MTE1──▶ L0B(FP16) ─┘
```

### 8.2 AIV 三管道流水

AIV 侧由 `BasicBlockLibVectorAntiQuantCompute`（`n_first/weight_quant_batch_matmul_v2_vec_compute.h`）驱动三管道：

| 管道 | 职责 | 同步事件 |
|---|---|---|
| **MTE2** | GM→UB 搬运低比特 weight + scale + offset | `V_MTE2`（V 消费完才允许 MTE2 覆盖该 UB 输入槽） |
| **V** | 寄存器级反量化（cast+add+mul） | `MTE2_V`（MTE2 搬完才能算）、`MTE3_V`（MTE3 搬完才能复用该 UB 输出槽） |
| **MTE3** | UB(FP16)→L1 搬运反量化后 weight | `V_MTE3`（V 算完才能搬） |

UB 缓冲数：输入侧 `ubMte2BufferNum=2`；输出侧 ND 场景 `DOUBLE_BUFFER_NUM=2`，NZ 场景 `QUADRUPLE_BUFFER_NUM=4`（`basic_block_config.h:176-196`）。

#### 8.2.1 AIV 的两级 K 循环

AIV 侧的 weight 生产并非单层循环，而是**两级 K 循环**（`basic_block.h:144-168` NdNkNzKn 路径；`:197-222` NdKn 路径）：

- **外层（MTE2 粒度）**：`for (kMte2Offset = 0; kMte2Offset < kSize; kMte2Offset += ubMte2InnerSize)`——以 `vecConfig.ubMte2InnerSize`（256/512/1024）为步长从 GM 搬 weight 到 UB，每次搬 `(nL1Size, ubMte2InnerSize)` 一块。
- **内层（L1 粒度）**：`for (kOffset = 0; kOffset < mte2RealK; kOffset += kbL1Size, cvLoopIdx_++)`——在已搬入 UB 的 weight 上做反量化，以 `kbL1Size`（= `baseK * stepKb`）为步长写入 L1 的 P0/P1 双缓冲。

关键点：
1. **`cvLoopIdx_` 贯穿 AIV 与 AIC**：每写完一个 L1 weight 块（内层一步）就 `cvLoopIdx_++`，AIC 侧以同一计数器同步消费。`cvLoopIdx_ & 1` 选 P0/P1 槽。
2. **跨核同步门槛**：`cvLoopIdx_ > 1` 时才 `WaitAicToAiv()`——前两块是 prologue，AIC 还没消费完，无需等；从第三块起必须等 AIC 释放对应 L1 槽（`basic_block.h:160-161, 214-215`）。
3. **MTE2↔V 同步**：外层每步搬完调 `WaitVToMTE2()`/`SetVToMTE2()` 保证 UB 输入槽可覆盖；反量化输出侧由 `MTE3_V` 事件保证 UB 输出槽可复用。
4. **NdKn 路径差异**：两子核沿 K 切分（`kMte2BaseSize = kbL1Size/2`），子核 0 搬前半 K、子核 1 搬后半 K，无内层 N 循环（`basic_block.h:197-222`）。

### 8.3 AIC 三管道流水

AIC 侧由 `WeightQuantBatchMatmulV2CubeCompute`（`n_first/weight_quant_batch_matmul_v2_cube_compute.h`）驱动：

| 管道 | 职责 |
|---|---|
| **MTE2** | GM(x, bias)→L1；A 预加载 |
| **MTE1** | L1→L0A/L0B；L1 上 A 双缓冲（`al1DbNum_`） |
| **MMAD** | L0A(FP16) × L0B(FP16) → L0C(FP32) |
| **FIXP** | L0C(FP32) → GM(y FP16/BF16)，可选输出量化 INT8 |

### 8.4 跨核 ping-pong 同步

AIV 与 AIC 通过 `CrossCoreSetFlag` / `CrossCoreWaitFlag`（`tool_arch35.h:26-27`）同步 L1 上的 weight 双缓冲（`n_first/weight_quant_batch_matmul_v2_basic_block.h:287-328`）：

| 方向 | flag | Set 侧 / Pipe | Wait 侧 / Pipe | 含义 |
|---|---|---|---|---|
| AIV→AIC | `SYNC_AIC_AIV_FLAG=9` | AIV / `PIPE_MTE3` | AIC / `PIPE_MTE1` | AIV 写完 L1 weight 块，AIC 可读 |
| AIC→AIV | `SYNC_AIV_AIC_FLAG=8` | AIC / `PIPE_MTE1` | AIV / `PIPE_MTE3` | AIC 消费完 L1 weight 块，AIV 可覆盖 |

> 910-55（1:1）下 AIC 的 Wait 额外多等一个 `flag + FLAG_ID_MAX`（`basic_block.h:300-301`），用于扩展 flag 通道。`FLAG_ID_MAX=16`（`tool_arch35.h:59`）。

`cvLoopIdx_` 是贯穿 AIV/AIC 的块计数器，`cvLoopIdx_ & 1` 选择 L1 的 P0/P1 双缓冲槽（`basic_block.h:164, 239`）。

### 8.5 ND 场景的双子核切分

标准 1:2 配比下，两个 AIV 子核协作生产一个 cube 所需的 weight。切分方式取决于 transB（`basic_block.h:112-223`）：

- **ND TransB=False（N-first NdKn）**（`ComputeBasicBlockAivNdKn` `:179-223`）：两子核**沿 K 切分**，每核搬 `kbL1Size/2`，搬运消费比 1:1。子核 0 搬前半 K，子核 1 搬后半 K（若尾块不足则子核 1 不搬）。
- **ND TransB=True / NZ（N-first NdNk/NzKn）**（`ComputeBasicBlockAivNdNkNzKn` `:121-169`）：两子核**沿 N 切分**，每核搬 `nL1Size/2`（NZ 按 `BLOCK_CUBE` 对齐）。
- 910-55（1:1）：单子核搬全部，`curVecCoreMte2RealN = nL1Size`（`:128-129`）。

### 8.6 L1 布局

L1（512KB，`L1_SIZE=512`，`tool_arch35.h:45`）按场景分配（`cube_compute.h:348-407`）：

```
有 bias:        WeightL1_P0(128KB) | Bias_P0(4KB) | AL1_P0(124KB) | AL1_P1(124KB) | Bias_P1(4KB) | WeightL1_P1(128KB)
无 bias:        WeightL1_P0(128KB) | AL1_P0(128KB) | AL1_P1(128KB) | WeightL1_P1(128KB)
INT8 输出:      额外预留 8KB quantScale（共 504KB）
```

A 矩阵的 L1 双缓冲数 `al1DbNum_` 由 `stepKa` vs `stepKb` 决定（`cube_compute.h:395-399`）：`stepKa > stepKb`（M 小 K 大，全载）走单 buffer，否则走双 buffer。

### 8.7 A 矩阵单 buffer 全载与 A0/A1 交错布局

当 `al1DbNum_ == SINGLE_BUFFER_NUM`（A 全载场景，M 小 K 大）时，A 矩阵在 L1 上不做传统 ping-pong，而是采用一种**单 buffer 内的 A0/A1 交错搬运**（`cube_compute.h:186-226` `CopyAGmToL1SingleBuffer`）：

- **触发条件**（`CheckMaxSpace` `:100-107`）：`kbL1Size > 0 && kSize % kbL1Size == 0 && !aTrans && maxSpace <= aF16L1DbOffset_`，即 K 恰好可整分且空间够。
- **布局**：L1 的 A 区域被逻辑上分成前半（A0）与后半（A1）两半：
  ```
  L1A: |0|2|4|...      |1|3|5|...
       |A0: 偶数块      |A1: 奇数块
  ```
  一次 `Nd2Nz` 搬偶数块到 A0 区，紧接着搬奇数块到 A1 区（`nd2nzParams.srcNdMatrixStride = 2*dValue`，`:198, 205-207`）。
- **消费侧寻址**（`LaunchMatmul` `:118-138`）：单 buffer 时按 `block = kbOffset / kbL1Size`、`blockOffset = block / 2` 定位——偶数 block 从 A0 读、奇数 block 从 A1 读，实现**全载一次、分批消费**，避免 K 方向反复 MTE2 搬 A。
- **尾块回退**：`CheckMaxSpace` 返回 0 时退化为普通单次 `Nd2Nz`（`:208-225`）。

> 这是 N-first 路径在 M 小 K 大场景下的关键优化：A 全载一次后，cube 内 K 迭代全部命中 L1，MTE2 带宽全留给 weight 反量化产物。`ClearAFullLoadFlag()`（`:293-299`）在每个 N 块结束时插入一次 `MTE1_MTE2` Set/Wait，清除全载模式下遗留的同步标记。

---

## 9. 反量化微核概览

N-first 路径的反量化「cast + add + mul」三步以 `MicroAPI` 寄存器级指令实现，按 `(weight dtype, weight format, transB, antiQuantType)` 编译期特化。标准 VF 计算单元 `(vfNStandardLen, vfKStandardLen)` 由 `GetVfConfig()`（`basic_block_config.h:203-221`）决定：

| 场景 | vfNStandardLen | vfKStandardLen |
|---|---|---|
| ND + transB | 64 | 256 |
| ND + !transB | 256 | 64 |
| NZ + !transB（B16） | 64 | 256 |
| NZ + !transB（S8） | 64 | 512 |
| NZ + MX | 32*KBUnit/ubMte2InnerSize | ubMte2InnerSize |

三组微核（详见各专题文档）：

| 微核文件 | 覆盖场景 | 关键技巧 |
|---|---|---|
| `basic_block_vf_nd.h` | ND 格式 FP8/INT8(HIFLOAT8)/INT4 | FP8 奇偶位置拆分 + `Or` 合并；INT4 `DIST_UNPACK4_B8` 拆包；scale 用 `DIST_BRC_B16` 广播 |
| `basic_block_vf_nz.h` | NZ 格式 INT4 / S8S4 两步 cast | scale 用 `DIST_BLK`（16 元素广播到 128）；S8S4：S4→FP16→×scale→S8 两步 cast |
| `basic_block_vf_mx.h` | MX（FP4 + E8M0） | E8M0→BF16 位级转换：`Interleave`(零交错) + `ShiftRights`(右移 1 位对齐指数域) |
| `anti_quant_y_vf.h` | Y 输出反量化（VCV 专用） | INT32→FP32→×cScale→×kScale→[+bias]→FP16/BF16 |

> 各微核的深入分析见 [arch35 反量化详细介绍](arch35_antiquant.md)、[arch35 寄存器详细介绍](arch35_registers.md)。

---

## 10. VCV 变体：NZ + INT8 输出 + Y 反量化

VCV（`n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`）是 N-first 基础块的特化变体，用于 **NZ 格式 + INT8 输出**场景。其特殊之处在于 AIV **额外承担 Y 输出反量化**：

```
AIC: L0A(FP16) × L0B(INT8) ──MMAD──▶ L0C(INT32) ──GetTensorC──▶ AIV UB(ubOutputS32Buffer_)
AIV: Cast(INT32→FP32) → Mul(cScale) → Mul(kScale) → [Add(bias)] → Cast(FP32→FP16/BF16) → GM(y)
```

- AIC 的 MMAD 做 **INT8×FP16→INT32** 混合精度乘累加，L0C 存 INT32。
- AIV 把 L0C 的 INT32 经 `AntiQuantYB32` 微核（`anti_quant_y_vf.h:46-92`）反量化为 FP16/BF16：

$$
y_{fp16} = \text{cast\_to\_fp16}\Big( \text{cast\_to\_fp32}(y_{int32}) \times cScale \times kScale + bias \Big)
$$

  其中 `cScale`（perChannelScale，沿 N）+ `kScale`（perTokenScale，沿 M）。

- 跨核同步额外使用两个 flag：
  - `SYNC_AIV_MTE3_AIC_FIX_FLAG=4`：AIV MTE3→AIC FIXP（weight 反量化完成）
  - `SYNC_AIC_FIX_AIV_VF_FLAG=3`：AIC FIXP→AIV V（L0C 写完，可做 Y 反量化）

- AIV 两子核在 weight 反量化阶段**切 N**，在 Y 反量化阶段**切 M**（`vcv_basic_block.h:149-176`），实现负载均衡。

> 详见 [arch35 立方体核详细介绍](arch35_cube_core.md)、[arch35 反量化详细介绍](arch35_antiquant.md)。

---

## 11. TilingData 字段速查

N-first 路径使用 `WeightQuantBatchMatmulV2ASTilingDataParams`（`arch35_tiling_data.h:45-62`）：

| 字段 | 类型 | 含义 | 求解位置 |
|---|---|---|---|
| `cubeNumBlocksM` | uint32 | M 方向核数 | `ComputeCubeSplit()` |
| `cubeNumBlocksN` | uint32 | N 方向核数 | `ComputeCubeSplit()` |
| `hasBias` | uint32 | 是否有 bias | `DoOpTiling()` |
| `mainBlockL1Size` | uint32 | 主块 N 大小 | `ResplitTail()` / `ComputeBasicTiling()` |
| `mainBlockCount` | uint64 | 主块数量 | `ResplitTail()` / `ComputeBasicTiling()` |
| `firstTailBlockL1Size` | uint32 | 一级尾块 N 大小 | `ResplitTail()` |
| `firstTailBlockCount` | uint32 | 一级尾块数量 | `ResplitTail()` |
| `secondTailBlockL1Size` | uint32 | 二级尾块 N 大小（=一级+1） | `ResplitTail()` |
| `secondTailBlockCount` | uint32 | 二级尾块数量 | `ResplitTail()` |
| `weightL2Cacheable` | uint32 | weight L2 缓存开关 | `ComputeCubeSplit()` |
| `aPreloadSize` | uint32 | A 预加载元素数（0=不预加载） | `SetPreLoad()` |
| `groupSize` | uint64 | PerGroup 分组大小 | `DoOpTiling()` |
| `mSize`/`kSize`/`nSize` | uint64 | 原始 M/K/N | `DoOpTiling()` |
| `matmulTiling` | TCubeTiling | cube 内 tiling（baseM/N/K, step, singleCore*, iterateOrder=0） | `SetDefaultMatmulTiling()` / `OptimizeMatmulTiling()` |

### `TEMPLATE_CUSTOM`（MTE2 内轴 K 配置）

`weight_quant_batch_matmul_v2.cpp:74-82` 定义 7 种配置，对应 AIV UB 的 `(ubMte2InnerSize, ubMte2BufferNum)`：

| idx | 宏 | ubMte2InnerSize | ubMte2BufferNum |
|---|---|---|---|
| 0 | `MTE2_INNER_SIZE_512_BUF_NUM_2` | 512 | 2 |
| 1 | `MTE2_INNER_SIZE_512_BUF_NUM_4` | 512 | 4 |
| 2 | `MTE2_INNER_SIZE_1024_BUF_NUM_2` | 1024 | 2 |
| 3 | `MTE2_INNER_SIZE_256_BUF_NUM_4` | 256 | 4 |
| 4 | `MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT` | 512 | 2 |
| 5 | `MTE2_INNER_SIZE_256_BUF_NUM_2` | 256 | 2 |
| 6 | `MTE2_INNER_SIZE_1024_BUF_NUM_4` | 1024 | 4 |

由 `SetInnerSize()`（TailResplit）或 `ComputeBasicTiling()`（BasicBlock）选择，影响 AIV 反量化流水的深度与 UB 占用。

---

## 12. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `L1_SIZE` | 512 | `tool_arch35.h:45` | L1/TSCM 容量（KB） |
| `MX_GROUPSIZE` | 32 | `tool_arch35.h:48` | MX 分组大小 |
| `VEC_MAX_ELEM_B16` | 128 | `tool_arch35.h:49` | B16 寄存器元素数 |
| `C0_SIZE_B8` | 32 | `tool_arch35.h:51` | int8 立方体路径 C0 |
| `DOUBLE_BUFFER_NUM` | 2 | `tool_arch35.h:43` | 双缓冲数 |
| `QUADRUPLE_BUFFER_NUM` | 4 | `tool_arch35.h:42` | 四缓冲数 |
| `WEIGHT_F16_UB_NZ_STRIDE` | 65 | `basic_block_config.h:29` | NZ weight F16 UB 步长 |
| `SHIFT_FOR_BF16` | 1 | `basic_block_config.h:30` | E8M0→BF16 右移位数 |
| `SYNC_AIV_AIC_FLAG` | 8 | `tool_arch35.h:54` | AIV→AIC 通用 flag |
| `SYNC_AIC_AIV_FLAG` | 9 | `tool_arch35.h:55` | AIC→AIV 通用 flag |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | `tool_arch35.h:56` | AIC FIXP→AIV V（VCV Y 反量化） |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | `tool_arch35.h:57` | AIV MTE3→AIC FIXP（VCV weight） |
| `FLAG_ID_MAX` | 16 | `tool_arch35.h:59` | flag 通道扩展基数 |
| `M_MAX_SIZE` | 256 | `adaptive_split_tiling.cpp` | M 方向单核最大 |
| `K_L1_SIZE` | 256 | `adaptive_split_tiling.cpp` | K 方向 L1 单块 |

---

## 13. N-first 策略要点总结

1. **N-first = weight 优先生产 + N 轴优先切分**：AIV 先反量化 weight，cube 后消费；核间以 N 为主切分轴，N 轴做三级尾块重切分。
2. **`IsCapable()` 准入把关**：AS 求解器先校验 scale dtype / INT4-NZ-转置 / NZ c0 / PerGroup 迁移约束，通过后才进入 N-first tiling。
3. **两条子路径按性能分派**：高性能场景（transB+PerChannel / mxFp4-ND / W4·FP4-NZ）走 CMCT 库托管的 TailResplit，其余走自研 BasicBlock；910-55 永远走 BasicBlock。
4. **三级尾块重切分均衡负载**：主块 + 一级尾块（floor）+ 二级尾块（floor+1）让多核尾波不空转。
5. **`iterateOrder=0` + `weightL2Cacheable` 协同**：M 外 N 内让 weight 成为 L2 复用张量，配合 L2 缓存开关保证 MTE2 带宽。
6. **baseK 放大 + A 全载判定调优 cube 深度**：`OptimizeMatmulTiling` 在 L0A/L0B 容量约束下从 {256,128,64} 选最大 baseK；M 小 K 大时 A 全载走单 buffer 的 A0/A1 交错布局，MTE2 带宽全留给 weight。
7. **AIV 三管道 + AIC 三/四管道 + 跨核 ping-pong**：UB 多缓冲（2/4）+ L1 双缓冲 + `CrossCoreSetFlag/WaitFlag` 实现延迟掩盖；AIV 两级 K 循环（MTE2 粒度外层 + L1 粒度内层）驱动反量化生产。
8. **编译期特化微核**：反量化三步按 dtype/format/transB/quantType 编译期分派，零运行期开销，覆盖 INT8/INT4/FP8/FP4 × ND/NZ × PerTensor/PerChannel/PerGroup/MX 全场景。
9. **VCV 变体扩展 Y 反量化**：NZ + INT8 输出场景下 AIV 额外做 INT32→FP16 的 Y 反量化，AIV 切 N 做 weight、切 M 做 Y 实现负载均衡。

---

## 14. 相关文档

- [arch35 平台总览](arch35_overview.md)
- [arch35 N-first BasicBlock 基础块路径](arch35_basic_block.md)
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 双缓冲（Double Buffer）详细介绍](arch35_double_buffer.md)
- [arch35 跨核同步详细介绍](arch35_cross_core_sync.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)
- [arch35 BasicBlock 形状表与带宽建模](arch35_basic_block_table.md)
