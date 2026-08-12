# WeightQuantBatchMatmulV2 ASW Kernel CMCT 化改造设计方案

> 改造对象：`matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`
> 目标：参照 `MatmulV3Advanced::MatMulActKernel`（`matmul/mat_mul_v3/op_kernel/arch35/mat_mul_pingpong_basic_cmct.h`）的 cmct 模板装配方式重写 ASW kernel。
> 约束：**不修改 cmct 公共组件**（含 `BlockMmadA8W8FixpipeQuant`），新建独立的 block 实现。

## 1. 背景与现状

### 1.1 现状结构

当前 ASW kernel 由三个自研组件组成：

| 组件 | 文件 | 职责 |
| --- | --- | --- |
| `WeightQuantBatchMatmulV2ASWKernel` | `weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | 入口：4 维 batch 广播循环、驱动逐 tile 计算 |
| `WeightQuantBmmAswBlock` | `weight_quant_batch_matmul_v2_asw_block.h` | 滑窗调度：4 行窗口蛇形遍历、末轮尾块按 `mTailTile×nTailTile` 多核再切分、GM 偏移计算 |
| `WeightQuantBatchMatmulV2CustomMmad` | `weight_quant_batch_matmul_v2_asw_custom_mmad_nodb.h` | 手写指令数据流：Nd2Nz→LoadData2D→Mmad(int32 L0C)→Fixpipe 随路反量化，单 buffer + 手工硬事件同步 |

功能边界：A=fp16 × W=int8（也覆盖 bf16/int4 等组合），per-tensor / per-channel 反量化（fixpipe 随路），可选 bias（支持 batch 维），4 维 batch 广播。

### 1.2 痛点

- 调度（asw_block）与计算（custom_mmad）均为算子私有实现，与 `batch_mat_mul_v3`、`quant_batch_matmul_v3` 的同类逻辑重复，维护多份；
- 手写单 buffer 无流水覆盖，无法享受 cmct 公共组件的 L1 多 buffer / L0C 乒乓等优化；
- 新增数据类型/融合场景需改私有 mmad，成本高。

## 2. cmct 可复用资产盘点

先例是 `quant_batch_matmul_v3`（a8w8）的 `QbmmCubeBasicApiKernel`（`matmul/quant_batch_matmul_v3/op_kernel/arch35/qbmm_cube_basic_api_cmct.h`），组装方式与 `MatMulActKernel` 完全一致。本次改造复用其 kernel 层与调度层，**计算层新建**：

| 层 | 组件 | 位置 | 处置 |
| --- | --- | --- | --- |
| Kernel 层 | `Kernel::QuantMmBatchCube` | `matmul/common/cmct/kernel/kernel_qbmm_cube.h` | **直接复用**：已实现 4 维 batch 广播（与 `ComputeBmmOptiLoop` 逐行对应）、batch 内 tile 循环、`biasThreeDim`、per-tensor 标量 / per-channel 向量 scale 分流 |
| 调度层 | `QuantBatchMatmulV3Scheduler` | `matmul/common/cmct/block/block_scheduler_qbmm.h` | **直接复用**：ASW 滑窗遍历 + 末轮尾块 `UpdateTailTile(mTailTile, nTailTile)` 再切分，语义对应 `WeightQuantBmmAswBlock` |
| 策略 | `MatmulWithScale<Shape<_0,_0,_0,_0>, FULL_LOAD_MODE>` | `matmul/common/cmct/policy/dispatch_policy.h:88` | **直接复用** |
| 计算层 | `Block::BlockMmadA8W8FixpipeQuant` | `matmul/common/cmct/block/block_mmad_a8w8_fixpipe_quant.h` | **不修改、作蓝本**：新建 A16W8 专用 block（见 §4） |

另外，本算子目录已有 cmct 使用先例 `cmct_convertor.h`（prologue 路线 `KernelMatmulAPrefetchBAntiquant`，AIV 反量化后再 mmad），说明算子接入 cmct 的 include 路径与命名约定已就绪。本次走的是另一条 **fixpipe 随路反量化路线**（cube-only，不经 UB），与 prologue 路线互补。

### 为什么不能用 a8w8 block（必须新建的原因）

1. `C0_SIZE` 只有一个（`block_mmad_a8w8_fixpipe_quant.h:708`，取 `AuxGetC0Size<AType>()`），A/B 共用——a8w8 时同为 32 没问题，A16W8 时 A(fp16)=16、W(int8)=32，L1 对齐与 L0 加载步长全部要分开；
2. L0C 类型推导 `GetMmDstType<AType>` 对 A=half 会得 float，而 A16W8 累加必须是 int32（fixpipe DEQF16/VDEQF16 的前提）；
3. int8 B 非转置（KN）时 LoadData 的 `kStep` 需要"除 8 再对齐 2"的特殊处理（现手写版 `weight_quant_batch_matmul_v2_asw_custom_mmad_nodb.h:309`）；
4. ASW tiling 只产生非全载场景，a8w8 block 的 A/B 全载分支对新场景是死代码。

在 a8w8 block 上用 `if constexpr` 硬塞这些差异会显著增加其复杂度并带来 a8w8 回归风险，因此按用户决策新建独立 block。

## 3. 总体方案

### 3.1 目标架构

```
weight_quant_batch_matmul_v2.cpp (arch35 入口, tiling key 分派)
    └── WeightQuantBmmV2AswCmctKernel<...>()        【新增，装配层，对标 MatMulActKernel】
        └── Kernel::QuantMmBatchCube                【复用 cmct，不动】
            ├── QuantBatchMatmulV3Scheduler         【复用 cmct，不动】
            └── Block::BlockMmadA16W8FixpipeQuant   【新建，本方案核心】
```

新 block 放在算子目录 `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/` 下（参照 `mat_mul_v3` 把 `block_scheduler_aswt.h` 放在算子目录的先例），命名空间沿用 `WeightQuantBatchMatmulV2::Arch35`。这样本次改造**零改动 cmct 公共代码**，`quant_batch_matmul_v3` 等存量算子完全不受影响；待稳定后可再评估是否上移到 `matmul/common/cmct/block/` 供其他 weight-quant 类算子复用。

### 3.2 装配层伪代码

与 `QbmmCubeBasicApiKernel` / `MatMulActKernel` 同构：

```cpp
// weight_quant_batch_matmul_v2_asw_cmct.h
template <class A_TYPE, class B_TYPE, class SCALE_TYPE, class C_TYPE, class BIAS_TYPE,
          class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void WeightQuantBmmV2AswCmctKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale,
                                                     GM_ADDR bias, GM_ADDR y, const void* tilingData)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    using BlockEpilogue  = Cmct::Gemm::Block::BlockEpilogueEmpty;
    using ProblemShape   = Cmct::Gemm::MatmulShape;
    using BlockScheduler = Cmct::Gemm::QuantBatchMatmulV3Scheduler<FULL_LOAD_MODE>;
    using DispatchPolicy = Cmct::Gemm::MatmulWithScale<AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE>;
    using BlockMmad      = BlockMmadA16W8FixpipeQuant<DispatchPolicy, L1TileShape, L0TileShape,
                                  A_TYPE, aLayout, B_TYPE, bLayout, C_TYPE, cLayout, BIAS_TYPE, cLayout, SCALE_TYPE>;
    using MatmulKernel   = Cmct::Gemm::Kernel::QuantMmBatchCube<ProblemShape, BlockMmad, BlockEpilogue,
                                                                BlockScheduler, false>;
    // 从 WeightQuantBatchMatmulV2ASWTilingDataParams 映射 QBMMTiling + Params（见 §5.2）
    ...
    MatmulKernel mm;
    mm(params);
}
```

## 4. 新 block 详细设计：`BlockMmadA16W8FixpipeQuant`

新文件：`matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/block_mmad_a16w8_fixpipe_quant.h`。
整体骨架以 `block_mmad_a8w8_fixpipe_quant.h`（732 行）为蓝本，**对外接口保持与 `QuantMmBatchCube` 的调用契约完全一致**，内部按 A16W8 重写。

### 4.1 模板签名与约束

```cpp
template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class LayoutA_,
          class BType_, class LayoutB_, class CType_, class LayoutC_, class BiasType_, class LayoutBias_,
          class ScaleType_, class Enable = void>
class BlockMmadA16W8FixpipeQuant;  // 主模板 static_assert

// 偏特化：仅接受 MatmulWithScale 系 policy
template <...>
class BlockMmadA16W8FixpipeQuant<..., AscendC::Std::enable_if_t<
    AscendC::Std::is_base_of_v<Cmct::Gemm::MatmulWithScale<>, DispatchPolicy_> || ...>> { ... };
```

约束与 a8w8 block 相同（`MatmulWithScale<>` / `<..., A_FULL_LOAD_MODE>` / `<..., B_FULL_LOAD_MODE>`），但**本期只实现 `FULL_LOAD_MODE = 0`**（ASW tiling 不产生全载场景）；全载分支留 `static_assert` 占位，后续按需补。

### 4.2 类型与常量（与 a8w8 的关键差异）

```cpp
static constexpr bool transA = TagToTrans<LayoutA>::value;
static constexpr bool transB = TagToTrans<LayoutB>::value;
constexpr static int32_t C0_SIZE_A  = AscendC::AuxGetC0Size<AType>();   // fp16 → 16
constexpr static int32_t C0_SIZE_W  = AscendC::AuxGetC0Size<BType>();   // int8 → 32
constexpr static int32_t BIAS_C0    = AscendC::AuxGetC0Size<BiasType>();
using L0CType = int32_t;            // A16W8 累加固定 int32，不用 GetMmDstType<AType>
constexpr static uint64_t HALF_L0A_SIZE = L0A_SIZE / DOUBLE_BUFFER_COUNT / sizeof(AType);
constexpr static uint64_t HALF_L0B_SIZE = L0B_SIZE / DOUBLE_BUFFER_COUNT / sizeof(BType);
constexpr static uint64_t HALF_L0C_SIZE = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT / sizeof(L0CType);
```

### 4.3 对外接口（对齐 `QuantMmBatchCube` 的调用点）

`QuantMmBatchCube` 对 block 的调用只有两处（`kernel_qbmm_cube.h:151`、:312-321），新 block 严格对齐：

```cpp
__aicore__ inline void Init(const TupleShape& problemShape, const BlockShape& l0TileShape,
                            const uint64_t& kAL1, const uint64_t& kBL1, const uint64_t& l1BufferNum,
                            QuantBatchMatmul::QuantMode quantMode, bool isBias, bool dbL0C);

// per-channel: T = GlobalTensor<uint64_t>；per-tensor: T = uint64_t
template <typename T>
__aicore__ inline void operator()(AscendC::GlobalTensor<AType> aGlobal, AscendC::GlobalTensor<BType> bGlobal,
                                  T scaleGlobal, AscendC::GlobalTensor<BiasType> biasGlobal,
                                  AscendC::GlobalTensor<CType> cGlobal, BlockShape singleShape);
```

`operator()` 内部流程（对照 a8w8 block :164-213）：
per-channel 先 `CopyX2ScaleInL1`（scale L1 双 buffer）→ 有 bias 则 `CopyBiasInL1` → K 方向迭代（见 4.5）→ 按 T 类型分流 `CopyFixpipeScalar` / `CopyFixpipeTensor` → 维护 L0C 乒乓与 scale/bias buffer 轮转计数。

### 4.4 L1 布局

非全载、L1 双 buffer，布局沿用 a8w8 block 的 `InitNormal` 双 buffer 分支（:266-298）：

```
buffer0: A0 | B0 | Scale0 | bias0
buffer1: A1 | B1 | Scale1 | bias1     （以 TOTAL_L1_SIZE/2 为界）
```

- `aL1OneBuffer_ = baseM_ * kL1_`，`bL1OneBuffer_ = baseN_ * kL1_`；
- per-channel 时 `x2ScaleL1OneBuffer_ = baseN_ * sizeof(uint64_t)`；有 bias 时 `biasL1OneBuffer_ = baseN_ * sizeof(BiasType)`；
- **K 方向策略简化**：只保留 `kL1_ = min(kAL1, kBL1)` 统一进度（与现手写版 `kL1_ = min(stepKa, stepKb) * baseK_` 语义一致），不实现 a8w8 block 的 `kAL1 != kBL1` 双循环三分支（`IterateAL1BL1`/`IterateBL1AL1`）——ASW tiling 下 `stepKa`/`stepKb` 互为整数倍，取 min 等价且代码量减半。host tiling 侧保证传入的 kAL1/kBL1 满足该约束。

### 4.5 K 迭代与 L0 加载

单重 K 循环（对应 a8w8 block 的 `IterateABL1` + `Iterate`）：

```
for kL1Iter:
    WaitFlag MTE1_MTE2(l1BufId)
    CopyAInL1 (Nd2Nz, GM→L1)          // A 侧，C0_SIZE_A
    CopyBInL1 (Nd2Nz, GM→L1)          // B 侧，C0_SIZE_W
    SetFlag/WaitFlag MTE2_MTE1(l1BufId)
    for kL0Iter (baseK_ 步进):
        WaitFlag M_MTE1(l0PingPong & 1)
        CopyInL0A / CopyInL0B (LoadData2DV2, L1→L0)
        首轮带 bias: CopyBiasInBT (L1→BT)
        SetFlag/WaitFlag MTE1_M
        Mmad(cmatrixInitVal = 首块且无bias; unitFlag 收尾块置 FINAL_ACCUMULATION)
        SetFlag M_MTE1; l0PingPong_++
    SetFlag MTE1_MTE2(l1BufId)
```

- `CopyInL0A`：A 侧全部用 `C0_SIZE_A` 计算 `kStartPosition/kStep`（对照 a8w8 block :387-427）；
- `CopyInL0B`：B 侧用 `C0_SIZE_W`；**int8 非转置（KN）分支**移植现手写版的对齐处理（`kStep = CeilDiv(curK0, C0_SIZE_W)` 后除 8 对齐 2，`..._asw_custom_mmad_nodb.h:309-311`）。a8w8 block 里 `!transB` 的 `B8_MIN_STEP` 多次 LoadData 路径（:458-468）按同样思路保留——该路径本来就是为 8bit 非转置写的，可直接搬；
- L0 乒乓：`l0Offset = HALF_L0{A,B}_SIZE * (l0PingPong_ & 1)`，A/B 各自的半区大小按各自 dtype 算（a8w8 block 共用一个 `HALF_L0_SIZE` 也是因为 A/B 同 dtype）。

### 4.6 Fixpipe 随路反量化

两个函数照 a8w8 block :549-622 精简（L0CType 固定 int32，删掉 F32 累加分支）：

| CType | per-tensor（`CopyFixpipeScalar`，带 `deqScalar`） | per-channel（`CopyFixpipeTensor`，带 scale L1 tensor） |
| --- | --- | --- |
| half | `DEQF16` | `VDEQF16` |
| bfloat16_t | `QS322BF16_PRE` | `VQS322BF16_PRE` |
| int8_t（再量化输出） | `REQ8` | `VREQ8` |

`dstStride = n_`、`srcStride = Align(m, 16)`、`unitFlag = FINAL_ACCUMULATION` 与 a8w8 block 一致；构造/析构中 `SetMMLayoutTransform(true/false)` 同样保留。

### 4.7 同步模型

沿用 a8w8 block 的硬事件分配（比现手写单 buffer 版多 L1 双 buffer / L0 乒乓 / L0C 乒乓，性能更好）：

| 资源 | 事件 | flag id |
| --- | --- | --- |
| L1 A/B buffer ×2 | MTE1_MTE2 / MTE2_MTE1 | 0, 1（= `INPUT_BUFFER_FLAG_0/1`） |
| bias L1 ×2 | MTE1_MTE2 / MTE2_MTE1 | 4, 5 |
| scale L1 ×2 | FIX_MTE2 / MTE2_FIX | 0, 1 |
| L0 ×2 | M_MTE1 / MTE1_M | 0, 1 |
| L0C ×2 | FIX_M（由 unitFlag/fixpipe 驱动） | — |

构造函数预设"资源空闲"flag、析构函数全部 WaitFlag 收尾，与 a8w8 block :109-133 相同。

### 4.8 相对现手写版（custom_mmad_nodb）的能力变化

| 项 | 现手写版 | 新 block |
| --- | --- | --- |
| L1 buffer | 单 buffer | 双 buffer 乒乓 |
| L0 / L0C | 单 buffer | 双 buffer 乒乓（`dbL0C` 控制） |
| scale L1 | 单 buffer | 双 buffer |
| 同步 | 手工 flag，串行度较高 | 同机制但覆盖度更高 |
| K 进度 | `min(stepKa,stepKb)*baseK` | 同（kL1 = min(kAL1,kBL1)） |

## 5. 集成设计

### 5.1 Kernel/调度层复用核对

| 现 ASW kernel 能力 | `QuantMmBatchCube` 对应物 |
| --- | --- |
| `ComputeBasicOptiLoop`（batch=1） | `ProcessSingleBatch` |
| `ComputeBmmOptiLoop`（4 维 batch 广播） | `ProcessWithBatch`（kernel_qbmm_cube.h:215-271） |
| 末轮尾块多核再切分 | `bs.UpdateTailTile(mTailTile, nTailTile)`（:281-286） |
| bias 带 batch（`biasWithBatch`） | `biasThreeDim`（:306-308） |
| per-tensor 标量 scale | `scaleScalar_` 路径（Init :194-211） |
| per-channel 向量 scale | `x2ScaleGlobal_` 路径（:310-316） |

### 5.2 Tiling 字段映射

装配层把 `wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams` 映射为 `QuantMmBatchCube::Params`：

| `QBMMTiling` 字段 | 来源 | 备注 |
| --- | --- | --- |
| batchA1..A4 / B1..B4 / C1..C4 | `tiling_->params.batch*` | 直接对应 |
| biasThreeDim | `tiling_->params.biasWithBatch` | |
| x1QuantMode | 固定 PERTENSOR（A 不量化） | |
| x2QuantMode | 模板 `antiQuantType`：PER_TENSOR / PER_CHANNEL | |
| kAL1 / kBL1 | `matmulTiling.stepKa * baseK` / `stepKb * baseK` | |
| nBufferNum | matmulTiling 的 L1 buffer 配置 | 确认字段名，缺失则 host 补 |
| baseM/baseN/baseK | `matmulTiling.baseM/baseN/baseK` | |
| isBias | `matmulTiling.isBias` | |
| dbL0C | matmulTiling 的 L0C db 配置 | 确认字段名，缺失则 host 补 |
| schParams（mTailTile/nTailTile/尾块 splitCnt/tailMain） | `tiling_->mTailTile/nTailTile` 等 | 组包方式参照 `QbmmCubeBasicApiKernel` :88-90 |

### 5.3 scale 数据契约（重点验证项）

- per-tensor：现手写版读 antiquantScale 首 8 字节为 uint64 `deqScalar`（`kernel_util.h:53`）；`QuantMmBatchCube::Init` 的 pertensor 分支对 float 取高 19 位（`DEQ_SCALE_MUL`）。两种入口位格式必须一致，用同一用例双跑比对；
- per-channel：现手写版把 antiquantScale GM 直接 reinterpret 为 uint64 数组（`kernel_util.h:55`），说明该路径 GM 上已是 fixpipe 要求的 uint64 打包格式，新 block 同样消费 uint64 向量即可。**实施前用一条 per-channel 用例确认 GM 上 scale 的实际 dtype**，若是 fp32/fp16 原始值则需 host 侧先转换。

### 5.4 功能约束（保持不变）

- `hasAntiQuantOffset = true` 不进本分支（fixpipe 随路无法表达 offset，维持走 reg_base 向量反量化路径）；
- y 再量化 int8 由 `quantPre = REQ8/VREQ8` 覆盖，核对 `quantType` 模板参数到 CType 的映射；
- 5102 定点场景的 `fixShiftVal`（现手写版 `FIX_SHIFT_VAL_LEN_A16W16 - shiftValue_`）：新 block 在 `__NPU_ARCH__ == 5102` 下补齐等价逻辑（bias 拷贝与 fixpipe 两处，参照 `block_mmad_pingpong_without_que.h:477`）；
- L2 cache hint：装配层在构造 GlobalTensor 后按 `tiling_->l2CacheDisable` 设置（仅 5102 生效的逻辑原样保留）。

### 5.5 入口接入与灰度

`weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` 的 ASW 分派分支改调 `WeightQuantBmmV2AswCmctKernel`。建议先加编译期/tiling key 开关**新旧双跑**，精度与性能对比通过后，再删除 `..._asw_block.h`、`..._asw_custom_mmad(_nodb).h` 及旧 kernel 类。

## 6. 改动文件清单

| 动作 | 文件 |
| --- | --- |
| 新增 | `.../arch35/block_mmad_a16w8_fixpipe_quant.h`（新 block，本方案核心） |
| 新增 | `.../arch35/weight_quant_batch_matmul_v2_asw_cmct.h`（装配层） |
| 修改 | `.../arch35/weight_quant_batch_matmul_v2.cpp`（分派切换 + 双跑开关） |
| 修改（按需） | host tiling：补 `nBufferNum`/`dbL0C`/尾块字段 |
| 删除（验证后） | `..._asw_block.h`、`..._asw_custom_mmad.h`、`..._asw_custom_mmad_nodb.h`、`..._adaptive_sliding_window.h` 旧 kernel 类 |
| **不动** | `matmul/common/cmct/**` 全部公共文件 |

## 7. 功能一致性保障策略

改造的性质是"换实现不换语义"，一致性保障分四层：设计层等价论证、双跑 golden 对比、等价类测试矩阵、分层放行。

### 7.1 设计层等价性论证（事前）

每个替换组件都有明确的等价对应物，评审时逐条核对：

- **调度语义等价**：`QuantMmBatchCube` 的 `ProcessWithBatch` / `ProcessSingleBatch` 与现 `ComputeBmmOptiLoop` / `ComputeBasicOptiLoop` 逐行对应（batch 倍数折算、round 分摊、末轮尾块 `mTailTile×nTailTile` 再切分）。tile 之间无数据依赖、各自独立写出，遍历顺序差异只影响性能、不影响结果；
- **计算语义等价**：新旧都是 `Nd2Nz → LoadData2D → Mmad(int32 L0C) → Fixpipe` 同一条数据流；K 累加顺序一致（`kL1 = min(kAL1, kBL1)` 统一进度）；`cmatrixInitVal` / bias 只在首个 K 块初始化的时机一致；fixpipe `quantPre` 映射表两边逐项对齐（§4.6）；
- **数据契约等价**：scale 的 uint64 位格式（§5.3）、per-tensor 高 19 位截断、5102 的 `fixShiftVal`（§5.4）——三个已知易错点，各有专项用例。

### 7.2 新旧双跑 golden 对比（事中核心手段）

入口分派处加开关（编译期宏或独立 tiling key），新旧 kernel 并存（§5.5）：

- **kernel UT 层 golden 对比**：UT 直接喂 tiling 数据（`tests/ut/op_kernel/weight_quant_batch_matmul_v2_tiling_def.h`），**同一份 tiling、同一份输入，分别跑新旧 kernel，逐元素比输出**。这是最强的等价证据——tiling 相同意味着调度参数（baseM/baseN/kL1/尾块切分）完全一致，输出若有差异只能来自 kernel 实现本身，定位直接；
- **判定标准分级**：fp16/bf16 输出用相对误差 / ulp 阈值（1-2 ulp）；int8 再量化输出要求 **bit 级一致**（REQ8 路径中间全是定点运算，理应完全相等，不等即 bug）。

### 7.3 等价类测试矩阵

双跑覆盖的是分支等价类，而非随机 shape：

| 维度 | 取值 | 针对的风险点 |
| --- | --- | --- |
| antiquantType | per-tensor / per-channel | scale 标量/向量两条路径、uint64 位格式 |
| bias | 无 / 2D / 带 batch | `biasThreeDim` 映射、BT 加载时机 |
| batch | 1 / 4 维广播 | batch 偏移折算、尾轮跨 batch |
| 尾块 | M 尾 / N 尾 / M+N 尾 / K 尾 / `mTailTile·nTailTile>1` | 尾块再切分、L0/Fixpipe 边界 |
| trans | aTrans × bTrans 四种组合 | int8 B 非转置 LoadData 对齐（新高风险点） |
| 输出 dtype | fp16 / bf16 / int8 | `quantPre` 映射 |
| 规模 | m=1 / m=16 / m≥256，n/k 对齐与非对齐 | GEMV-like 边界、L1 双 buffer 覆盖 |

### 7.3.1 现有用例覆盖盘点（2026-08 实查结论）

对现有测试资产实查后，**缺口比预期大，需要新增用例**：

1. **kernel UT 完全没有覆盖 ASW 路径**（最关键）：`tests/ut/op_kernel/test_weight_quant_batch_matmul_v2.cpp` 仅有 2 个 TEST_F，一个在跑的是 msd_group 路径（tiling key 指向 MSD 模板），另一个被注释；ASW 分支没有 kernel 级 UT。§7.2 的"同 tiling 双跑比输出"依赖 kernel UT 做载体，该载体需先建；
2. **ST 用例全是 2D、无 batch 覆盖**：`tests/st/arch35/` 三个 CSV（约 40 条：F16S8/F16S4/F16F8、transpose 两种、per-channel、per-group、非对齐、大 m>65535、bias）输入 shape 全为 2D。4 维 batch 广播 + `biasThreeDim` 的行为一致性现有用例验证不到；
3. **没有 int8 输出用例**：ST 输出全为 fp16/bf16，REQ8/VREQ8 再量化路径无覆盖，"bit 级一致"判定无处执行；
4. **需确认现有 ST 是否命中 ASW 分支**：端到端用例的 kernel 选择由 tiling 决定，实施时需先核对这些用例是否命中 ASW 模板；不命中则对本改造无回归价值，新增用例要按 ASW 的 tiling 命中条件构造 shape。

### 7.3.2 新增用例清单

kernel UT（新建 ASW 专属 TEST_F，tiling 由 `gen_tiling.py` 生成 ASW tiling，双跑开关下新旧各跑一次比对）：

| 用例 | shape 示例 | 覆盖点 |
| --- | --- | --- |
| per-tensor 基线 | m=128, n=256, k=512, scale=(1,) | 标量 scale、高 19 位截断 |
| per-channel 基线 | m=128, n=256, k=512, scale=(n,) | 向量 scale、uint64 格式契约 |
| M/N/K 尾块 | m=100, n=200, k=300（均非 16 倍数） | L0 边界、fixpipe 尾块 |
| 尾块再切分 | totalCnt 不整除核数且 mTailTile·nTailTile>1 | 末轮多核分尾 |
| batch 广播 | batchC=(2,2,1,3)，batchA/B 为其约数 | 4 维 batch 偏移折算 |
| bias 带 batch | bias shape 含 batch 维 | biasThreeDim 映射 |
| bTrans=false | weight (k,n) | int8 KN 的 LoadData 对齐（新高风险点） |
| int8 输出 | y dtype=int8 | REQ8/VREQ8，**bit 级比对** |

ST 补充：batch>1 的 aclnn 用例 2-3 条、int8 输出 1-2 条，并核对命中 ASW 分支。

### 7.4 分层放行流程（事后兜底）

1. kernel UT 全绿（新旧 ulp / bit 对齐）；
2. host UT（若补了 tiling 字段，需同步补 tiling UT）；
3. `tests/st/arch35` 三个 CSV 端到端全绿；
4. 性能对比不劣化（新 block 有 L1/L0/L0C 乒乓，预期不劣于手写单 buffer 版）；
5. 默认切新路径 → 删除旧实现。

### 7.5 回归面与回退

- **零存量回归**：不改任何 cmct 公共文件，`quant_batch_matmul_v3`、`quant_batch_matmul_inplace_add` 等不受影响，回归范围天然收敛到本算子；
- **随时可回退**：双跑开关存在期间，线上可一键切回旧 kernel；删除旧实现是最后一步，且以全量 ST 通过为前提。

## 8. 实施步骤

1. 新建 `block_mmad_a16w8_fixpipe_quant.h`：按 §4 实现，先用 a8w8 block 骨架拷改，C0 拆分 + int8 对齐 + L0C int32 三处差异落到位；
2. 新建装配层 `weight_quant_batch_matmul_v2_asw_cmct.h`，完成 tiling 映射（§5.2）；
3. 入口加分派开关双跑，kernel UT 对齐旧路径输出；
4. host tiling 字段补齐（如需要）；
5. 性能对比 → 全量 ST → 默认切新路径 → 删除旧实现。
