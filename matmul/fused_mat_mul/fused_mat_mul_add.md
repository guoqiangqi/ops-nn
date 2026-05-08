# FusedMatMul 支持 matmul+add 融合全量模板设计方案

## 1 算子模板实现

### 1.1 概述

matmul+add融合算子计算公式：**Y = A × B + bias + x3**（其中x3为elementwise add输入）

使用基础API（Basic Level）编程方式实现，需要适配以下4个模板：

| 模板名称 | FULL_LOAD_MODE | L0C2OUT_MODEL | 核心类型 | 说明 |
|----------|---------------|---------------|---------|------|
| **ASWT基础模板（AL1全载）** | MAT_MUL_A_FULL_LOAD(1) | MAT_MUL_ON_THE_FLY(0) | MIX_AIC_1_2 | A矩阵L1全载，on-the-fly输出 |
| **ASWT基础模板（BL1全载）** | MAT_MUL_B_FULL_LOAD(2) | MAT_MUL_ON_THE_FLY(0) / MAT_MUL_1V2_ND_ALIG_FIXPIPE(2) | MIX_AIC_1_2 | B矩阵L1全载，支持fixpipe优化 |
| **fixpipe输出优化模板** | MAT_MUL_NO_FULL_LOAD(0) / MAT_MUL_B_FULL_LOAD(2) | MAT_MUL_1V2_ND_ALIG_FIXPIPE(2) | MIX_AIC_1_2 | fixpipe bound优化，CV流水覆盖 |
| **stream-K模板** | MAT_MUL_NO_FULL_LOAD(0) | MAT_MUL_ON_THE_FLY(0) / MAT_MUL_1V2_ND_ALIG_FIXPIPE(2) | MIX_AIC_1_2 | 负载均衡stream-K模式 |

### 1.2 matmul+add与matmul+relu的模板差异对比

| 差异维度 | matmul+relu | matmul+add |
|---------|------------|-----------|
| 核类型 | AIC_ONLY（relu在Cube单元内完成） | **MIX_AIC_1_2**（add需要Vector单元参与） |
| 额外输入 | 无（relu不需要x3） | **需要x3**（GM地址传递给epilogue） |
| Epilogue类型 | BlockEpilogueEmpty / BlockEpilogueFixpipe | **BlockEpilogueElementwise<FusionAdd>** |
| Fusion类型 | DefaultFusion（relu在MMAD内部的fixpipe配置enableRelu） | **FusionAdd<DTYPE_Y, DTYPE_Y>** |
| aivNum要求 | aicNum即可 | **aivNum == aicNum * 2** |
| DispatchPolicy | MatmulMultiBlockWithOutQue<..., FUSED_OP_TYPE> | MatmulMultiBlockWithOutQue<..., OP_TYPE_ADD> |
| streamK Epilogue | BlockEpilogueStreamK | **BlockEpilogueElementwise + streamK epilogue** |

### 1.3 各模板计算与搬运流水设计

#### 1.3.1 ASWT基础模板 - AL1全载 (matmul+add)

**流水设计**：
```
AICore(矩阵乘)  ──→  L0C结果  ──→  fixpipe/ON_THE_FLY搬出  ──→  GM(y中间结果)
                                                          ↑
A全载L1，无需重复搬运A的分块                                   |
                                                            |
VectorCore(elementwise add)  ←  从GM读y中间结果 + 读x3  ──→  y = y + x3  ──→ 写回GM
```

**核间流水**：AICore完成矩阵乘法后将结果写入GM（ON_THE_FLY直接写），VectorCore从GM读取并执行add。

**伪代码**：
```cpp
// fused_mat_mul.cpp kernel dispatch（3510基础API + AL1全载 + add）
// 对应 tilingKey: API_LEVEL=BASIC, MODEL=BASIC, FULL_LOAD=A_FULL_LOAD,
//                L0C2OUT=ON_THE_FLY, OPTYPE=ADD

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
          class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          uint64_t FULL_LOAD_MODE = MAT_MUL_A_FULL_LOAD, uint64_t FUSED_OP_TYPE = OP_TYPE_ADD>
__aicore__ inline void MatMulAddAL1FullLoadKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
    GM_ADDR yGM, GM_ADDR x3GM, const MatMulV3BasicTilingData& tilingData)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    using AType   = A_TYPE;
    using BType   = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;
    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;

    // AL1全载scheduler
    using BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>;

    // MMAD: A全载时L1只存放A的完整分块，B按K方向分块搬运
    using DispatchPolicy = MatmulMultiBlockWithOutQue<
        AscendC::Shape<_0, _0, _0, _0>, FULL_LOAD_MODE, FUSED_OP_TYPE>;
    using BlockMmad = Block::BlockMmadBuilder<
        AType, LayoutA, BType, LayoutB, OutType, LayoutC,
        BiasType, LayoutC, L1TileShape, L0TileShape,
        BlockScheduler, DispatchPolicy>;

    // add融合: 使用FusionAdd
    using FusionOp = Block::FusionAdd<OutType, OutType>;

    // Epilogue: elementwise add，x3作为额外输入
    using BlockEpilogue = Block::BlockEpilogueElementwise<
        L0TileShape, OutType, OutType, FusionOp>;

    using ProblemShape = MatmulShape;
    using MatmulKernel = Kernel::KernelMatmulMixWithoutQue<
        ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, 0}, // shape
        {aGM, bGM, yGM, biasGM},                       // gm addr
        {yGM, {x3GM}},                                  // epilogue + x3 addr
        {&tilingData}
    };
    MatmulKernel mm;
    mm(params);
}

// fused_mat_mul.cpp dispatch调用
// 在 OPTYPE == F_OPTYPE_ADD 分支中:
if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        // AL1全载: A_FULL_LOAD_MODE + OP_TYPE_ADD
        MatMulMixWithoutQueActKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
            A_FULL_LOAD_MODE, OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                } else {
        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
    }
}
```

#### 1.3.2 ASWT基础模板 - BL1全载 (matmul+add)

**流水设计**：
```
BL1全载 + ON_THE_FLY:
  AICore: B全载L1 → A按K方向分块 → L0C → ON_THE_FLY搬出到GM(y)
  VectorCore: y += x3 (elementwise add)

BL1全载 + FIXPIPE优化:
  AICore: B全载L1 → A按K方向分块 → L0C → FIXPIPE 1V2搬出 → GM(y)
  VectorCore: 在FIXPIPE流水内同时进行add操作（CV流水覆盖）
```

**伪代码**：
```cpp
// BL1全载 + ON_THE_FLY + add
if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        MatMulMixWithoutQueActKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
            B_FULL_LOAD_MODE, OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        // BL1全载 + FIXPIPE输出优化 + add
        // 注意：fixpipe场景下add在Vector侧通过fixpipe流水覆盖实现
        MatMulFixpipeOptiActKernel<
            DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
            B_FULL_LOAD_MODE, OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
    }
}
```

**关键区别**：BL1全载时B矩阵驻留L1不释放，A按K方向滚动搬运。对于add融合：
- ON_THE_FLY模式：L0C→UB→GM无fixpipe对齐，VectorCore在GM上完成add
- FIXPIPE模式：利用fixpipe的L0C→UB对齐搬运同时读入x3做add

#### 1.3.3 fixpipe输出优化模板 (matmul+add)

**适用场景**：当shape特征导致fixpipe bound（输出搬运瓶颈）时，通过fixpipe 1V2模式优化，同时覆盖CV add流水。

**流水设计**（MIX_AIC_1_2核）：
```
                    ┌─────────────────── AICore ───────────────────┐
                    │                                                │
Step1: MTE2(A→L1) ─→ MTE2(B→L1) ─→ MTE3(L1A→L0A) ─→ MMA(C=L0A×L0B) ─→ Fixpipe(L0C→UB→GM)
                    │               └ MTE3(L1B→L0B) ─┘                   │
                    │                                                       ↓
                    └──────────────────────────────────────→ GM(y_partial) ─┘
                                                                       │
                    ┌─────────────────── Vector ───────────────────┐     │
                    │                                             │     │
                    │  MTE2(y_partial←GM) + MTE2(x3←GM)          │←────┘
                    │          ↓                                  │
                    │  Add: UB = y_partial + x3                   │
                    │          ↓                                  │
                    │  MTE3(UB→GM, 最终y)                          │
                    └─────────────────────────────────────────────┘
```

**fixpipe 1V2含义**：1个AICore + 2个Vector核协同，AICore做matmul并fixpipe搬出，Vector做add融合。

**伪代码**：
```cpp
// fixpipe优化模板 + add
// FULL_LOAD=NO_FULL_LOAD 或 B_FULL_LOAD, L0C2OUT=FIXPIPE_1V2, OPTYPE=ADD
if constexpr (MODEL == MAT_MUL_BASIC) {
    if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD ||
                  FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
        if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            // ★ 核心调用: 使用MatMulMixWithoutQueActKernel, x3传入
            // FIXPIPE + ADD 模式
            //   DispatchPolicy: MatmulMultiBlockWithOutQue<..., FULL_LOAD, OP_TYPE_ADD>
            //   Epilogue: BlockEpilogueElementwise<FusionAdd>
            //   硬件资源: 1 AIC + 2 AIV = MIX_AIC_1_2
            MatMulMixWithoutQueActKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                FULL_LOAD, OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
        }
    }
}
```

#### 1.3.4 stream-K模板 (matmul+add)

**适用场景**：当MN方向分块无法填满多核时（小shape或非对齐shape），通过stream-K模式在K方向切分实现多核负载均衡。

**流水设计**：
```
stream-K模式：
  ┌────────────────────────────────────────────────────────────┐
  │ Core 0: 处理 K方向 [0, skSingleCoreK_0) 的完整MN分块      │
  │   → 部分结果写入workspace（partial sum）                    │
  │   → 最后一个K分块直接写GM（complete tile）                  │
  ├────────────────────────────────────────────────────────────┤
  │ Core 1: 处理 K方向 [skSingleCoreK_0, skSingleCoreK_0+1)   │
  │   → 同上                                                   │
  ├────────────────────────────────────────────────────────────┤
  │ ...                                                        │
  ├────────────────────────────────────────────────────────────┤
  │ DP阶段: 将workspace中的部分和累加到GM                       │
  │   → 累加完成后，VectorCore执行: y += x3                    │
  └────────────────────────────────────────────────────────────┘

详细流水：
  AICore阶段: A_mte2→B_mte2→L0A/B→MMA→fixpipe/streamK_epilogue(workspace或GM)
  DP(0~n-1)+SK+DP(n)模式:
    DP阶段: 部分和累加
    SK阶段: stream-K分块
    最后DP: 完成尾块
  Vector阶段(每个完整tile完成后): y_tile += x3_tile
```

**伪代码**：
```cpp
// stream-K + add 模板
// MODEL=STREAM_K, FULL_LOAD=NO_FULL_LOAD, L0C2OUT=ON_THE_FLY/FIXPIPE_1V2, OPTYPE=ADD

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
          class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          MatMulL0C2Out MATMUL_L0C2OUT, uint64_t FUSED_OP_TYPE = OP_TYPE_ADD>
__aicore__ inline void MatMulStreamKAddActKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
    GM_ADDR cGM, GM_ADDR x3GM, GM_ADDR workspaceGM,
    const MatMulV3BasicTilingData& tilingData)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    using OutType = C_TYPE;

    using BlockScheduler = BuiltInStreamKScheduler;

    // streamK MMAD
    using BlockMmad = Block::BlockMmadBuilder<
        A_TYPE, A_LAYOUT, B_TYPE, B_LAYOUT, OutType, C_LAYOUT,
        BIAS_TYPE, C_LAYOUT, L1TileShape, L0TileShape,
        BlockScheduler, MatmulMultiBlockWithStreamK<MATMUL_L0C2OUT, FUSED_OP_TYPE>>;

    // ★ streamK的Epilogue需要支持add融合的x3输入
    using BlockEpilogue = Block::BlockEpilogueStreamKAdd<
        float, OutType, MatmulMultiBlockWithStreamK<MATMUL_L0C2OUT, FUSED_OP_TYPE>>;

    using ProblemShape = MatmulShape;
    using MatmulKernel = Kernel::KernelMatmulStreamK<
        ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, 1},
        {aGM, bGM, cGM, biasGM, nullptr, workspaceGM},
        {cGM, workspaceGM, x3GM},   // ★ x3GM传入epilogue
        {&tilingData}
    };
        MatmulKernel mm;
    mm(params);
}

// fused_mat_mul.cpp dispatch调用
} else if constexpr (OPTYPE == F_OPTYPE_ADD) {
    // ...
    } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
        if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            MatMulStreamKAddActKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                MatMulL0C2Out::ON_THE_FLY, OP_TYPE_ADD>(
                x1GM, x2GM, biasGM, yGM, x3GM, workspaceGM, tilingData);
        } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            MatMulStreamKAddActKernel<
                DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_ADD>(
                x1GM, x2GM, biasGM, yGM, x3GM, workspaceGM, tilingData);
        }
    }
}
```

### 1.4 全量模板组合汇总（tilingkey.h新增模板选择）

需要在 `fused_mat_mul_tilingkey.h` 的3510部分新增以下 `ASCENDC_TPL_ARGS_SEL`（`__NPU_ARCH__ == 3510`）：

```cpp
// ========== 新增: matmul+add 全量模板 ==========

// 1. AL1全载 + ON_THE_FLY + add  (MIX_AIC_1_2)
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
    ASCENDC_TPL_UINT_SEL(API_LEVEL, ..., MAT_MUL_BASIC_LEVEL),
    ASCENDC_TPL_UINT_SEL(TRANS_MODEL, ..., F_NO_TRANS, F_A_TRANS, F_B_TRANS, F_AB_TRANS),
    ASCENDC_TPL_UINT_SEL(BATCH_ITER_MODEL, ..., MAT_MUL_FOR_BATCH),
    ASCENDC_TPL_UINT_SEL(MODEL, ..., MAT_MUL_BASIC),
    ASCENDC_TPL_UINT_SEL(FULL_LOAD, ..., MAT_MUL_A_FULL_LOAD),          // ★ 新增A全载
        ASCENDC_TPL_UINT_SEL(L0C2OUT_MODEL, ..., MAT_MUL_ON_THE_FLY),
    ASCENDC_TPL_UINT_SEL(OPTYPE, ..., F_OPTYPE_ADD)),

// 2. BL1全载 + ON_THE_FLY + add  (MIX_AIC_1_2)
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
    ...,
    ASCENDC_TPL_UINT_SEL(FULL_LOAD, ..., MAT_MUL_B_FULL_LOAD),          // ★ 新增B全载+OTF
    ASCENDC_TPL_UINT_SEL(L0C2OUT_MODEL, ..., MAT_MUL_ON_THE_FLY),
    ASCENDC_TPL_UINT_SEL(OPTYPE, ..., F_OPTYPE_ADD)),

// 3. BL1全载 + FIXPIPE_1V2 + add  (MIX_AIC_1_2)
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
    ...,
    ASCENDC_TPL_UINT_SEL(FULL_LOAD, ..., MAT_MUL_B_FULL_LOAD),          // ★ 新增B全载+fixp
    ASCENDC_TPL_UINT_SEL(L0C2OUT_MODEL, ..., MAT_MUL_1V2_ND_ALIG_FIXPIPE),
    ASCENDC_TPL_UINT_SEL(OPTYPE, ..., F_OPTYPE_ADD)),

// 4. NO_FULL_LOAD + FIXPIPE_1V2 + add  (MIX_AIC_1_2)
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
    ...,
    ASCENDC_TPL_UINT_SEL(FULL_LOAD, ..., MAT_MUL_NO_FULL_LOAD),
    ASCENDC_TPL_UINT_SEL(L0C2OUT_MODEL, ..., MAT_MUL_1V2_ND_ALIG_FIXPIPE),  // ★ 新增fixp+add
    ASCENDC_TPL_UINT_SEL(OPTYPE, ..., F_OPTYPE_ADD)),

// 5. stream-K + ON_THE_FLY + add  (MIX_AIC_1_2)
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
    ...,
    ASCENDC_TPL_UINT_SEL(MODEL, ..., MAT_MUL_STREAM_K),                 // ★ 新增streamK+add
    ASCENDC_TPL_UINT_SEL(FULL_LOAD, ..., MAT_MUL_NO_FULL_LOAD),
    ASCENDC_TPL_UINT_SEL(L0C2OUT_MODEL, ..., MAT_MUL_ON_THE_FLY),
    ASCENDC_TPL_UINT_SEL(OPTYPE, ..., F_OPTYPE_ADD)),

// 6. stream-K + FIXPIPE_1V2 + add  (MIX_AIC_1_2)
ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
    ...,
        ASCENDC_TPL_UINT_SEL(MODEL, ..., MAT_MUL_STREAM_K),
    ASCENDC_TPL_UINT_SEL(FULL_LOAD, ..., MAT_MUL_NO_FULL_LOAD),
    ASCENDC_TPL_UINT_SEL(L0C2OUT_MODEL, ..., MAT_MUL_1V2_ND_ALIG_FIXPIPE),
    ASCENDC_TPL_UINT_SEL(OPTYPE, ..., F_OPTYPE_ADD)),
```

---

## 2 算子 Tiling 实现

### 2.1 模板选择策略

tiling阶段需根据shape特征选择最优模板。选模板优先级（参照matmul+relu的 `FusedMatMulPrioritiesMap`）：

```
优先级顺序（DAV_3510平台）：
  1. BASIC_ASWT_INHERITED_FROM_MMV3  → 默认ASWT/全载/fixpipe模板
  2. BASIC_STREAM_K_INHERITED_FROM_MMV3 → stream-K模板
  3. ITER_BATCH_BASICAPI_INHERITED_FROM_BMMV3 → iterbatch模板(已有)
```

**模板选择条件**（在 `FusedMatMulAswBasicApiTiling::IsCapable()` 中）：

```cpp
bool FusedMatMulAswBasicApiTiling::IsCapable()
{
    // 1. 检查fused_op_type
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (opType != "add! && opType != "mul") {
        // relu/none等走原有逻辑
        return MatMulV3BasicAswtTiling::IsCapable();
    }

    // 2. add/mul 必须满足: aivNum == aicNum * 2
    if (compileInfo_.aivNum != (compileInfo_.aicNum * NUM_TWO)) {
        OP_LOGD(args_.opName, "add fusion requires aivNum == aicNum * 2");
        return false;
    }

    // 3. batch检查: 只支持2维
    if (!CheckBatch()) return false;

    // 4. 格式检查: 只支持ND
    if (args_.bFormat != ge::FORMAT_ND || args_.aFormat != ge::FORMAT_ND) {
        return false;
    }

    return true;
}
```

### 2.2 各模板的tiling切分计算

#### 2.2.1 ASWT基础模板（AL1/BL1全载）tiling计算

**当前实现**（`FusedMatMulAswBasicApiTiling::DoOpTiling()`，第87~110行）：
- add/mul的tiling已有对ON_THE_FLY路径的支持
- 需扩展以支持AL1全载、BL1全载、FIXPIPE路径

**AL1全载 tiling计算**：
```
输入: M, N, K, aicNum, l1Size
输出: usedCoreNum, baseM, baseN, baseK, stepKa, stepKb, depthA1, depthB1

AL1全载约束:
  1. A矩阵总大小 ≤ L1Size (A全载): K * M * dtypeSize ≤ l1Size
  2. A占L1后剩余空间给B分块: remainL1 = l1Size - K * M * dtypeSize
  3. B分块: stepKb * N * dtypeSize ≤ remainL1
  4. baseM, baseN 由MAC利用率决定（通常 baseM=128/256, baseN=256）
  5. baseK = K（A全载时K方向不分块）

计算公式:
  stepKa = K (A全载，整个K方向一次性载入L1)
  depthA1 = stepKa * DB_SIZE (double buffer深度)

  remainL1 = l1Size - biasSpace - K * M * dtypeSize
  stepKb = remainL1 / (baseN * dtypeSize)  // B在K方向分几块

  usedCoreNum = (M / baseM) * (N / baseN)  // MN方向的tile数
  usedCoreNum = min(usedCoreNum, aicNum)
```

**BL1全载 tiling计算**：
```
BL1全载约束:
  1. B矩阵总大小 ≤ L1Size (B全载): K * N * dtypeSize ≤ l1Size
  2. B占L1后剩余空间给A分块: remainL1 = l1Size - K * N * dtypeSize
  3. A分块: stepKa * M * dtypeSize ≤ remainL1

计算公式:
  stepKb = K (B全载)
  depthB1 = stepKb * DB_SIZE

  remainL1 = l1Size - biasSpace - K * N * dtypeSize
  stepKa = remainL1 / (baseM * dtypeSize)
```

**新增的DoOpTiling扩展**（`fused_matmul_asw_basic_tiling.cpp`）：

```cpp
ge::graphStatus FusedMatMulAswBasicApiTiling::DoOpTiling()
{
    auto attrs = context_->GetAttrs();
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);

    if (opType != "add! && opType != "mul") {
        // 原有none/relu/16cast32逻辑
        return MatMulV3BasicAswtTiling::DoOpTiling();
    }

    // ======== add/mul的tiling ========

    // step1: 执行基础ASW tiling计算baseM, baseN, baseK
    OP_TILING_CHECK(
        (MatMulV3AswTiling::DoOpTiling() != ge::GRAPH_SUCCESS),
        CUBE_INNER_ERR_REPORT(...), return ge::GRAPH_FAILED);

    // step2: 根据fullLoad_模式计算stepKa/stepKb
    if (fullLoad_ == MatMulV3FullLoad::A_FULL_LOAD) {
        // AL1全载: A整个K方向驻留L1
                runInfo_.stepKa = args_.k / runInfo_.baseK;  // stepKa=完整K分块数
        runInfo_.stepKb = 1;  // B每次取1个baseK块
        // 约束检查
        uint64_t aL1Size = args_.m * args_.k * args_.aDtypeSize;
        OP_TILING_CHECK(aL1Size > compileInfo_.l1Size, ...);
    } else if (fullLoad_ == MatMulV3FullLoad::B_FULL_LOAD) {
        // BL1全载: B整个K方向驻留L1
        runInfo_.stepKb = args_.k / runInfo_.baseK;
        runInfo_.stepKa = 1;
        uint64_t bL1Size = args_.n * args_.k * args_.bDtypeSize;
        OP_TILING_CHECK(bL1Size > compileInfo_.l1Size, ...);
    } else {
        // 非全载: 保持原逻辑
        uint64_t remainSizeForAL1BL1 =
            args_.hasBias ? (compileInfo_.l1Size - BIAS_TABLE_NUM * DATA_SIZE_FP32)
                         : compileInfo_.l1Size;
        runInfo_.stepKa = remainSizeForAL1BL1 / NUM_TWO
                         / ((runInfo_.baseM + runInfo_.baseN) * runInfo_.baseK)
                         / args_.aDtypeSize;
        runInfo_.stepKb = runInfo_.stepKa;
    }

    runInfo_.depthA1 = runInfo_.stepKa * DB_SIZE;
    runInfo_.depthB1 = runInfo_.stepKb * DB_SIZE;

    return ge::GRAPH_SUCCESS;
}
```

**GetTilingKey扩展**：
```cpp
uint64_t FusedMatMulAswBasicApiTiling::GetTilingKey() const
{
    MatMulV3TilingKey tilingKey;
    auto attrs = context_->GetAttrs();
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);

    // ★ 核心改动: 根据fullLoad_和l0C2Out_生成包含fullload/fixpipe信息的key
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetApiLevel(MatMulV3ApiLevel::BASIC_LEVEL)
        .SetFullLoad(fullLoad_)           // ★ 包含全载模式
        .SetModel(MatMulV3Model::BASIC)
        .SetL0C2Out(l0C2Out_)             // ★ 包含fixpipe信息
        .GetTilingKey();
}
```

#### 2.2.2 fixpipe输出优化模板 tiling计算

**适用条件判断**（在tiling strategy中）：
```
条件1: 输出搬运时间占总时间比例 > 阈值（fixpipe bound）
  heuristic: (M * N * dtypeSize) / (2 * M * K * dtypeSize) > fixpipe_ratio_threshold
  简化: N / (2 * K) > threshold  → 当N远大于K时为fixpipe bound

条件2: usedCoreNum <= aicNum（不需要stream-K）

条件3: aivNum == aicNum * 2（必须满足MIX_AIC_1_2硬件要求）
```

**fixpipe tiling切分**：
```
与基础ASWT tiling的区别:
  1. l0C2Out_ = MatMulV3L0C2Out::ND_FIXPIPE_1_2
  2. baseM/baseN选择更小（因为fixpipe需要在Vector侧额外处理add）
     - fixpipe优化场景通常选择: baseM=128, baseN=256（而非256/256）
  3. fixpipe模式下L0C→UB的对齐粒度为16bytes（FP16对齐要求）

  baseM候选值: [64, 128, 256]  → 选择使MAC利用率最大的值
  baseN候选值: [128, 256, 512] → 选择使fixpipe流水最充分的值
  baseK候选值: [64, 128, 256]
```

#### 2.2.3 stream-K模板 tiling计算

**适用条件**：
```
条件1: MN方向的tile数 < usedCoreNum（shape无法填满所有核）
  heuristic: (M * N) / (baseM * baseN) < aicNum
  即: M < baseM * sqrt(aicNum) 或 N < baseN * sqrt(aicNum)

条件2: fusedOpType支持stream-K
  当前 add 的 stream-K 需要新增支持
```

**stream-K tiling关键参数**：
```
输入: M, N, K, aicNum
输出: skSingleCoreK, mTailCnt, nTailCnt, usedCoreNum

计算:
  1. totalTiles = ceil(M/baseM) * ceil(N/baseN)  // MN方向总tile数
  2. if totalTiles >= aicNum:
       不走stream-K，走ASWT
  3. stream-K分配:
     // 将K方向切分为多个stream分配给各核
     streamKCoreNum = aicNum - totalTiles  // 剩余核用于stream-K
     skSingleCoreK = ceil(K / streamKCoreNum)  // 每个stream-K核处理的K长度
     // 对齐: skSingleCoreK 需要对齐到 baseK
     skSingleCoreK = align_up(skSingleCoreK, baseK)
  4. 尾块处理:
     mTailCnt = M % baseM (如果非0)
     nTailCnt = N % baseN
     mBaseTailSplitCnt, nBaseTailSplitCnt: 尾块合并策略
```

**add场景下stream-K的特殊处理**：
```
stream-K + add的核心挑战:
  stream-K会将计算分为"完整tile"和"部分tile"
  - 完整tile: 一个核完成了MN某位置的完整K累加，可直接写入GM
  - 部分tile: workspace暂存部分和，需DP阶段累加

  add融合时:
  - 完整tile写GM后: 可立即进行 y += x3
  - 部分tile: 先完成DP累加到GM，再统一进行 y += x3

  workspace需求:
    workspace_size = streamKCoreNum * sizeof(float) * tileM * tileN
    (存储各stream-K核的部分累加结果)
    ```

### 2.3 tiling模板选路流程图

```
FusedMatMulTilingFunc(context)
    │
    ├─ GetFusedOpType(attrs) → opType
    │
    ├─ GetShape(context) → m, n, k
    │
    ├─ IsCapable()?
    │   ├─ opType=="add" → aivNum == aicNum*2 ?  → YES → 进入模板选路
    │   │                                     → NO  → return false
    │   └─ 其他 → 原有逻辑
    │
    ├─ 模板选路 (DoOpTiling)
    │   │
    │   ├─ 条件1: M*N/baseM*baseN >= aicNum 且 非fixpipe-bound
    │   │   ├─ A矩阵可全载L1? (K*M*dtype ≤ l1Size)
    │   │   │   → FULL_LOAD=A_FULL_LOAD, L0C2OUT=ON_THE_FLY
    │   │   ├─ B矩阵可全载L1? (K*N*dtype ≤ l1Size)
    │   │   │   → FULL_LOAD=B_FULL_LOAD, L0C2OUT=ON_THE_FLY
    │   │   └─ 默认ASWT
    │   │       → FULL_LOAD=NO_FULL_LOAD, L0C2OUT=ON_THE_FLY
    │   │
    │   ├─ 条件2: fixpipe-bound (N/(2K) > threshold)
    │   │   → FULL_LOAD=NO/B_FULL_LOAD, L0C2OUT=FIXPIPE_1V2
    │   │
    │   └─ 条件3: MN方向tile数 < aicNum
    │       → MODEL=STREAM_K, FULL_LOAD=NO_FULL_LOAD
    │
    ├─ GetTilingKey() → 组装7维tilingKey
    │
    └─ SetTilingKey + SetBlockDim + SetWorkspace
```

### 2.4 tilingKey编码规则（7维）

tilingKey由7个维度编码组成（参照 `FusedMatmulTilingKey::GetTilingKey()`）：

```
tilingKey = f(API_LEVEL, TRANS_MODEL, BATCH_ITER_MODEL, MODEL, FULL_LOAD, L0C2OUT_MODEL, OPTYPE)

编码方式:
  API_LEVEL       : 4bit  (BASIC=1, HIGH=0)
  TRANS_MODEL     : 4bit  (NO_TRANS=0, A_TRANS=1, B_TRANS=2, AB_TRANS=3)
  BATCH_ITER_MODEL: 4bit  (FOR_BATCH=0, ITER_BATCH=1, FUSED_BATCH=4)
  MODEL           : 4bit  (BASIC=0, STREAM_K=1)
  FULL_LOAD       : 4bit  (NO=0, A=1, B=2, AB=3)
  L0C2OUT_MODEL   : 4bit  (OTF=0, FIXPIPE_1V1=1, FIXPIPE_1V2=2)
  OPTYPE          : 4bit  (NONE=0, ADD=1, MUL=2, GELU_ERF=3, GELU_TANH=4, RELU=5, 16CAST32=6)

示例:
  matmul+add + AL1全载 + ASWT:
    key = (BASIC, NOTRANS, FOR_BATCH, BASIC, A_FULL, OTF, ADD)
        = (1, 0, 0, 0, 1, 0, 1)
  matmul+add + stream-K + FIXPIPE:
    key = (BASIC, NOTRANS, FOR_BATCH, STREAM_K, NO_FULL, FIXPIPE_1V2, ADD)
        = (1, 0, 0, 1, 0, 2, 1)
        ```

---

## 3 适配文件清单与改动说明

### 3.1 kernel侧改动

| # | 文件路径 | 改动说明 |
|---|---------|---------|
| 1 | `op_kernel/arch35/fused_mat_mul_tilingkey.h` | 新增6组 `ASCENDC_TPL_ARGS_SEL`：AL1全载+OTF、BL1全载+OTF、BL1全载+FIXPIPE、NO_FULL+FIXPIPE、streamK+OTF、streamK+FIXPIPE，均为 `F_OPTYPE_ADD` |
| 2 | `op_kernel/fused_mat_mul.cpp` | 在 `OPTYPE == F_OPTYPE_ADD` 分支内：补充 `A_FULL_LOAD`/`B_FULL_LOAD`/`FIXPIPE` dispatch路径；新增 `MODEL == MAT_MUL_STREAM_K` 分支；删除原有static_assert |

### 3.2 tiling侧改动

| # | 文件路径 | 改动说明 |
|---|---------|---------|
| 3 | `op_host/op_tiling/arch35/fused_matmul_asw_basic_tiling.cpp` | 扩展 `DoOpTiling()`：add/mul路径下根据 `fullLoad_` 计算AL1/BL1全载的stepK；扩展 `GetTilingKey()`：传入fullLoad_和l0C2Out_生成完整key |
| 4 | `op_host/op_tiling/arch35/fused_matmul_common.h` | 无需改动（已包含add支持） |
| 5 | `op_host/op_tiling/arch35/fused_matmul_builtin_tiling_strategy.h` | 无需改动（优先级不变） |
| 6 | `op_host/op_tiling/arch35/fused_matmul_basic_streamk_tiling.h/.cpp` | 新增add的stream-K模板IsCapable检查和stepK计算 |

### 3.3 底层依赖确认

| # | 依赖项 | 说明 |
|---|--------|------|
| 7 | `cmct/kernel/kernel_matmul_mix_without_que.h` | 已支持 `OP_TYPE_ADD` 的 `FusionOpSelector`（见 `mat_mul_mix_basic_cmct.h:35`） |
| 8 | `cmct/kernel/kernel_matmul_streamk.h` | 需确认streamK epilogue对x3输入的支持，可能需要新增 `BlockEpilogueStreamKAdd` |
| 9 | `cmct/kernel/kernel_matmul_mix_fixpipe_opti.h` | 需确认fixpipe模式对add融合（x3输入）的支持范围 |
| 10 | `cmct/epilogue/block_epilogue_fixpipe.h` | 需确认fixpipe epilogue是否支持add的elementwise融合 |

---

## 4 与现有matmul+relu基础API模板对比

| 对比维度 | matmul+relu (现有) | matmul+add (新增) |
|---------|-------------------|-------------------|
| 核类型 | AIC_ONLY | **MIX_AIC_1_2** |
| 融合类型 | relu在cube fixpipe硬件配置中完成 | add在Vector侧软件实现 |
| 额外输入 | 无 | x3 (elementwise add operand) |
| Epilogue | Empty / Fixpipe | **Elementwise\<FusionAdd\>** |
| A_FULL_LOAD | AIC_ONLY + OTF | **MIX_AIC_1_2 + OTF**（Vector后处理add） |
| B_FULL_LOAD | AIC_ONLY + OTF, AIC_ONLY + FIXPIPE | **MIX_AIC_1_2 + OTF, MIX_AIC_1_2 + FIXPIPE** |
| stream-K | AIC_ONLY + OTF/FIXPIPE | **MIX_AIC_1_2 + OTF/FIXPIPE**（需workspace+DP+Vector add） |
| FIXPIPE | AIC_ONLY（relu在fixpipe内完成） | **MIX_AIC_1_2**（fixpipe搬出+Vector add覆盖流水） |
