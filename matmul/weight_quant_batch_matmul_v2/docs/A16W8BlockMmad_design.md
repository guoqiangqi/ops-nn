# A16W8BlockMmad 新 Block 设计方案

## 1. 背景与目标

### 1.1 问题
`weight_quant_batch_matmul_v2` ASW kernel 的场景是 **A=fp16/bf16（A16），W=int8/int4（W8/W4）**，即 A16W8 场景。现有 cmct 的 `BlockMmadA8W8FixpipeQuant` 是 A8W8（A 也是量化类型），无法复用：

| 维度 | `BlockMmadA8W8FixpipeQuant`（A8W8） | weight_quant ASW（A16W8） |
|------|------|------|
| AType | int8/int4/fp8/hif8 | half/bfloat16_t |
| `GetMmDstType<AType>` | int8->int32, fp8->float | half->float（**错误**，应走 int32 定点路径） |
| L0CType | int32 或 float | **必须 int32**（A16W16 定点累加） |
| C0_SIZE_A | AuxGetC0Size<int8>=8 | AuxGetC0Size<half>=16 |
| Fixpipe quantPre | int32 路径: REQ8/DEQF16/QS322BF16 | DEQF16/VDEQF16（**一致**） |
| shiftValue | 无 | **必须**（A16W16 fixShiftVal=58-shiftValue） |
| W_ELEMS_PER_BYTE | 无 | int4 时=2 |
| LoadData2D kStep | `CeilDiv(curK0, C0_SIZE)` | half: `CeilDiv(curK0, C0_SIZE_A=16)`, int8: 同；非transB 的 kStep 需 `*2` 对齐 |

### 1.2 目标
设计新 cmct Block `BlockMmadA16W8FixpipeQuant`，满足：
1. A=half/bf16，W=int8/int4，L0C=int32（定点累加）。
2. Fixpipe 随路反量化：per-tensor 用 `DEQF16/REQ8`+`deqScalar`，per-channel 用 `VDEQF16/VREQ8`+`scaleL1`。
3. 支持 `shiftValue`（A16W16 fixShiftVal），透传到 `MmadParams.fixShiftVal` / `FixpipeParams.fixShiftVal` / `CopyInBiasBt`。
4. 支持 `W_ELEMS_PER_BYTE`（int4 的 1Byte 存 2 元素）。
5. 接口与 `QuantMmBatchCube` kernel 兼容（`Init`/`operator()` 签名对齐 `BlockMmadA8W8FixpipeQuant`）。

## 2. 新增文件

```
matmul/common/cmct/block/block_mmad_a16w8_fixpipe_quant.h   ← 新 Block 实现
matmul/common/cmct/policy/dispatch_policy.h                 ← 新增 MatmulA16W8 policy
matmul/common/cmct/block/block_mmad_builder.h               ← 注册新 policy 到 enable_if
```

## 3. 详细设计

### 3.1 新增 DispatchPolicy（`dispatch_policy.h`）

```cpp
/**
 * @struct MatmulA16W8
 * @brief A16W8 weight-quant matmul: A=half/bf16, W=int8/int4, L0C=int32, Fixpipe 随路反量化
 * @param [in] SingleCoreShape: default Shape<_0,_0,_0,_0>
 * @param [in] FULL_LOAD_MODE_: 0=no full load, 1=A full load, 2=B full load
 */
template <class SingleCoreShape = AscendC::Shape<_0, _0, _0, _0>, uint64_t FULL_LOAD_MODE_ = 0>
struct MatmulA16W8 {
    using ScheduleType = KernelMmadWithScale;
    using SingleShape = SingleCoreShape;
    constexpr static uint64_t fullLoadMode = FULL_LOAD_MODE_;
    constexpr static bool enableWeightQuant = true;  // 标记 A16W8 场景
};
```

### 3.2 注册到 BlockMmadBuilder（`block_mmad_builder.h`）

在 `enable_if` 列表中新增：
```cpp
AscendC::Std::is_base_of_v<MatmulA16W8<>, BlockMatmulPolicy_> ||
AscendC::Std::is_base_of_v<MatmulA16W8<AscendC::Shape<_0, _0, _0, _0>, A_FULL_LOAD_MODE>, BlockMatmulPolicy_> ||
AscendC::Std::is_base_of_v<MatmulA16W8<AscendC::Shape<_0, _0, _0, _0>, B_FULL_LOAD_MODE>, BlockMatmulPolicy_>
```

### 3.3 新 Block 类（`block_mmad_a16w8_fixpipe_quant.h`）

#### 3.3.1 类声明与模板参数

```cpp
template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_,
          class AType_, class LayoutA_,          // A: half/bf16
          class BType_, class LayoutB_,          // B: int8/int4
          class CType_, class LayoutC_,          // C: half/bf16/int8 (输出)
          class BiasType_, class LayoutBias_,    // Bias: half/float
          class ScaleType_,                      // uint64_t
          class Enable = void>
class BlockMmadA16W8FixpipeQuant;

// 偏特化条件：DispatchPolicy_ 派生自 MatmulA16W8
template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_,
          class AType_, class LayoutA_, class BType_, class LayoutB_,
          class CType_, class LayoutC_, class BiasType_, class LayoutBias_, class ScaleType_>
class BlockMmadA16W8FixpipeQuant<
    ..., AscendC::Std::enable_if_t<
        AscendC::Std::is_base_of_v<MatmulA16W8<>, DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<MatmulA16W8<..., A_FULL_LOAD_MODE>, DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<MatmulA16W8<..., B_FULL_LOAD_MODE>, DispatchPolicy_>>> {
```

#### 3.3.2 关键类型与常量

```cpp
using AType = AType_;       // half 或 bfloat16_t
using BType = BType_;       // int8_t 或 int4b_t
using CType = CType_;       // half/bfloat16_t/int8_t
using BiasType = BiasType_; // half/float
using X2ScaleType = ScaleType_;  // uint64_t
using L0CType = int32_t;    // 【关键】强制 int32，不依赖 GetMmDstType

static constexpr uint64_t W_ELEMS_PER_BYTE =
    AscendC::IsSameType<BType, AscendC::int4b_t>::value ? 2UL : 1UL;
static constexpr int32_t C0_SIZE_A = AscendC::AuxGetC0Size<AType>();  // half=16
static constexpr int32_t C0_SIZE_W = AscendC::AuxGetC0Size<BType>();  // int8=8, int4=32
static constexpr int32_t C0_SIZE_BIAS = AscendC::AuxGetC0Size<BiasType>();
static constexpr uint64_t BLOCK_CUBE = 16UL;
static constexpr uint64_t HALF_L0A_ELEMS = 64 * 1024 / 2 / sizeof(AType);
static constexpr uint64_t HALF_L0B_ELEMS = 64 * 1024 / 2 * W_ELEMS_PER_BYTE / sizeof(BType);
static constexpr uint64_t HALF_L0C_SIZE = AscendC::TOTAL_L0C_SIZE / 2 / sizeof(L0CType);
static constexpr uint8_t FIX_SHIFT_VAL_LEN_A16W16 = 58;  // A16W16 fixShiftVal 常量
```

#### 3.3.3 成员变量

与 `BlockMmadA8W8FixpipeQuant` 结构一致，新增：
```cpp
uint8_t shiftValue_{42};  // A16W16 shift value，由 Init 传入
```

#### 3.3.4 构造/析构函数

与原 ASW `WeightQuantBatchMatmulV2CustomMmad` 构造函数一致（预设 HardEvent flag）：
```cpp
__aicore__ inline BlockMmadA16W8FixpipeQuant() {
    if ASCEND_IS_AIC {
        // L1: 0/1 = A/B 乒乓, 2 = bias
        SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::MTE1_MTE2>(2);  // bias
        // L0: 2/3 = L0A/L0B 乒乓
        SetFlag<HardEvent::M_MTE1>(2); SetFlag<HardEvent::M_MTE1>(3);
        // L0C
        SetFlag<HardEvent::FIX_M>(0);
        // scale
        SetFlag<HardEvent::FIX_MTE2>(0);
    }
}
// 析构 WaitFlag 对称回收
```

#### 3.3.5 Init 签名（对齐 QuantMmBatchCube 调用）

```cpp
__aicore__ inline void Init(
    const TupleShape& problemShape,    // {m, n, k}
    const BlockShape& l0TileShape,     // {baseM, baseN, baseK, 0}
    const uint64_t& kAL1, const uint64_t& kBL1,
    const uint64_t& l1BufferNum,
    QuantBatchMatmul::QuantMode quantMode,  // PERCHANNEL_MODE / PERTENSOR_MODE
    bool isBias, bool dbL0C,
    uint8_t shiftValue = 42)            // 【新增】A16W16 shiftValue
{
    // 从 problemShape/l0TileShape 取 m_/n_/k_/baseM_/baseN_/baseK_
    // kL1_ = Min(kAL1, kBL1)（对齐原 ASW：取较小者统一 K 切分）
    // aL1OneBuffer_ = baseM_ * kL1_
    // bL1OneBuffer_ = baseN_ * kL1_
    // L1 布局：A乒乓 | B乒乓 | scale(仅per-channel) | bias(仅有bias)
    //   对齐 WeightQuantBatchMatmulV2CustomMmad::Init 的布局
    // shiftValue_ = shiftValue
    // 按 fullLoadMode 走 InitNormal/InitAFullLoad/InitBFullLoad
}
```

L1 布局（2buffer 为例，字节偏移）：
```
[A0][B0][scale0][bias0] ... [A1][B1][scale1][bias1]
```
其中：
- `aL1Bytes = 2 * baseM_ * kL1_ * sizeof(AType)`
- `bL1Bytes = 2 * baseN_ * kL1_ * sizeof(BType) / W_ELEMS_PER_BYTE`  // int4 除 2
- `scaleL1Bytes = (per-channel) ? baseN_ * sizeof(uint64_t) : 0`
- `biasL1Bytes = (isBias) ? baseN_ * sizeof(BiasType) : 0`

#### 3.3.6 operator() 签名（对齐 QuantMmBatchCube 调用）

```cpp
template <typename T>  // T = uint64_t(per-tensor) 或 GlobalTensor<uint64_t>(per-channel)
__aicore__ inline void operator()(
    GlobalTensor<AType> aGlobal, GlobalTensor<BType> bGlobal,
    T scaleGlobal,                      // per-tensor: scalar, per-channel: GlobalTensor
    GlobalTensor<BiasType> biasGlobal,
    GlobalTensor<CType> cGlobal,
    BlockShape singleShape)             // {curML1, curNL1, mSplitOffset, nSplitOffset}
{
    // 1. 取 curML1/curNL1 from singleShape
    // 2. scale 搬运：
    //    if constexpr (IsSameType<T, GlobalTensor<uint64_t>>): CopyScaleL1(scaleGlobal, ...)
    //    else: scalarScale_ = scaleGlobal
    // 3. bias 搬运：if (isBias_) CopyBiasInL1(biasGlobal, ...)
    // 4. K 循环 + Mmad（IterateKL1，内部双层 K 循环 + L0 乒乓）
    // 5. FixpipeOut(cGlobal, ...) 随路反量化
    // 6. 释放 scale/bias L1 flag
}
```

#### 3.3.7 数据搬运原语

**GM -> L1**：

```cpp
// CopyInA1: DataCopy + Nd2Nz, transA 决定 nDim/dDim/srcDValue
//   对齐 WeightQuantBatchMatmulV2CustomMmad::CopyInA1
void CopyInA1(GlobalTensor<AType> aGlobal, uint64_t kGmOffset, uint64_t curK, uint16_t l1BufId);

// CopyInB1: DataCopy + Nd2Nz, transB 决定 nDim/dDim/srcDValue
//   int4 时 W_ELEMS_PER_BYTE 已在 L1 字节布局中处理
void CopyInB1(GlobalTensor<BType> bGlobal, uint64_t kGmOffset, uint64_t curK, uint16_t l1BufId);

// CopyInBiasL1: DataCopyPad, 单行 singleN_ * sizeof(BiasType)
void CopyInBiasL1(GlobalTensor<BiasType> biasGlobal, LocalTensor<BiasType> biasL1, uint64_t curNL1);

// CopyScaleL1: DataCopyPad, 单行 singleN_ * sizeof(uint64_t)
void CopyScaleL1(GlobalTensor<uint64_t> scaleGlobal, LocalTensor<uint64_t> scaleL1, uint64_t curNL1);
```

**L1 -> L0**（`LoadData2D`，对齐原 ASW `CopyInA2`/`CopyInB2`）：

```cpp
void CopyInA2(LocalTensor<AType> aL0, LocalTensor<AType> aL1, uint64_t kL1Offset, uint64_t curK, uint64_t curK0) {
    LoadData2DParamsV2 p;
    if constexpr (!transA) {
        p.mStep = CeilDiv(singleM_, BLOCK_CUBE);
        p.kStep = CeilDiv(curK0, C0_SIZE_A);     // half: C0_SIZE_A=16
        p.srcStride = CeilDiv(singleM_, BLOCK_CUBE);
        p.dstStride = p.mStep;
        p.ifTranspose = false;
    } else {
        p.mStep = CeilDiv(curK0, BLOCK_CUBE);
        p.kStep = CeilDiv(singleM_, C0_SIZE_A);
        p.srcStride = CeilDiv(curK, BLOCK_CUBE);
        p.dstStride = p.kStep;
        p.ifTranspose = true;
    }
    LoadData<AType>(aL0[bufId * HALF_L0A_ELEMS], aL1[offset], p);
}

void CopyInB2(LocalTensor<BType> bL0, LocalTensor<BType> bL1, uint64_t kL1Offset, uint64_t curK, uint64_t curK0) {
    LoadData2DParamsV2 p;
    if constexpr (transB) {
        p.mStep = CeilDiv(singleN_, BLOCK_CUBE);
        p.kStep = CeilDiv(curK0, C0_SIZE_W);     // int8: C0_SIZE_W=8
        p.srcStride = CeilDiv(singleN_, BLOCK_CUBE);
        p.dstStride = p.mStep;
        p.ifTranspose = false;
    } else {
        p.mStep = CeilDiv(curK0, BLOCK_CUBE);
        p.kStep = CeilDiv(singleN_, BLOCK_CUBE) * 2;  // div 8 then align to 2
        p.srcStride = CeilDiv(curK, BLOCK_CUBE);
        p.dstStride = p.kStep >> 1;
        p.ifTranspose = true;
    }
    LoadData<BType>(bL0[bufId * HALF_L0B_ELEMS], bL1[offset], p);
}
```

**L1 bias -> C2**（`CopyInBiasBt`，对齐原 ASW）：
```cpp
void CopyInBiasBt() {
    uint64_t nL1Align = CeilAlign(singleN_, BLOCK_CUBE);
    uint64_t btAlign = BLOCK_CUBE / C0_SIZE_BIAS;
    uint16_t burstLen = CeilAlign(nL1Align / C0_SIZE_BIAS, btAlign);
    DataCopyParams biasParam{1, burstLen, 0, 0};
    biasParam.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - shiftValue_;  // 【关键】A16W16 shift
    DataCopy(biasBt_, biasL1_, biasParam);
    SetFlag<HardEvent::MTE1_MTE2>(BIAS_FLAG);  // 释放 bias L1
}
```

#### 3.3.8 Mmad 计算

```cpp
void MmadCompute(uint64_t curK0, uint16_t l0BufId, bool needBias) {
    MmadParams mmadParams;
    mmadParams.m = singleM_;
    mmadParams.n = singleN_;
    mmadParams.k = curK0;
    mmadParams.disableGemv = true;
    mmadParams.unitFlag = 0;  // 通过 M_FIX 显式同步
    mmadParams.cmatrixInitVal = (l0LoopCnt_ == 0 && !needBias);
    mmadParams.fixShiftVal = shiftValue_;  // 【关键】A16W16 shift
    if (needBias) {
        mmadParams.cmatrixSource = true;
        Mmad(cL0_, aL0_[l0BufId * HALF_L0A_ELEMS], bL0_[l0BufId * HALF_L0B_ELEMS], biasBt_, mmadParams);
    } else {
        mmadParams.cmatrixSource = false;
        Mmad(cL0_, aL0_[l0BufId * HALF_L0A_ELEMS], bL0_[l0BufId * HALF_L0B_ELEMS], mmadParams);
    }
}
```

#### 3.3.9 Fixpipe 随路反量化（对齐原 ASW `FixpipeOut`）

```cpp
void FixpipeOut(GlobalTensor<CType> cGlobal) {
    FixpipeParamsC310 p;
    p.nSize = singleN_;
    p.mSize = singleM_;
    p.dstStride = n_;
    p.srcStride = CeilAlign(singleM_, BLOCK_CUBE);
    // quantPre 枚举【与原 ASW 完全一致】
    if (perTensor) {
        if constexpr (IsSameType<CType, int8_t>::value)      p.quantPre = REQ8;
        else if constexpr (IsSameType<CType, half>::value)   p.quantPre = DEQF16;
        else if constexpr (IsSameType<CType, bfloat16_t>::value) p.quantPre = QS322BF16_PRE;
        else p.quantPre = NoQuant;
        p.deqScalar = scalarScale_;
    } else {  // per-channel
        if constexpr (IsSameType<CType, int8_t>::value)      p.quantPre = VREQ8;
        else if constexpr (IsSameType<CType, half>::value)   p.quantPre = VDEQF16;
        else if constexpr (IsSameType<CType, bfloat16_t>::value) p.quantPre = VQS322BF16_PRE;
        else p.quantPre = NoQuant;
    }
    p.unitFlag = 0;
    p.params = {1, 1, 1};
    p.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - shiftValue_;  // 【关键】A16W16 shift
    if (perTensor) {
        Fixpipe(cGlobal, cL0_, p);
    } else {
        Fixpipe(cGlobal, cL0_, scaleL1_, p);
    }
}
```

#### 3.3.10 Iterate 主循环（对齐原 ASW `Iterate`）

```cpp
template <bool sync = true>
__aicore__ inline void IterateKL1(...) {
    WaitFlag<HardEvent::FIX_M>(L0C_FIX_M_FLAG);  // 等上一轮 L0C 释放
    uint64_t kL1Iter = CeilDiv(k_, kL1_);
    for (uint64_t kIter = 0; kIter < kL1Iter; ++kIter) {
        uint64_t curK = (kIter + 1 == kL1Iter) ? (k_ - kIter * kL1_) : kL1_;
        uint16_t l1BufId = l1LoopCnt_ & 1;
        // 1. GM -> L1 (乒乓)
        WaitFlag<MTE1_MTE2>(l1BufId);
        CopyInA1(aGlobal, kGmOffset, curK, l1BufId);
        CopyInB1(bGlobal, kGmOffset, curK, l1BufId);
        if (needBias && !biasLoaded) CopyInBiasL1(...);
        SetFlag<MTE2_MTE1>(l1BufId); WaitFlag<MTE2_MTE1>(l1BufId);
        // 2. L1 -> L0 -> Mmad (L0 乒乓)
        uint64_t kL0Iter = CeilDiv(curK, baseK_);
        for (uint64_t k0Iter = 0; k0Iter < kL0Iter; ++k0Iter) {
            uint64_t curK0 = ...;
            uint16_t l0BufId = l0LoopCnt_ & 1;
            WaitFlag<M_MTE1>(L0_FLAG + l0BufId);
            CopyInA2(..., l0BufId);
            CopyInB2(..., l0BufId);
            if (needBias && k0Iter == 0) CopyInBiasBt();
            SetFlag<MTE1_M>(L0_FLAG + l0BufId); WaitFlag<MTE1_M>(L0_FLAG + l0BufId);
            MmadCompute(curK0, l0BufId, needBias && k0Iter == 0);
            SetFlag<M_MTE1>(L0_FLAG + l0BufId);
            l0LoopCnt_++;
        }
        SetFlag<MTE1_MTE2>(l1BufId);  // 释放 L1 buffer
        l1LoopCnt_++;
    }
    SetFlag<M_FIX>(L0C_M_FIX_FLAG); WaitFlag<M_FIX>(L0C_M_FIX_FLAG);
}
```

#### 3.3.11 GetTensorC

```cpp
template <bool sync = true>
__aicore__ inline void GetTensorC(GlobalTensor<CType> cGlobal, ...) {
    if (perChannel) CopyScaleL1(...);
    FixpipeOut(cGlobal);
    if (perChannel) SetFlag<HardEvent::FIX_MTE2>(SCALE_FLAG);
    SetFlag<HardEvent::FIX_M>(L0C_FIX_M_FLAG);  // 释放 L0C
}
```

### 3.4 LocalTensor 声明

```cpp
LocalTensor<AType>    aL1Local_{TPosition::A1, 0, TOTAL_L1_SIZE};           // A/B/scale/bias 共用 L1
LocalTensor<BType>    bL1Local_{TPosition::A1, bL1ByteOffset_, bL1Bytes};
LocalTensor<uint64_t> scaleL1Local_{TPosition::A1, scaleL1ByteOffset_, scaleL1Bytes};
LocalTensor<BiasType> biasL1Local_{TPosition::A1, biasL1ByteOffset_, biasL1Bytes};
LocalTensor<AType>    l0aLocal_{TPosition::A2, 0, 64*1024};
LocalTensor<BType>    l0bLocal_{TPosition::B2, 0, 64*1024};
LocalTensor<int32_t>  c1Local_{TPosition::CO1, 0, TOTAL_L0C_SIZE};          // 【关键】int32
LocalTensor<BiasType> biasBt_{TPosition::C2, 0, 4*1024};
```

## 4. Kernel 装配入口（`weight_quant_batch_matmul_v2_asw_cmct.h`）

```cpp
template <typename xType, typename wType, typename biasType, typename yType,
          bool aTrans, bool bTrans, QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType>
__aicore__ inline void WeightQuantBatchMatmulV2ASWKernelCmct(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR bias, GM_ADDR y,
    const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWTilingDataParams& tilingData)
{
    if ASCEND_IS_AIV { return; }

    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    using AType = xType;       // half/bf16
    using BType = wType;       // int8/int4
    using CType = yType;       // half/bf16/int8
    using BiasType = biasType;
    using X2ScaleType = uint64_t;

    using aLayout = std::conditional_t<aTrans, layout::ColumnMajor, layout::RowMajor>;
    using bLayout = std::conditional_t<bTrans, layout::ColumnMajor, layout::RowMajor>;
    using cLayout = layout::RowMajor;

    using BlockEpilogue = Block::BlockEpilogueEmpty;
    using ProblemShape = MatmulShape;
    using BlockScheduler = QuantBatchMatmulV3Scheduler<0>;
    using DispatchPolicy = MatmulA16W8<AscendC::Shape<_0, _0, _0, _0>, 0>;  // 【新 policy】
    using BlockMmad = Block::BlockMmadA16W8FixpipeQuant<
        DispatchPolicy, L1TileShape, L0TileShape, AType, aLayout, BType, bLayout,
        CType, cLayout, BiasType, cLayout, X2ScaleType>;
    using MatmulKernel = Kernel::QuantMmBatchCube<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler, false>;

    // tiling 映射（对齐 qbmm_cube_basic_api_cmct.h）
    const auto& mt = tilingData.matmulTiling;
    const auto& p = tilingData.params;
    uint32_t x2QuantMode = (antiQuantType == QuantType::PER_CHANNEL)
        ? QuantBatchMatmul::QuantMode::PERCHANNEL_MODE
        : QuantBatchMatmul::QuantMode::PERTENSOR_MODE;
    uint32_t kAL1 = mt.stepKa * mt.baseK;
    uint32_t kBL1 = mt.stepKb * mt.baseK;

    typename MatmulKernel::QBMMTiling qbmm{
        p.batchA1, p.batchA2, p.batchA3, p.batchA4,
        p.batchB1, p.batchB2, p.batchB3, p.batchB4,
        p.batchC1, p.batchC2, p.batchC3, p.batchC4,
        (uint32_t)p.biasWithBatch,
        (uint32_t)QuantBatchMatmul::QuantMode::DEFAULT,
        x2QuantMode, kAL1, kBL1, 2,
        mt.baseM, mt.baseN, mt.baseK, mt.isBias, 1};

    MatmulKernel::Params params = {
        {mt.M, mt.N, mt.Ka, p.batchC},
        {x, weight, y, bias, nullptr, antiquantScale},
        {mt.baseM, mt.baseN, tilingData.mTailTile, tilingData.nTailTile, 1, 1, 0, 0},
        qbmm};

    MatmulKernel mm;
    mm(params);
}
```

## 5. QuantMmBatchCube 适配

`QuantMmBatchCube::Run` 中调用 `mmadOp_.Init(...)` 时需透传 `shiftValue`。两种方案：

**方案 A（推荐）**：在 `QBMMTiling` 中新增 `uint32_t shiftValue` 字段，`Run` 中透传：
```cpp
// QBMMTiling 新增字段
uint32_t shiftValue;

// Run 中：
mmadOp_.Init(problemShape_, l0TileShape, kAL1, kBL1, nBufferNum, x2QuantMode, isBias, dbL0C, params.qbmmParams.shiftValue);
```

**方案 B**：`BlockMmadA16W8FixpipeQuant::Init` 的 `shiftValue` 给默认值 42，外部不传——仅当 `__NPU_ARCH__==5102` 时才生效，可接受。

## 6. 与原 ASW CustomMmad 的等价性对照

| 原 ASW CustomMmad | 新 BlockMmadA16W8FixpipeQuant | 等价性 |
|------|------|------|
| `C0_SIZE_A = AuxGetC0Size<xType>()` | 同 | ✅ |
| `C0_SIZE_W = AuxGetC0Size<wType>()` | 同 | ✅ |
| `W_ELEMS_PER_BYTE = (int4)?2:1` | 同 | ✅ |
| `HALF_L0A_ELEMS = 64K/2/sizeof(xType)` | 同 | ✅ |
| `HALF_L0B_ELEMS = 64K/2*W_ELEMS_PER_BYTE/sizeof(wType)` | 同 | ✅ |
| `cL0_ = LocalTensor<int32_t>(CO1, ...)` | `c1Local_ = LocalTensor<int32_t>(CO1, ...)` | ✅ |
| L1 布局：A乒乓\|B乒乓\|scale\|bias | 同 | ✅ |
| `CopyInA1`: Nd2Nz, transA 决定 nDim/dDim | 同 | ✅ |
| `CopyInB1`: Nd2Nz, transB 决定 nDim/dDim | 同 | ✅ |
| `CopyInA2`: LoadData2D, `kStep=CeilDiv(curK0,C0_SIZE_A)` | 同 | ✅ |
| `CopyInB2`: LoadData2D, 非 transB 时 `kStep=*2` | 同 | ✅ |
| `CopyInBiasBt`: `fixShiftVal=58-shiftValue_` | 同 | ✅ |
| `MmadCompute`: `fixShiftVal=shiftValue_`, `unitFlag=0` | 同 | ✅ |
| `FixpipeOut`: `DEQF16/VDEQF16`, `fixShiftVal=58-shiftValue_` | 同 | ✅ |
| `Iterate`: L1 乒乓 + L0 乒乓 + HardEvent 流水 | 同 | ✅ |
| `GetTensorC`: CopyScaleL1 + Fixpipe + 释放 flag | 同 | ✅ |

## 7. 实施步骤

### 步骤 1：新增 `MatmulA16W8` policy（`dispatch_policy.h`）
- 在 `MatmulWithScale` 之后新增 `MatmulA16W8` 结构体。
- `ScheduleType = KernelMmadWithScale`（复用现有 scheduler 类型）。

### 步骤 2：注册到 `BlockMmadBuilder`（`block_mmad_builder.h`）
- 在 `enable_if` 列表新增 3 个 `is_base_of_v<MatmulA16W8<...>>` 条目。

### 步骤 3：编写 `block_mmad_a16w8_fixpipe_quant.h`
- 按 3.3 节设计实现完整类。
- 核心实现直接从 `WeightQuantBatchMatmulV2CustomMmad`（`_asw_custom_mmad.h`）迁移，调整：
  - 类名/命名空间（`Cmct::Gemm::Block::BlockMmadA16W8FixpipeQuant`）。
  - `Init` 签名对齐 `QuantMmBatchCube` 调用（接收 `problemShape/l0TileShape/kAL1/kBL1/...`）。
  - `operator()` 签名对齐 `QuantMmBatchCube::ProcessSingleBatch` 调用（接收 `aGlobal/bGlobal/scale/bias/cGlobal/singleShape`）。
  - L1 布局计算用 `l1BufferAOffset_[]/l1BufferBOffset_[]` 数组（对齐 `BlockMmadA8W8FixpipeQuant` 风格）。

### 步骤 4：适配 `QuantMmBatchCube`（`kernel_qbmm_cube.h`）
- `QBMMTiling` 新增 `shiftValue` 字段（方案 A）。
- `Run` 中 `mmadOp_.Init(...)` 透传 `shiftValue`。

### 步骤 5：编写 `weight_quant_batch_matmul_v2_asw_cmct.h` 装配入口
- 按 4 节设计实现。

### 步骤 6：改造 `adaptive_sliding_window.h`
- `Process()` 委托到 `WeightQuantBatchMatmulV2ASWKernelCmct`。

### 步骤 7：编译验证
- `cmake --build . --target config_compile_ascend950_weight_quant_batch_matmul_v2`

### 步骤 8：精度对齐
- 对比改造前后输出（half/bf16 × per-tensor/per-channel × 有bias/无bias）。

## 8. 风险与缓解

| 风险 | 缓解 |
|------|------|
| `QuantMmBatchCube` 的 `GetQuantOffset` 不处理 weight_quant 的 batch 偏移 | weight_quant 的 batch 偏移逻辑与 qbmm 一致（`batchAOffset * M * K`），`GetQuantOffset` 已通用 |
| `shiftValue` 透传链路断裂 | 步骤 4 方案 A 在 `QBMMTiling` 显式新增字段 |
| int4 的 `W_ELEMS_PER_BYTE` 在 L1 布局中未正确处理 | 迁移原 ASW 的 `bL1Bytes = ... * sizeof(wType) / W_ELEMS_PER_BYTE` |
| `QuantMmBatchCube::Init` 中 `scaleScalar_` 的提取逻辑（per-tensor 从 GM 读 uint64）与 weight_quant 一致 | 原 ASW `UpdateGlobalAddrHelper` 已做 `scaleScalar = *((__gm__ uint64_t*)antiquantScale)`，与 `QuantMmBatchCube::Init` 的 `PERTENSOR_MODE` 分支一致 |
| L1 空间不足 | 原 ASW 已验证 L1 布局可行，新 Block 布局等价 |

## 9. 验收标准

1. **编译**：arch35 编译通过。
2. **精度**：所有 yType × quantType × bias 组合，输出与原 ASW 一致。
3. **代码复用**：新 Block 从原 ASW CustomMmad 迁移，逻辑等价。
4. **接口兼容**：`Init`/`operator()` 签名与 `BlockMmadA8W8FixpipeQuant` 对齐，可被 `QuantMmBatchCube` 统一驱动。
