# Conv3DTransposeV2 Bias累加实现分析

## 1. 概述

本文档分析了 `conv3d_backprop_input_v2`、`conv3d_transpose_v2` 和 `convolution_forward` 三个目录中 Conv3DTransposeV2 算子相关的 bias 累加实现，重点关注 `__NPU_ARCH__ == 5102` 宏隔开的代码逻辑。

Conv3DTransposeV2 的核心 kernel 实现复用了 `conv3d_backprop_input_v2` 的基础设施，`conv3d_transpose_v2` 作为入口和封装层，按模板参数调用底层 Conv3dDx 类；`convolution_forward` 则为上层 API 分发层，决定是否走 V2 路径。

---

## 2. 整体调用链

```
convolution_forward/op_host/op_api/convolution.cpp
  └─ IsConv3DTransposeUseV2() 判断是否走 V2
  └─ ADD_TO_LAUNCHER_LIST_AICORE(Conv3DTransposeV2, ..., bias=nullptr, ...)
       │
conv3d_transpose_v2/op_kernel/conv3d_transpose_v2.cpp
  └─ conv3d_transpose_v2_arch35<...>()
       │
conv3d_transpose_v2/op_kernel/arch35/conv3d_transpose_v2_arch35.h
  └─ Conv3dDx<..., DTYPE_BIAS, FORMAT_BIAS, ...>::Init(filter, x, y, usrWsp, &tilingData)
  └─ Conv3dDx::Process()
       │
conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h
  └─ Conv3dDx::Init() → dedx_.SetBias()  [仅 5102]
  └─ Conv3dDx::Process() → dedx_.IterateAll()
       │
conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h
  └─ IterateAll → FullLoadBias / Iterate → Compute → MmadLocal (bias 通路)
```

---

## 3. `__NPU_ARCH__ == 5102` 宏隔开的代码详解

### 3.1 Bias 数据类型定义

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h` (L24-L31)

```cpp
#if (__NPU_ARCH__ == 5102)
#ifndef DTYPE_BIAS
#define DTYPE_BIAS int32_t           // 5102 架构下 bias 类型为 int32_t
#define FORMAT_BIAS FORMAT_MAX       // FORMAT_MAX 表示不带 bias 输入
#endif
#else
#ifndef DTYPE_BIAS
#define DTYPE_BIAS float             // 非 5102 架构下 bias 类型为 float
#define FORMAT_BIAS FORMAT_MAX
#endif
#endif
```

**要点**: 5102 上 bias 数据类型为 `int32_t`，其他架构为 `float`。`FORMAT_BIAS` 默认为 `FORMAT_MAX`（表示"不支持"），只有在外部宏定义 `DTYPE_BIAS` 和 `FORMAT_BIAS` 时才会启用 bias 输入。

---

### 3.2 Conv3dDx 类中 Bias 全局 Tensor 和 Offset

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h` (L216-L233)

```cpp
#if (__NPU_ARCH__ == 5102)
    GlobalTensor<biasType> biasGm_;       // bias 全局 tensor，仅 5102 声明
#endif
    ...
#if (__NPU_ARCH__ == 5102)
    uint64_t offsetBias_ = 0;             // bias 在 GM 上的偏移量
#endif
```

**要点**: bias 的 GlobalTensor 和 offset 成员仅在 5102 架构下定义，避免其他架构的内存开销。

---

### 3.3 Init 阶段：设置 Bias 全局 Buffer

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h` (L103-L108)

```cpp
#if (__NPU_ARCH__ == 5102)
        if constexpr (biasFormat != FORMAT_MAX) {
            biasGm_.SetGlobalBuffer((__gm__ biasType *)bias);
        }
#endif
```

**要点**: 只有在 5102 架构且 `biasFormat != FORMAT_MAX`（即实际带 bias 输入）时才初始化 bias 的全局 buffer。

---

### 3.4 Process 阶段：调用 SetBias

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h` (L148-L153)

**非 group 场景**:
```cpp
#if (__NPU_ARCH__ == 5102)
                if constexpr (biasFormat != FORMAT_MAX) {
                    dedx_.SetBias(biasGm_[offsetBias_]);
                }
#endif
```

**Group 场景** (L180-L184):
```cpp
#if (__NPU_ARCH__ == 5102)
                if constexpr (biasFormat != FORMAT_MAX) {
                    offsetBias_ = nCoreIdx_ * tiling_->singleCoreCin + groupIdx * tiling_->cinG;
                    dedx_.SetBias(biasGm_[offsetBias_]);
                }
#endif
```

**要点**: group 场景下 bias 的 offset 会根据 `nCoreIdx_` 和 `groupIdx` 动态计算，确保每个 group 使用对应通道的 bias。

---

### 3.5 底层 Bias 接口声明与实现

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

**声明** (L27-L29):
```cpp
#if (__NPU_ARCH__ == 5102)
DECLARE_CHECK_IMPL(SetBias);
#endif
```

**SetBias 结构体实现** (L730-L738):
```cpp
#if (__NPU_ARCH__ == 5102)
template <class Intf>
struct SetBias {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf *self, const GlobalTensor<typename Intf::BiasT> &bias)
    {
        self->ctx.biasGlobal_ = bias;   // 将 bias GM tensor 存到 context
    }
};
#endif
```

---

### 3.6 Bias 缓冲区初始化 (InitBiasTque)

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h` (L394-L407)

```cpp
#if (__NPU_ARCH__ == 5102)
template <class Intf>
__aicore__ inline void InitBiasTque(Intf *self)
{
    if constexpr (Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        // BT Buffer 需要 64B 对齐
        uint32_t biasSize = self->ctx.tiling_->isBiasFullLoad
            ? (DivCeil(self->ctx.tiling_->singleCoreCin * sizeof(typename Intf::BiasT), 64) << 6)
            : (DivCeil(self->ctx.tiling_->baseN * sizeof(typename Intf::BiasT), 64) << 6);
        self->ctx.pipe_.InitBuffer(self->ctx.biasL1Que_, 1, biasSize);   // L1 队列
        self->ctx.pipe_.InitBuffer(self->ctx.biasBTQue_, 1, biasSize);   // BT(C2) 队列
    }
}
#endif
```

**要点**:
- 两个缓冲队列：`biasL1Que_`（L1 上 bias 缓存）和 `biasBTQue_`（BT/C2 位置，用于 Mmad 初始化）
- 大小根据 `isBiasFullLoad` 决定：全载按 `singleCoreCin`，非全载按 `baseN`
- 在 `InitTque` 函数中 `if ASCEND_IS_AIC_SCALAR` 块内被调用 (L454)

---

### 3.7 Bias 加载策略：FullLoad vs 非 FullLoad

#### 3.7.1 全量加载 (FullLoadBias)

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func.h` (L612-L638)

```cpp
template <class Intf>
__aicore__ inline void FullLoadBias(Intf *self)
{
    if ASCEND_IS_AIV_SHOULD_RETURN { return; }
    // GM -> L1
    LocalTensor<typename Intf::BiasT> useBiasL1 = self->ctx.biasL1Que_.template AllocTensor<typename Intf::BiasT>();
    uint16_t blockBytes = self->ctx.singleShapeCin_ * sizeof(typename Intf::BiasT);
    DataCopyParams dataCopyParams(1, blockBytes, 0, 0);
    uint8_t rightPadding = DivCeil(blockBytes, ONE_BLK_SIZE) * ONE_BLK_SIZE / sizeof(typename Intf::BiasT) -
        self->ctx.singleShapeCin_;
    DataCopyPadParams padParams(true, 0, rightPadding, 0);
    DataCopyPad<typename Intf::BiasT>(useBiasL1, self->ctx.biasGlobal_, dataCopyParams, padParams);
    self->ctx.biasL1Que_.EnQue(useBiasL1);
    self->ctx.biasL1Buf_ = self->ctx.biasL1Que_.template DeQue<typename Intf::BiasT>();

    // L1 -> BT
    LocalTensor<typename Intf::L0cT> useBT = self->ctx.biasBTQue_.template AllocTensor<typename Intf::L0cT>();
    dataCopyParams.blockLen = DivCeil(blockBytes, 64) << 1;  // BT Buffer 64字节对齐
    DataCopy(useBT, self->ctx.biasL1Buf_, dataCopyParams);
    self->ctx.biasBTQue_.EnQue(useBT);
    self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();
}
```

**数据流**: `GM → L1 (biasL1Que_) → BT/C2 (biasBTQue_)`

- 全载模式下，一次搬运 `singleShapeCin_` 大小的 bias 数据
- 通过 `DataCopyPad` 实现块对齐的补零搬运
- 数据最终驻留在 BT Buffer，后续由 Mmad 指令直接消费

#### 3.7.2 分块加载 (LoadBiasToBT)

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func.h` (L640-L672)

```cpp
template <class Intf>
__aicore__ inline void LoadBiasToBT(Intf *self)
{
    if ASCEND_IS_AIV_SHOULD_RETURN { return; }
    uint32_t btCinSize = self->ctx.singleShapeCin_ < self->ctx.baseUseN_ ?
        self->ctx.singleShapeCin_ : self->ctx.baseUseN_;
    // GM -> L1
    LocalTensor<typename Intf::BiasT> useBiasL1 = self->ctx.biasL1Que_.template AllocTensor<typename Intf::BiasT>();
    uint16_t blockBytes = btCinSize * sizeof(typename Intf::BiasT);
    ...
    uint64_t biasOffset = self->ctx.curCinStartIdx_ + self->ctx.curNL0Idx_ * self->ctx.tiling_->baseN;
    DataCopyPad<typename Intf::BiasT>(useBiasL1, self->ctx.biasGlobal_[biasOffset], dataCopyParams, padParams);
    ...
    // L1 -> BT (同全载逻辑)
    ...
    self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);  // 非全载需及时释放 L1
}
```

**与全载的区别**:
- 每次只搬 `min(singleShapeCin_, baseUseN_)` 大小的数据
- GM 偏移量 `biasOffset` 根据当前 N 方向迭代索引计算
- L1 buffer 使用后立即释放（非全载时 L1 空间不足以常驻）

---

### 3.8 Bias 在计算迭代中的触发时机

#### 3.8.1 ComputeBTBias — K 方向迭代内加载

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_common_func.h` (L124-L132)

```cpp
#if (__NPU_ARCH__ == 5102)
template <class Intf>
static __aicore__ inline void ComputeBTBias(Intf *self)
{
    if (self->ctx.tiling_->isBiasFullLoad) {
        return;  // 全载已在 IterateAll 起始完成，无需重复加载
    }
    Convolution3DBackpropFunc::LoadBiasToBT<Intf>(self);
}
#endif
```

在 K 方向迭代（`ComputeForKIter`）中每次 K 迭代都会被调用 (conv3d_bp_common_func.h L256):
```cpp
#if (__NPU_ARCH__ == 5102)
        ComputeBTBias<Intf>(self);
#endif
```

#### 3.8.2 BT Buffer 释放时机

非全载时，在 `ComputeL0BForTQueData` 中 B 矩阵 L1 释放时同步释放 bias BT buffer (conv3d_bp_common_func.h L185-L188):
```cpp
#if (__NPU_ARCH__ == 5102)
        if (!self->ctx.tiling_->isBiasFullLoad) {
            self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
        }
#endif
```

---

### 3.9 Bias 参与 Mmad 计算（核心）

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func.h` (L57-L75)

```cpp
#if (__NPU_ARCH__ == 5102)
    if constexpr (Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.mmad_.cmatrixInitVal) {
            // bias 通路: C 矩阵初始值通过 BT(C2) 进行初始化
            self->ctx.mmad_.cmatrixInitVal = 0;   // 不再清零初始化
            self->ctx.mmad_.cmatrixSource = 1;    // 第一次 mmad，cmatrix 从 BT buffer 获取
            uint64_t biasOffset = self->ctx.tiling_->isBiasFullLoad ?
                (self->ctx.curNL0Idx_ * self->ctx.tiling_->baseN) : 0;
            Mmad(l0c, l0a, l0b, self->ctx.biasBTBuf_[biasOffset], self->ctx.mmad_);
            self->ctx.mmad_.cmatrixSource = 0;    // 后续 mmad 从 L0C 累加
        } else {
            Mmad(l0c, l0a, l0b, self->ctx.mmad_);
        }
    } else {
        Mmad(l0c, l0a, l0b, self->ctx.mmad_);
    }
#else
    Mmad(l0c, l0a, l0b, self->ctx.mmad_);
#endif
```

**这是 bias 累加的核心机制**:
1. 第一次 Mmad（`cmatrixInitVal == 1`）时，将 `cmatrixSource` 设为 1，表示 C 矩阵初始值从 BT Buffer 获取（即 bias 数据）
2. 此时调用 4 参数的 `Mmad(l0c, l0a, l0b, biasBTBuf[offset], mmadParams)`
3. 后续的 Mmad 将 `cmatrixSource` 恢复为 0，C 矩阵值从 L0C 自身累加
4. **效果**: L0C = bias + Σ(A × B)，bias 被"融合"进了矩阵乘的第一次累加中，避免了额外的 vector add 操作

---

### 3.10 IterateAll 中的 Bias 全载与释放

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h` (L988-L1020)

```cpp
// IterateAll::call 开头
#if (__NPU_ARCH__ == 5102)
        if (self->ctx.tiling_->isBiasFullLoad &&
            Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            Convolution3DBackpropFunc::FullLoadBias<Intf>(self);  // 全载 bias 到 L1 + BT
        }
#endif
        // ... 迭代计算 ...

// IterateAll::call 末尾
#if (__NPU_ARCH__ == 5102)
        if (self->ctx.tiling_->isBiasFullLoad &&
            Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if ASCEND_IS_AIC_SCALAR {
                self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
                self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
            }
        }
#endif
```

---

### 3.11 End 中释放 Bias 队列事件

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h` (L1099-L1103)

```cpp
#if (__NPU_ARCH__ == 5102)
        if constexpr (Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            self->ctx.biasL1Que_.FreeAllEvent();
            self->ctx.biasBTQue_.FreeAllEvent();
        }
#endif
```

---

### 3.12 InitOutput 中的 5102 差异

**文件**: `conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2_init_output.h`

5102 架构下输出初始化使用 `int32_t` 替代 `float`:
```cpp
#if (__NPU_ARCH__ == 5102)
        LocalTensor<int32_t> popBuffer = localBuffer_.template Get<int32_t>();
#else
        LocalTensor<float> popBuffer = localBuffer_.template Get<float>();
#endif
```
以及对应的 Fixpipe 调用：
```cpp
#if (__NPU_ARCH__ == 5102)
            AscendC::Fixpipe<yType, int32_t, CFG_NZ>(yGm_[offset], popBuffer, fixPipeParamsDma);
#else
            AscendC::Fixpipe<yType, float, CFG_NZ>(yGm_[offset], popBuffer, fixPipeParamsDma);
#endif
```

---

## 4. Host 侧 Tiling 中的 Bias 处理

### 4.1 Bias 标志检测

**文件**: `conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_base_tiling.cpp` (L206)

```cpp
auto biasShape = context_->GetOptionalInputShape(BAIS_INDEX);
hasBiasFlag_ = biasShape != nullptr && biasShape->GetStorageShape().GetShapeSize() != 0;
```

### 4.2 isBiasFullLoad 计算

**基础块 tiling** (conv3d_backprop_input_v2_base_tiling.cpp L713-L715):
```cpp
if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2) {
    isBiasFullLoad_ = biasFullLoadSize <= L1_BIAS_SIZE &&
                      (biasFullLoadSize + l1UsedSize <= platformInfo_.l1_size);
    if (isBiasFullLoad_ || (biasNonFullLoadSize + l1UsedSize) <= platformInfo_.l1_size) {
        break;
    }
}
```

**inner product tiling** (conv3d_backprop_input_v2_inner_product_tiling.cpp L647-L659):
```cpp
void Conv3DDXV2InnerProductTiling::UpdateIsBiasFullLoad(L1TilingParams& l1Params)
{
    if (!IsSocVersionFuse(context_)) {
        l1Params.isBiasFullLoad = 0U;  // 非融合 SoC 不支持 bias
        return;
    }
    uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
        ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
    if (runInfo_.dedx_cin * dtypeByteBtBuffer > BT_BUFFER_SIZE) {
        l1Params.isBiasFullLoad = 0U;  // bias 超过 BT buffer 大小，禁用全载
    } else {
        l1Params.isBiasFullLoad = 1U;  // 使能全载
    }
}
```

**决策逻辑**:
- 仅在 `kConv3DTransposeV2` 算子类型且融合 SoC（对应 5102 架构）下才启用
- `biasFullLoadSize = singleCoreCin * dtypeByteL0c` 需要同时满足 `≤ L1_BIAS_SIZE` 且加上 A/B 矩阵后不超过 L1 总容量
- inner product 模式还需要 `cin * dtypeByte ≤ BT_BUFFER_SIZE`

### 4.3 Tiling 数据传递

```cpp
dxt.isBiasFullLoad = isBiasFullLoad_;   // 写入 kernel 侧 tiling 数据结构
```

---

## 5. convolution_forward 中的 Bias 传递

**文件**: `convolution_forward/op_host/op_api/convolution.cpp` (L1275)

```cpp
ret = ADD_TO_LAUNCHER_LIST_AICORE(Conv3DTransposeV2,
    OP_INPUT(inputSize, input, weight, nullptr, nullptr),  // bias 传 nullptr
    OP_OUTPUT(output), ...);
```

**关键点**: 在当前 convolution_forward 的 API 调度层中，Conv3DTransposeV2 的 bias 输入始终传 `nullptr`。bias 的实际数据需要通过其他路径（如融合 pass）注入。

---

## 6. 数据流总结

```
               ┌─────────────────────────────────────────────────┐
               │               Host Tiling 阶段                   │
               │  检测 hasBiasFlag_ → 计算 isBiasFullLoad        │
               │  写入 TilingData.isBiasFullLoad                  │
               └────────────────────────┬────────────────────────┘
                                        │
               ┌────────────────────────▼────────────────────────┐
               │              Kernel Init 阶段                    │
               │  [5102] biasGm_.SetGlobalBuffer(bias)           │
               │  InitBiasTque: 分配 biasL1Que_ + biasBTQue_     │
               └────────────────────────┬────────────────────────┘
                                        │
        ┌───────────────────────────────▼───────────────────────────────┐
        │                          IterateAll                           │
        │  ┌──────────────────────────────────────────────────────┐    │
        │  │ [isBiasFullLoad]  FullLoadBias:                      │    │
        │  │   GM ──DataCopyPad──> L1 (biasL1Que_)                │    │
        │  │   L1 ──DataCopy────> BT (biasBTQue_)                │    │
        │  │   bias 全量常驻 BT buffer                             │    │
        │  └──────────────────────────────────────────────────────┘    │
        │                                                               │
        │  while (Iterate()) {                                          │
        │    ┌──────────────────────────────────────────────────────┐  │
        │    │ ComputeForKIter (每次 K 迭代):                       │  │
        │    │   [!isBiasFullLoad] ComputeBTBias → LoadBiasToBT    │  │
        │    │     GM ──> L1 ──> BT (按当前 N 分块加载)              │  │
        │    │                                                      │  │
        │    │   MmadLocal:                                         │  │
        │    │     第一次 Mmad: cmatrixSource=1                      │  │
        │    │       L0C = BT[bias] + A×B                           │  │
        │    │     后续 Mmad: cmatrixSource=0                        │  │
        │    │       L0C += A×B                                     │  │
        │    └──────────────────────────────────────────────────────┘  │
        │    GetTensorC → Fixpipe 写出                                  │
        │  }                                                            │
        │                                                               │
        │  [isBiasFullLoad] 释放 biasL1Buf_ + biasBTBuf_              │
        └───────────────────────────────────────────────────────────────┘
```

---

## 7. 关键设计要点

| 要点 | 说明 |
|------|------|
| **架构限定** | bias 累加功能仅在 `__NPU_ARCH__ == 5102` 下编译，其他架构不包含相关代码 |
| **融合机制** | bias 通过 Mmad 指令的 BT(C2) 通路融合进矩阵乘累加，无额外 vector 操作 |
| **两种加载策略** | FullLoad（一次全搬）和 NonFullLoad（按 N 分块搬运），由 tiling 决定 |
| **L0C 初始化** | 第一次 Mmad 时 `cmatrixSource=1` 从 BT 初始化，后续 `cmatrixSource=0` 从 L0C 累加 |
| **数据类型** | 5102 下 bias 类型为 `int32_t`（L0C 类型），非 5102 为 `float` |
| **BT Buffer 对齐** | BT Buffer 需 64B 对齐，分配大小按 64B 向上对齐 |
| **API 层现状** | convolution_forward 中 Conv3DTransposeV2 的 bias 参数传 `nullptr`，需由融合 pass 注入 |
