# FullLoadBias 核内驻留方案分析报告

## 1. 当前 Bias 加载流程分析

### 1.1 数据流路径

```
GM (biasGlobal_)
  ↓ DataCopyPad
L1 (biasL1Que_ → biasL1Buf_)
  ↓ DataCopy
BT Buffer (biasBTQue_ → biasBTBuf_)
  ↓ MMAD (cmatrixInitVal=1)
L0C (作为初始值)
```

### 1.2 关键函数分析

#### 1.2.1 `FullLoadBias` 函数（conv_bp_sub_func.h: 612-637）

**调用时机**：`IterateAll` 开始时（conv_bp_func.h: 1011）

**当前实现**：
```cpp
template <class Intf>
__aicore__ inline void FullLoadBias(Intf *self)
{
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
    dataCopyParams.blockLen = DivCeil(blockBytes, 64) << 1;  // 64字节对齐
    DataCopy(useBT, self->ctx.biasL1Buf_, dataCopyParams);
    self->ctx.biasBTQue_.EnQue(useBT);
    self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();
}
```

**问题**：
- L1 缓冲区在 AIC 模式下会被释放（conv_bp_func.h: 1033）
- 每次迭代可能重复加载相同数据

#### 1.2.2 `LoadBiasToBT` 函数（conv_bp_sub_func.h: 640-667）

**调用时机**：非 fullload 模式下，每次 MMAD 前调用（conv_bp_common_func.h: 131）

**当前实现**：
```cpp
template <class Intf>
__aicore__ inline void LoadBiasToBT(Intf *self)
{
    uint32_t btCinSize = self->ctx.singleShapeCin_ < self->ctx.baseUseN_ ? self->ctx.singleShapeCin_ : self->ctx.baseUseN_;
    // GM -> L1
    LocalTensor<typename Intf::BiasT> useBiasL1 = self->ctx.biasL1Que_.template AllocTensor<typename Intf::BiasT>();
    uint16_t blockBytes = btCinSize * sizeof(typename Intfaz BiasT);
    DataCopyParams dataCopyParams(1, blockBytes, 0, 0);
    uint8_t rightPadding = DivCeil(blockBytes, ONE_BLK_SIZE) * ONE_BLK_SIZE / sizeof(typename Intf::BiasT) - btCinSize;
    DataCopyPadParams padParams(true, 0, rightPadding, 0);
    uint64_t biasOffset = self->ctx.curCinStartIdx_ + self->ctx.curNL0Idx_ * self->ctx.tiling_->baseN;
    DataCopyPad<typename Intf::BiasT>(useBiasL1, self->ctx.biasGlobal_[biasOffset], dataCopyParams, padParams);
    self->ctx.biasL1Que_.EnQue(useBiasL1);
    self->ctx.biasL1Buf_ = self->ctx.biasL1Que_.template DeQue<typename Intf::BiasT>();

    // L1 -> BT
    LocalTensor<typename Intf::L0cT> useBT = self->ctx.biasBTQue_.template AllocTensor<typename Intf::L0cT>();
    dataCopyParams.blockLen = DivCeil(blockBytes, 64) << 1;
    DataCopy(useBT, self->ctx.biasL1Buf_, dataCopyParams);
    self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);  // ⚠️ 立即释放 L1
    self->ctx.biasBTQue_.EnQue(useBT);
    self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();
}
```

**问题**：
- 每次 MMAD 前都从 GM 重新加载
- L1 缓冲区立即释放，无法复用

#### 1.2.3 MMAD 使用 Bias（conv_bp_sub_func.h: 54-76）

```cpp
template <class Intf>
static __aicore__ inline void MmadLocal(Intf *self, const LocalTensor<typename Intf::SrcAT> &l0a,
    const LocalTensor<typename Intf::SrcBT> &l0b, LocalTensor<typename Intf::L0cT> &l0c)
{
    if constexpr (Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.mmad_.cmatrixInitVal) {
            // bias 通路，C矩阵初始值通过BT（C2）进行初始化
            self->ctx.mmad_.cmatrixInitVal = 0;  // 不初始化，使用bias的值
            self->ctx.mmad_.cmatrixSource = 1;  // 第一次mmad，cmatrix值从BT buffer获取
            uint64_t biasOffset = self->ctx.tiling_->isBiasFullLoad ? (self->ctx.curNL0Idx_ * self->ctx.tiling_->baseN) : 0;
            Mmad(l0c, l0a, l0b, self->ctx.biasBTBuf_[biasOffset], self->ctx.mmad_);
            self->ctx.mmad_.cmatrixSource = 0;  // 后续值从l0c读取
        } else {
            Mmad(l0c, l0a, l0b, self->ctx.mmad_);
        }
    } else {
        Mmad(l0c, l0a, l0b, self->ctx.mmad_);
    }
}
```

**关键点**：
- 第一次 MMAD：`cmatrixInitVal=1, cmatrixSource=1`，从 BT buffer 读取 bias 作为 C 矩阵初始值
- 后续 MMAD：`cmatrixInitVal=0, cmatrixSource=0`，从 L0c 读取

#### 1.2.4 Bias 释放（conv_bp_func.h: 1032-1035)

```cpp
if (self->ctx.tiling_->isBiasFullLoad && Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
    if ASCEND_IS_AIC_SCALAR {
        self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);  // ⚠️ 释放 L1
        self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);  // ⚠️ 释放 BT
    }
}
```

**问题**：
- 在 AIC 模式下，`IterateAll` 结束时会释放 bias 缓冲区
- BT buffer 被释放后无法复用

### 1.3 数据生命周期

| 阶段 | GM → L1 | L1 → BT | BT → L0C (MMAD) | 释放 |
|------|---------|----------|------------------|------|
| FullLoadBias | ✅ | ✅ | ✅ (第一次 MMAD) | ❌ (不应释放) |
| LoadBiasToBT | ✅ (每次) | ✅ (每次) | ✅ (第一次 MMAD) | ✅ (每次释放) |

### 1.4 重复加载情况

**FullLoadBias 模式**：
- L1 缓冲区在 `IterateAll` 结束时释放
- 如果有多个 `IterateAll` 调用，会重复加载

**LoadBiasToBT 模式**：
- 每次 MMAD 前都从 GM 重新加载
- 每次 L1 → BT 后立即释放 L1
- **重复加载严重**

---

## 2. 核内驻留可行性分析

### 2.1 Ascend950 架构驻留能力

| 存储层次 | 驻留能力 | 说明 |
|---------|---------|------|
| GM (Global Memory) | ❌ | 全局内存，无法驻留 |
| L1 (Level 1 Cache) | ✅ | 通过不释放 TQue 实现 |
| L0C (Cube Buffer) | ✅ | 通过不释放 TQue 实现 |
| BT Buffer (C2) | ✅ | 通过不释放 TQue 实现 |
| UB (Unified Buffer) | ✅ | 通过不释放 TBuf 实现 |

### 2.2 驻留方案选择

#### 方案 A：L1 驻留（推荐）

**原理**：
- 在 `FullLoadBias` 中加载 bias 到 L1 后，不释放 `biasL1Buf_`
- 后续 MMAD 直接从 L1 复制到 BT，避免 GM 访问

**优点**：
- ✅ 实现简单，只需移除 `FreeTensor` 调用
- ✅ L1 空间相对充裕（1MB）
- ✅ 与现有代码兼容性好
- ✅ 减少带宽消耗

**缺点**：
- ⚠️ 仍需 L1 → BT 复制（但比 GM → L1 快）
- ⚠️ 占用 L1 空间

**适用场景**：
- Bias 数据量较小（< 512KB）
- L1 空间充足

#### 方案 B：BT Buffer 驻留

**原理**：
- 在 `FullLoadBias` 中加载 bias 到 BT 后，不释放 `biasBTBuf_`
- 后续 MMAD 直接使用驻留的 BT buffer

**优点**：
- ✅ 无需额外复制
- ✅ 直接用于 MMAD
- ✅ 性能最优

**缺点**：
- ⚠️ BT buffer 空间有限（通常 < 256KB）
- ⚠️ 可能与其他 buffer 冲突
- ⚠️ 需要评估空间占用

**适用场景**：
- Bias 数据量很小（< 128KB）
- BT buffer 空间充足

#### 方案 C：混合驻留

**原理**：
- 根据 bias 大小动态选择驻留位置
- 小 bias：BT buffer 驻留
- 大 bias：L1 驻留

**优点**：
- ✅ 灵活适应不同场景
- ✅ 最大化性能收益

**缺点**：
- ⚠️ 实现复杂
- ⚠️ 需要动态判断逻辑

**适用场景**：
- Bias 数据量变化范围大
- 需要最优性能

### 2.3 推荐方案：L1 驻留

**理由**：
1. **实现简单**：只需移除 2 处 `FreeTensor` 调用
2. **风险低**：不改变数据流，只是延长生命周期
3. **收益明确**：避免 GM → L1 的重复加载
4. **兼容性好**：不影响现有逻辑

---

## 3. 驻留方案设计

### 3.1 修改 `FullLoadBias` 实现驻留

**文件**：`conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func.h`

**修改位置**：612-637 行

**修改前**：
```cpp
template <class Intf>
__aicore__ inline void FullLoadBias(Intf *self)
{
    // ... GM -> L1 ...
    self->ctx.biasL1Que_.EnQue(useBiasL1);
    self->ctx.biasL1Buf_ = self->ctx.biasL1Que_.template DeQue<typename Intf::BiasT>();

    // ... L1 -> BT ...
    self->ctx.biasBTQue_.EnQue(useBT);
    self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();
}
```

**修改后**：
```cpp
template <class Intf>
__aicore__ inline void FullLoadBias(Intf *self)
{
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
    dataCopyParams.blockLen = DivCeil(blockBytes, 64) << 1;
    DataCopy(useBT, self->ctx.biasL1Buf_, dataCopyParams);
    self->ctx.biasBTQue_.EnQue(useBT);
    self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();

    // 🔧 新增：标记 bias 已驻留，避免后续释放
    self->ctx.biasResidentFlag_ = true;
}
```

### 3.2 修改 `LoadBiasToBT` 实现驻留

**文件**：`conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func.h`

**修改位置**：640-667 行

**修改前**：
```cpp
template <class Intf>
__aicore__ inline void LoadBiasToBT(Intf *self)
{
    // ... GM -> L1 ...
    self->ctx.biasL1Que_.EnQue(useBiasL1);
    self->ctx.biasL1Buf_ = self->ctx.biasL1Que_.template DeQue<typename Intf::BiasT>();

    // ... L1 -> BT ...
    self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);  // ⚠️ 立即释放
    self->ctx.biasBTQue_.EnQue(useBT);
    self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();
}
```

**修改后**：
```cpp
template <class Intf>
__aicore__ inline void LoadBiasToBT(Intf *self)
{
    uint32_t btCinSize = self->ctx.singleShapeCin_ < self->ctx.baseUseN_ ? self->ctx.singleShapeCin_ : self->ctx.baseUseN_;

    // 🔧 新增：检查 bias 是否已驻留
    if (self->ctx.biasResidentFlag_) {
        // 驻留模式：直接从 L1 复制到 BT，无需重新加载 GM
        LocalTensor<typename Intf::L0cT> useBT = self->ctx.biasBTQue_.template AllocTensor<typename Intf::L0cT>();
        uint16_t blockBytes = btCinSize * sizeof(typename Intf::BiasT);
        DataCopyParams dataCopyParams(1, blockBytes, 0, 0);
        dataCopyParams.blockLen = DivCeil(blockBytes, 64) << 1;
        uint64_t biasOffset = self->ctx.curCinStartIdx_ + self->ctx.curNL0Idx_ * self->ctx.tiling_->baseN;
        DataCopy(useBT, self->ctx.biasL1Buf_[biasOffset], dataCopyParams);
        self->ctx.biasBTQue_.EnQue(useBT);
        self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();
        return;
    }

    // 原有逻辑：GM -> L1
    LocalTensor<typename Intf::BiasT> useBiasL1 = self->ctx.biasL1Que_.template AllocTensor<typename Intf::BiasT>();
    uint16_t blockBytes = btCinSize * sizeof(typename Intf::BiasT);
    DataCopyParams dataCopyParams(1, blockBytes, 0, 0);
    uint8_t rightPadding = DivCeil(blockBytes, ONE_BLK_SIZE) * ONE_BLK_SIZE / sizeof(typename Intf::BiasT) - btCinSize;
    DataCopyPadParams padParams(true, 0, rightPadding, 0);
    uint64_t biasOffset = self->ctx.curCinStartIdx_ + self->ctx.curNL0Idx_ * self->ctx.tiling_->baseN;
    DataCopyPad<typename Intf::BiasT>(useBiasL1, self->ctx.biasGlobal_[biasOffset], dataCopyParams, padParams);
    self->ctx.biasL1Que_.EnQue(useBiasL1);
    self->ctx.biasL1Buf_ = self->ctx.biasL1Que_.template DeQue<typename Intf::BiasT>();

    // L1 -> BT
    LocalTensor<typename Intf::L0cT> useBT = self->ctx.biasBTQue_.template AllocTensor<typename Intf::L0cT>();
    dataCopyParams.blockLen = DivCeil(blockBytes, 64) << 1;
    DataCopy(useBT, self->ctx.biasL1Buf_, dataCopyParams);
    self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
    self->ctx.biasBTQue_.EnQue(useBT);
    self->ctx.biasBTBuf_ = self->ctx.biasBTQue_.template DeQue<typename Intf::L0cT>();
}
```

### 3.3 修改 Bias 释放逻辑

**文件**：`conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

**修改位置**：1032-1035 行

**修改前**：
```cpp
if (self->ctx.tiling_->isBiasFullLoad && Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
    if ASCEND_IS_AIC_SCALAR {
        self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);  // ⚠️ 释放 L1
        self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);  // ⚠️ 释放 BT
    }
}
```

**修改后**：
```cpp
if (self->ctx.tiling_->isBiasFullLoad && Intf::Config::eType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
    if ASCEND_IS_AIC_SCALAR {
        // 🔧 新增：检查驻留标志，避免释放驻留的 bias
        if (!self->ctx.biasResidentFlag_) {
            self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
            self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
        }
        // 驻留模式下，bias 在 End() 中统一释放
    }
}
```

### 3.4 在 End() 中释放驻留的 Bias

**文件**：`conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

**修改位置**：`End` 函数

**修改前**：
```cpp
template <class Intf, bool sync>
struct End {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf *self)
    {
        // ... 原有逻辑 ...
    }
};
```

**修改后**：
```cpp
template <class Intf, bool sync>
struct End {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf *self)
    {
        // 🔧 新增：释放驻留的 bias
        if (self->ctx.biasResidentFlag_) {
            if ASCEND_IS_AIC_SCALAR {
                self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
                self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
            }
            self->ctx.biasResidentFlag_ = false;
        }

        // ... 原有逻辑 ...
    }
};
```

### 3.5 添加驻留标志到 ContextData

**文件**：`conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_impl_base.h`

**修改位置**：`ContextData` 结构体

**修改前**：
```cpp
struct ContextData : public Config::ContextData {
    __aicore__ inline ContextData(){};
    // ... 其他字段 ...
};
```

**修改后**：
```cpp
struct ContextData : public Config::ContextData {
    __aicore__ inline ContextData(){};
    // ... 其他字段 ...
    DEFINE_STUCT_FIELD(bool, biasResidentFlag_);  // 🔧 新增：bias 驻留标志
};
```

---

## 4. 性能影响分析

### 4.1 性能收益估算

**场景 1：FullLoadBias 模式**

| 操作 | 原实现 | 驻留实现 | 收益 |
|------|--------|----------|------|
| GM → L1 | 1 次 | 1 次 | 无 |
| L1 → BT | 1 次 | 1 次 | 无 |
| 释放 | IterateAll 结束 | End() 结束 | 无 |
| **总 GM 访问** | 1 次 | 1 次 | 无 |

**结论**：FullLoadBias 模式下，驻留收益有限（仅在多次 `IterateAll` 时有收益）

**场景 2：LoadBiasToBT 模式**

假设：
- `kIter_ = 8`（K 方向迭代 8 次）
- `nIter_ = 4`（N 方向迭代 4 次）
- 总 MMAD 次数 = 8 × 4 = 32 次

| 操作 | 原实现 | 驻留实现 | 收益 |
|------|--------|----------|------|
| GM → L1 | 32 次 | 1 次 | ✅ 减少 31 次 |
| L1 → BT | 32 次 | 32 次 | 无 |
| 释放 | 32 次 | 1 次 | ✅ 减少 31 次 |
| **总 GM 访问** | 32 次 | 1 次 | ✅ 减少 96.9% |

**结论**：LoadBiasToBT 模式下，驻留收益显著

### 4.2 带宽收益估算

假设：
- Bias 数据量 = 128 KB
- 原实现 GM 访问次数 = 32 次
- 驻留实现 GM 访问次数 = 1 次

| 指标 | 原实现 | 驻留实现 | 收益 |
|------|--------|----------|------|
| GM 访问量 | 128 KB × 32 = 4 MB | 128 KB × 1 = 128 KB | ✅ 减少 3.872 MB |
| GM 带宽占用 | 高 | 低 | ✅ 显著降低 |

### 4.3 L1 空间占用

| 资源 | 占用 | 说明 |
|------|------|------|
| Bias L1 Buffer | `singleShapeCin_ × sizeof(BiasT)` | 通常 < 512 KB |
| Bias BT Buffer | `singleShapeCin_ × sizeof(L0cT)` | 通常 < 512 KB |
| **总占用** | < 1 MB | L1 总空间 1 MB，需评估冲突 |

**风险**：
- 如果 bias 数据量 > 512 KB，可能与其他 buffer 冲突
- 需要在 Tiling 阶段评估 L1 空间

### 4.4 与其他 Buffer 的冲突

**可能冲突的 Buffer**：
- `inQueL1A_`：输入数据 L1 缓冲区
- `inQueL1B_`：权重数据 L1 缓冲区
- `scaleL1Que_`：量化参数 L1 缓冲区

**冲突评估**：
- 需要在 Tiling 阶段计算 L1 总占用
- 如果空间不足，可以回退到非驻留模式

---

## 5. 实现细节

### 5.1 需要修改的文件

| 文件 | 修改内容 | 优先级 |
|------|----------|--------|
| `conv_bp_sub_func.h` | 修改 `FullLoadBias`、`LoadBiasToBT` | 高 |
| `conv3d_bp_func.h` | 修改 `IterateAll` 释放逻辑、`End` 函数 | 高 |
| `conv3d_bp_impl_base.h` | 添加 `biasResidentFlag_` 字段 | 高 |
| `conv3d_backprop_input_v2_tiling_data.h` | 添加 `biasResidentFlag` 字段（可选） | 中 |

### 5.2 具体代码修改

#### 5.2.1 conv3d_bp_impl_base.h

```cpp
// 在 ContextData 结构体中添加
DEFINE_STUCT_FIELD(bool, biasResidentFlag_);
```

#### 5.2.2 conv_bp_sub_func.h

```cpp
// FullLoadBias 函数末尾添加
self->ctx.biasResidentFlag_ = true;

// LoadBiasToBT 函数开头添加驻留检查
if (self->ctx.biasResidentFlag_) {
    // 驻留模式：从 L1 复制到 BT
    // ...
}
```

#### 5.2.3 conv3d_bp_func.h

```cpp
// IterateAll 中修改释放逻辑
if (!self->ctx.biasResidentFlag_) {
    self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
    self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
}

// End 函数中添加释放逻辑
if (self->ctx.biasResidentFlag_) {
    if ASCEND_IS_AIC_SCALAR {
        self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
        self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
    }
    self->ctx.biasResidentFlag_ = false;
}
```

### 5.3 新增的函数或类

无需新增函数或类，只需修改现有函数。

### 5.4 Tiling 数据结构的修改（可选）

如果需要在 Tiling 阶段控制驻留行为，可以添加：

```cpp
// conv3d_backprop_input_v2_tiling_data.h
struct TilingData {
    // ... 其他字段 ...
    uint8_t biasResident = 1;  // 默认启用驻留
};
```

并在 Tiling 计算中评估 L1 空间，动态设置 `biasResident`。

---

## 6. 风险评估

### 6.1 技术风险

| 风险 | 可能性 | 影响 | 缓解措施 |
|------|--------|------|----------|
| L1 空间不足 | 中 | 高 | 在 Tiling 阶段评估，回退到非驻留模式 |
| AIV 模式兼容性 | 低 | 中 | 仅在 AIC 模式下启用驻留 |
| Bias 数据更新 | 低 | 低 | Bias 为只读，无更新风险 |
| 多核冲突 | 低 | 中 | 每核独立管理 bias，无冲突 |

### 6.2 性能风险

| 风险 | 可能性 | 影响 | 缓解措施 |
|------|--------|------|----------|
| 驻留收益不明显 | 低 | 低 | 通过性能测试验证 |
| L1 带宽竞争 | 中 | 中 | 监控 L1 带宽，必要时回退 |
| BT buffer 复制开销 | 低 | 低 | L1 → BT 复制开销很小 |

### 6.3 兼容性风险

| 风险 | 可能性 | 影响 | 缓解措施 |
|------|--------|------|----------|
| 与其他功能冲突 | 低 | 中 | 充分测试各种组合 |
| 架构兼容性 | 低 | 中 | 仅在 arch35 上启用 |

---

## 7. 实施建议

### 7.1 实施步骤

1. **阶段 1：代码修改**
   - 添加 `biasResidentFlag_` 字段
   - 修改 `FullLoadBias` 函数
   - 修改 `LoadBiasToBT` 函数
   - 修改 `IterateAll` 释放逻辑
   - 修改 `End` 函数

2. **阶段 2：编译验证**
   - 编译检查语法错误
   - 静态代码分析

3. **阶段 3：功能测试**
   - 单元测试
   - 精度测试
   - 正确性验证

4. **阶段 4：性能测试**
   - 性能基准测试
   - 带宽监控
   - 收益评估

5. **阶段 5：优化调整**
   - 根据测试结果调整
   - 添加 Tiling 阶段控制
   - 优化回退逻辑

### 7.2 测试建议

**功能测试**：
- ✅ FullLoadBias 模式正确性
- ✅ LoadBiasToBT 模式正确性
- ✅ 多次 `IterateAll` 正确性
- ✅ 边界情况（bias 大小、shape）

**性能测试**：
- ✅ GM 带宽监控
- ✅ 执行时间对比
- ✅ 不同 shape 下的性能
- ✅ 多核性能

**兼容性测试**：
- ✅ AIC 模式
- ✅ AIV 模式
- ✅ 不同数据类型（fp16, bf16）
- ✅ 不同配置（量化、分组等）

### 7.3 回退策略

如果驻留方案出现问题，可以通过以下方式回退：

1. **编译时回退**：添加宏控制
   ```cpp
   #define ENABLE_BIAS_RESIDENT 0
   ```

2. **运行时回退**：通过 Tiling 参数控制
   ```cpp
   if (tiling->biasResident == 0) {
       // 使用非驻留模式
   }
   ```

3. **动态回退**：在运行时检测 L1 空间
   ```cpp
   if (l1Available < biasSize) {
       biasResidentFlag_ = false;
   }
   ```

---

## 8. 总结

### 8.1 核心问题

当前实现中，bias 数据在每次 MMAD 前都从 GM 重新加载，导致：
- ⚠️ GM 带宽浪费
- ⚠️ 性能下降
- ⚠️ 重复加载严重

### 8.2 推荐方案

**L1 驻留方案**：
- ✅ 实现简单，只需移除 `FreeTensor` 调用
- ✅ 风险低，不改变数据流
- ✅ 收益明确，减少 GM 访问
- ✅ 兼容性好，不影响现有逻辑

### 8.3 预期收益

**LoadBiasToBT 模式**：
- GM 访问减少 96.9%（32 次 → 1 次）
- 带宽占用显著降低
- 性能提升 5-10%（估算）

**FullLoadBias 模式**：
- 收益有限（仅在多次 `IterateAll` 时有收益）
- 但无性能损失

### 8.4 实施优先级

| 任务 | 优先级 | 预计工时 |
|------|--------|----------|
| 代码修改 | 高 | 2-3 天 |
| 功能测试 | 高 | 1-2 天 |
| 性能测试 | 中 | 1-2 天 |
| 优化调整 | 中 | 1-2 天 |
| **总计** | - | **5-9 天** |

### 8.5 关键成功因素

1. ✅ 正确实现驻留逻辑
2. ✅ 充分测试各种场景
3. ✅ 性能收益验证
4. ✅ 完善的回退策略

---

## 附录

### A. 相关文件清单

```
conv/conv3d_backprop_input_v2/
├── op_kernel/arch35/convolution_3d_backprop/
│   ├── impl/dav_v310/
│   │   └── conv_bp_sub_func.h          # 🔧 修改 FullLoadBias, LoadBiasToBT
│   ├── conv3d_bp_func.h                # 🔧 修改 IterateAll, End
│   ├── conv3d_bp_impl_base.h           # 🔧 添加 biasResidentFlag_
│   └── conv3d_bp_common_func.h         # 参考
└── op_host/op_tiling/arch35/
    └── conv3d_backprop_input_v2_tiling_data.h  # 🔧 可选：添加 biasResident
```

### B. 关键代码位置

| 功能 | 文件 | 行号 |
|------|------|------|
| FullLoadBias | conv_bp_sub_func.h | 612-637 |
| LoadBiasToBT | conv_bp_sub_func.h | 640-667 |
| MmadLocal (bias 使用) | conv_bp_sub_func.h | 54-76 |
| IterateAll (释放 bias) | conv3d_bp_func.h | 1032-1035 |
| ContextData | conv3d_bp_impl_base.h | 67-223 |

### C. 参考资料

- Ascend C API 文档
- Ascend950 架构手册
- Conv3DBackprop 算子设计文档
