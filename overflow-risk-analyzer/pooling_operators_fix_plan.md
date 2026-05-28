# Pooling 算子溢出风险修改方案

> 针对 `pooling_operators_overflow_report.md` 中识别的 3 个风险算子，提供具体修改方案。
> 生成日期: 2026-05-28

---

## 修改方案一：adaptive_max_pool3d (SmallPool)

### 涉及文件

`pooling/adaptive_max_pool3d/op_kernel/adaptive_max_pool3d_small_pool.h`

### 问题回顾

`kerDStartIdxTotal`, `kerDEndIdxTotal`, `kerHStartIdxTotal`, `kerHEndIdxTotal`, `kerWStartIdxTotal`, `kerWEndIdxTotal` 声明为 `int32_t`，但计算链使用 `int64_t` 的 `PoolVars` 和 `BlockVar` 成员。

### 修改点 1：ProcessSmallPoolW 函数（第 162-167 行）

**修改前**:
```cpp
int32_t kerDStartIdxTotal = ((blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
int32_t kerDEndIdxTotal = Ceil((blockVar.curDoFactor + blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di, poolVars.Do);
int32_t kerHStartIdxTotal = ((blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi) / poolVars.Ho;
int32_t kerHEndIdxTotal = Ceil((blockVar.curHoFactor + blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi, poolVars.Ho);
int32_t kerWStartIdxTotal = ((blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi) / poolVars.Wo;
int32_t kerWEndIdxTotal = Ceil((blockVar.curWoFactor + blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi, poolVars.Wo);
```

**修改后**:
```cpp
int64_t kerDStartIdxTotal = ((blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
int64_t kerDEndIdxTotal = Ceil((blockVar.curDoFactor + blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di, poolVars.Do);
int64_t kerHStartIdxTotal = ((blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi) / poolVars.Ho;
int64_t kerHEndIdxTotal = Ceil((blockVar.curHoFactor + blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi, poolVars.Ho);
int64_t kerWStartIdxTotal = ((blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi) / poolVars.Wo;
int64_t kerWEndIdxTotal = Ceil((blockVar.curWoFactor + blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi, poolVars.Wo);
```

### 修改点 2：ProcessSmallPoolW 的 diFactor/hiFactor 计算（第 169-170 行）

`diFactor` 和 `hiFactor` 是差值（`kerDEndIdxTotal - kerDStartIdxTotal`），代表当前分块内的 D/H 跨度。由于分块受 UB 限制，差值不会超过 UB 容纳范围（通常 <256），因此 `uint8_t` 类型是合理的。**但需增加溢出断言保护**：

**修改前**:
```cpp
const uint8_t diFactor = kerDEndIdxTotal - kerDStartIdxTotal;
const uint8_t hiFactor = kerHEndIdxTotal - kerHStartIdxTotal;
```

**修改后**:
```cpp
const int64_t diFactorVal = kerDEndIdxTotal - kerDStartIdxTotal;
const int64_t hiFactorVal = kerHEndIdxTotal - kerHStartIdxTotal;
// 分块内跨度受 UB 限制，理论上不会超过 UINT8_MAX
// 如果 UB 容量升级导致此处溢出，需同步升级类型
const uint8_t diFactor = static_cast<uint8_t>(diFactorVal);
const uint8_t hiFactor = static_cast<uint8_t>(hiFactorVal);
```

### 修改点 3：ProcessSmallPoolW 内部循环的 kerWStartIdx/kerWEndIdx（第 210 行、第 225 行）

内层 W 循环中 `kerWStartIdx` 和 `kerWEndIdx` 是当前行内的起始/结束像素索引，受 `poolVars.Wi`（int64_t）影响。

**修改前**:
```cpp
int32_t kerWStartIdx = kerWStartIdxTotal;
// ...
int32_t kerWEndIdx = Ceil((kernelIdx + curWoIdx * poolVars.woFactor + 1) * poolVars.Wi, poolVars.Wo);
```

**修改后**: 同理改成 `int64_t`。但由于此值随后通过 `kerWStartIdx * poolVars.VL_NUM` 计算 GM 偏移（VL_NUM=64），可以用较安全的 `int64_t` 表达式直接计算偏移，或保持 `int64_t` 类型到最后 GM 地址计算前再做安全截断。

**推荐做法** - 将局部变量声明改为 int64_t:
```cpp
int64_t kerWStartIdx = kerWStartIdxTotal;
// ...
int64_t kerWEndIdx = Ceil((kernelIdx + curWoIdx * poolVars.woFactor + 1) * poolVars.Wi, poolVars.Wo);
```

### 修改点 4：ProcessSmallPoolH 函数中类似代码（第 259-279 行）

**修改前**:
```cpp
int32_t kerHStartIdxTotal = ((curHoIdx * poolVars.hoFactor) * poolVars.Hi) / poolVars.Ho;
// ...
int32_t kerHEndIdx = Ceil((kernelIdx + curHoIdx * poolVars.hoFactor + 1) * poolVars.Hi, poolVars.Ho);
```

**修改后**:
```cpp
int64_t kerHStartIdxTotal = ((curHoIdx * poolVars.hoFactor) * poolVars.Hi) / poolVars.Ho;
// ...
int64_t kerHEndIdx = Ceil((kernelIdx + curHoIdx * poolVars.hoFactor + 1) * poolVars.Hi, poolVars.Ho);
```

### 修改点 5：ProcessSmallPoolD 函数中类似代码（第 312-333 行）

**修改前**:
```cpp
int32_t kerDStartIdxTotal = ((curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
// ...
int32_t kerDEndIdx = Ceil((kernelIdx + curDoIdx * poolVars.doFactor + 1) * poolVars.Di, poolVars.Do);
```

**修改后**:
```cpp
int64_t kerDStartIdxTotal = ((curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
// ...
int64_t kerDEndIdx = Ceil((kernelIdx + curDoIdx * poolVars.doFactor + 1) * poolVars.Di, poolVars.Do);
```

### 修改点 6：ProcessSmallPool 中第二处分块计算（第 458-463 行）

**修改前**:
```cpp
int32_t kerDStartIdxTotal = ((blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
int32_t kerDEndIdxTotal = Ceil((blockVar.curDoFactor + blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di, poolVars.Do);
int32_t kerHStartIdxTotal = ((blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi) / poolVars.Ho;
int32_t kerHEndIdxTotal = Ceil((blockVar.curHoFactor + blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi, poolVars.Ho);
int32_t kerWStartIdxTotal = ((blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi) / poolVars.Wo;
int32_t kerWEndIdxTotal = Ceil((blockVar.curWoFactor + blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi, poolVars.Wo);
```

**修改后**:
```cpp
int64_t kerDStartIdxTotal = ((blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
int64_t kerDEndIdxTotal = Ceil((blockVar.curDoFactor + blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di, poolVars.Do);
int64_t kerHStartIdxTotal = ((blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi) / poolVars.Ho;
int64_t kerHEndIdxTotal = Ceil((blockVar.curHoFactor + blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi, poolVars.Ho);
int64_t kerWStartIdxTotal = ((blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi) / poolVars.Wo;
int64_t kerWEndIdxTotal = Ceil((blockVar.curWoFactor + blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi, poolVars.Wo);
```

### 级联影响检查

由于 `kerDStartIdxTotal` 等变量随后用于：
1. `diFactor = kerDEndIdxTotal - kerDStartIdxTotal`（已在上文处理）
2. `kerWStartIdx = kerWStartIdxTotal`（已修改为 int64_t）
3. GM 偏移计算中与 `poolVars.VL_NUM` 相乘，最终作为 DataCopy 参数

需要确认这些使用点能兼容 int64_t。在 AscendC 中，DataCopy 参数通常接受 `uint64_t` 或 `uint32_t`，int64_t 到 uint32_t 的隐式截断可能引入新问题，建议在最终传给 API 前显式 cast 为 `uint32_t`（因为偏移量已被分块限制在 UB 范围内，实际值 < UB_SIZE）。

---

## 修改方案二：avg_pool_3d (Normal)

### 涉及文件

`pooling/avg_pool3_d/op_kernel/avg_pool3d_normal.h`

### 问题回顾

`kerWStartIdx`, `kerWEndIdx`, `kerHStartIdx`, `kerHEndIdx`, `kerDStartIdx`, `kerDEndIdx` 声明为 `int32_t`，值来源于 `int64_t` 的池化参数。

### 修改点：avg_pool3d_normal.h 第 87-94 行

**修改前**:
```cpp
int32_t kerWStartIdx = Max(wStart + kernelIdx * dW, curWEndIdx - kW);
int32_t kerWEndIdx = Min(poolVars.Wi, wEnd + kernelIdx * dW);
int32_t kerHStartIdx = Max(hStart + kernelIdx * dH, curHEndIdx - kH);
int32_t kerHEndIdx = Min(poolVars.Hi, hEnd + kernelIdx * dH);
int32_t kerDStartIdx = dStart;
int32_t kerDEndIdx = dEnd;
```

**修改后**:
```cpp
int64_t kerWStartIdx = Max(wStart + kernelIdx * dW, curWEndIdx - kW);
int64_t kerWEndIdx = Min(poolVars.Wi, wEnd + kernelIdx * dW);
int64_t kerHStartIdx = Max(hStart + kernelIdx * dH, curHEndIdx - kH);
int64_t kerHEndIdx = Min(poolVars.Hi, hEnd + kernelIdx * dH);
int64_t kerDStartIdx = dStart;
int64_t kerDEndIdx = dEnd;
```

### 级联影响检查

`kerWStartIdx` 等主要用于：
1. `wiFactor = kerWEndIdx - kerWStartIdx` → `uint8_t`。需要加保护（同 adaptive_max_pool3d 方案）
2. GM 地址偏移乘法（如 `kerHStartIdx * poolVars.Wi`）

后续使用 `Min/Max` 宏的地方也需要确认其返回类型兼容 int64_t。由于 `Max`/`Min` 是 AscendC 的模板函数，参数类型会自动推导，兼容 int64_t。

### 补充修改：avg_pool3d_ncdhw_big_kernel.h 中的 dataCount

`pooling/avg_pool3_d/op_kernel/avg_pool3d_ncdhw_big_kernel.h` 中，`dataCount` 等变量也使用 int32_t。这些变量的值来源于 tiling 参数（如 `ncFactor * dhwFactor`），虽然当前 tiling 将它们限制在 UB 容量内（通常 < 64KB/4 = 16384），但为了一致性和安全性，建议同样升级。

---

## 修改方案三：max_pool3d_with_argmax_v2

### 涉及文件

1. `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_base.h`
2. `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_opt_kernel.h`

### 问题 A：Base 类中 uint32_t 全量尺寸溢出

**文件**: `max_pool3d_with_argmax_v2_base.h`

**修改点 1** - 第 107-113 行：

**修改前**:
```cpp
const uint32_t outSize = depthOut * heightOut * widthOut;
const uint32_t hwInputSize = heightInput * widthInput;
const uint32_t inputSize = depthInput * hwInputSize;
const uint32_t kernelDHW = kD * kH * kW;
const uint32_t alKernelDHW = RoundUpBlock(kernelDHW);
const uint32_t blockKernelDHW = kernelDHW * blockLength;
const uint32_t blockAlKernelDHW = alKernelDHW * blockLength;
```

**修改后**:
```cpp
const uint64_t outSize = depthOut * heightOut * widthOut;
const uint64_t hwInputSize = heightInput * widthInput;
const uint64_t inputSize = depthInput * hwInputSize;
const uint64_t kernelDHW = kD * kH * kW;
const uint64_t alKernelDHW = RoundUpBlock(kernelDHW);
const uint64_t blockKernelDHW = kernelDHW * blockLength;
const uint64_t blockAlKernelDHW = alKernelDHW * blockLength;
```

等等...


这里面有个关键问题：kernel size (`kD * kH * kW`) 通常在范围内（最多几百），`alKernelDHW` 是它的向上对齐值，`blockKernelDHW` = kernelDHW * 8（FP32），都在 uint32_t 范围内。真正危险的是 `outSize` 和 `inputSize`——它们是全量空间尺寸。

另外这里修改后，`RoundUpBlock` 函数需要确认是否接受 uint64_t。让我检查...

```cpp
__aicore__ inline uint32_t RoundUpBlock(
    const uint32_t& src, const uint32_t& blockLen = BLOCK_SIZE / sizeof(T)) const
```

`RoundUpBlock` 返回 `uint32_t`，如果传入 uint64_t 需要修改重载。但 `alKernelDHW` 和 `blockAlKernelDHW` 在实际中不可能超过 uint32_t（kernel size 很小），所以它们的类型可以保持 uint32_t。

那么更精确的修改是：**仅将 `outSize`, `inputSize`, `hwInputSize` 改为 uint64_t**，其余保持不变。

**更精确的修改**:

**修改前**:
```cpp
const uint32_t outSize = depthOut * heightOut * widthOut;
const uint32_t hwInputSize = heightInput * widthInput;
const uint32_t inputSize = depthInput * hwInputSize;
const uint32_t kernelDHW = kD * kH * kW;
const uint32_t alKernelDHW = RoundUpBlock(kernelDHW);
const uint32_t blockKernelDHW = kernelDHW * blockLength;
const uint32_t blockAlKernelDHW = alKernelDHW * blockLength;
```

**修改后**:
```cpp
const uint64_t outSize = depthOut * heightOut * widthOut;
const uint64_t hwInputSize = heightInput * widthInput;
const uint64_t inputSize = depthInput * hwInputSize;
const uint64_t kernelDHW = kD * kH * kW;
const uint32_t alKernelDHW = RoundUpBlock(static_cast<uint32_t>(kernelDHW));
const uint32_t blockKernelDHW = static_cast<uint32_t>(kernelDHW) * blockLength;
const uint32_t blockAlKernelDHW = alKernelDHW * blockLength;
```

**修改点 2** - 第 116-121 行（halfKernelDHW 相关）:

`halfKernelDHW`, `gmWOff`, `maxTmpOff`, `sliceOff` 均由 kernelDHW 派生，kernel 尺寸不会超过 uint32_t，保持 uint32_t 即可。但如果 kernelDHW 改为 uint64_t，需要显式转换：

**修改前**:
```cpp
const uint32_t halfKernelDHW = kernelDHW / MAX_DIV;
const uint32_t gmWOff = sW * blockLength;
uint32_t gmDOff;
uint32_t gmHOff;
const uint32_t maxTmpOff = (kernelDHW - halfKernelDHW) * blockLength;
const uint32_t sliceOff = kH * kW * blockLength;
```

**修改后**:
```cpp
const uint32_t halfKernelDHW = static_cast<uint32_t>(kernelDHW) / MAX_DIV;
const uint32_t gmWOff = static_cast<uint32_t>(sW) * blockLength;
uint32_t gmDOff;
uint32_t gmHOff;
const uint32_t maxTmpOff = (static_cast<uint32_t>(kernelDHW) - halfKernelDHW) * blockLength;
const uint32_t sliceOff = static_cast<uint32_t>(kH * kW) * blockLength;
```

### 级联影响

`outSize` 和 `inputSize` 改为 uint64_t 后需检查所有使用点：

GMInit 中（约第 135-150 行）已经使用 `uint64_t` 接收：
```cpp
uint64_t inputOffsetPerCore = batchOffset * inputSize;
```
乘法中 uint64_t × uint64_t 正确。

CopyOutMax/CopyOutInds 函数中如果接收 `outSize` 作为参数，需要同步修改其形参类型为 uint64_t。

### 问题 B：Kernel 起始偏移 int32_t 窄化

**文件**: `max_pool3d_with_argmax_v2_opt_kernel.h`

SplitD/H/W 各模式的 InitSplit 方法中，起始偏移存储为 `LocalTensor<int>`。

**修改策略**: 将相关局部变量改为 `int64_t` 类型，再在写入 LocalTensor 前检查范围：

```cpp
int64_t curD = offD + static_cast<int64_t>(this->partOutD) * static_cast<int64_t>(this->sD);
int64_t curH = offH + static_cast<int64_t>(this->partOutH) * static_cast<int64_t>(this->sH);
int64_t curW = offW + static_cast<int64_t>(this->partOutW) * static_cast<int64_t>(this->sW);
```

由于 `dKernelStart` 是 `LocalTensor<int32_t>`，最终写入时需确认值在 int32_t 范围内。如果超出，说明输入规模已超过硬件合理范围，应触发错误处理。

---

## 四、修改影响范围汇总

| 算子 | 修改文件数 | 修改行数（估计） | 性能影响 | 兼容性风险 |
|------|-----------|-----------------|---------|-----------|
| adaptive_max_pool3d | 1 | ~30 行 | 无（int64_t 在 DaVinci 上的开销与 int32_t 相同） | 低（需验证 DataCopy API 的参数类型兼容） |
| avg_pool_3d | 1-2 | ~15 行 | 无 | 低 |
| max_pool3d_with_argmax_v2 | 2 | ~30 行 | 无 | 中（outSize 类型变更影响多个下游函数签名） |

## 五、建议修改顺序

1. **max_pool3d_with_argmax_v2** - 风险最高（全量尺寸溢出，直接影响 GM 地址正确性）
2. **adaptive_max_pool3d** - 高风险（SmallPool 模式索引溢出）
3. **avg_pool_3d** - 中风险（Normal/BigKernel 模式索引溢出）