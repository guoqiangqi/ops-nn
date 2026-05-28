# Pooling 算子溢出风险修改方案（全量）

> 针对 `pooling_operators_overflow_report.md` 中识别的 4 个风险算子，提供具体修改方案。
> 生成日期: 2026-05-28

---

## 修改方案一：max_pool3d_with_argmax_v2（高风险 - 最优先）

### 涉及文件

1. `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_base.h`
2. `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_opt_kernel.h`
3. `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_splitd.h`
4. `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_splith.h`
5. `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_splitw.h`
6. `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_nosplit.h`

### 问题 A：Base 类中 uint32_t 全量尺寸溢出

**文件**: `max_pool3d_with_argmax_v2_base.h`

**修改点 1** - 第 107-113 行，将全量空间尺寸改为 uint64_t：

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

**修改点 2** - 第 116-121 行 halfKernelDHW 等派生变量：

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

### 问题 B：Split 各模式中 uint32_t inputOffset/outputOffset

**涉及文件**: `splitd.h`, `splith.h`, `splitw.h`, `nosplit.h`

当 Base 类的 `inputSize`/`outSize`/`hwInputSize` 改为 uint64_t 后，这些文件中的 offset 计算也需要升级。但 local offset 计算（循环内部的偏移差值）理论上不会超过 uint32_t（因为是分块后的局部地址）。

**方案**: 仅将 `batch offset` 计算部分升级为 uint64_t，保持局部 offset 为 uint32_t：

```cpp
// 原代码:
uint32_t inputOffset = b * this->inputSize + (d >= this->pD ? d - this->pD : 0) * this->hwInputSize + ...;
uint32_t outputOffset = b * this->outSize + dOut * hwOut + ...;

// 修改后:
uint64_t inputGmOffset = b * this->inputSize
                       + (d >= this->pD ? d - this->pD : 0) * this->hwInputSize
                       + (h >= this->pH ? h - this->pH : 0) * this->widthInput
                       + (w >= this->pW ? w - this->pW : 0);
uint64_t outputGmOffset = b * this->outSize + dOut * hwOut + hOut * this->widthOut + wOut;
```

需同步修改各文件内使用 `inputOffset`/`outputOffset` 的 GM 读写 API 调用（如 `DataCopy` 参数），确认这些 API 接受 uint64_t 偏移参数。

### 问题 C：opt_kernel 中 int64_t→int32_t 偏移窄化

**文件**: `max_pool3d_with_argmax_v2_opt_kernel.h`

**修改策略**: 将相关局部变量改为 int64_t：

```cpp
// 修改前:
curD = offD + (int)this->partOutD * (int)this->sD;

// 修改后:
curD = offD + static_cast<int64_t>(this->partOutD) * static_cast<int64_t>(this->sD);
```

由于 `dKernelStart` 是 `LocalTensor<int32_t>`，最终写入时需确认值在 int32_t 范围内。如果超出，说明输入规模已超过硬件合理范围，应触发错误处理或改用 int64_t 类型 LocalTensor。

### 级联影响检查

`outSize` 和 `inputSize` 改为 uint64_t 后需检查：
- `GMInit()` 中 `batchOffset * inputSize` 已是 uint64_t * uint64_t → 正确
- CopyOutMax/CopyOutInds 等函数如接收 size 参数需同步修改形参类型
- 所有 split 模式的 GM 地址计算需升级 batch offset 部分

---

## 修改方案二：adaptive_max_pool3d（高风险）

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
const uint8_t diFactor = static_cast<uint8_t>(diFactorVal);
const uint8_t hiFactor = static_cast<uint8_t>(hiFactorVal);
```

### 修改点 3：ProcessSmallPoolW 内部循环的 kerWStartIdx/kerWEndIdx（第 210-225 行）

**修改前**:
```cpp
int32_t kerWStartIdx = kerWStartIdxTotal;
int32_t kerWEndIdx = Ceil((kernelIdx + curWoIdx * poolVars.woFactor + 1) * poolVars.Wi, poolVars.Wo);
```

**修改后**:
```cpp
int64_t kerWStartIdx = kerWStartIdxTotal;
int64_t kerWEndIdx = Ceil((kernelIdx + curWoIdx * poolVars.woFactor + 1) * poolVars.Wi, poolVars.Wo);
```

### 修改点 4：ProcessSmallPoolH 函数（第 259-279 行）

**修改前**:
```cpp
int32_t kerHStartIdxTotal = ((curHoIdx * poolVars.hoFactor) * poolVars.Hi) / poolVars.Ho;
int32_t kerHEndIdx = Ceil((kernelIdx + curHoIdx * poolVars.hoFactor + 1) * poolVars.Hi, poolVars.Ho);
```

**修改后**:
```cpp
int64_t kerHStartIdxTotal = ((curHoIdx * poolVars.hoFactor) * poolVars.Hi) / poolVars.Ho;
int64_t kerHEndIdx = Ceil((kernelIdx + curHoIdx * poolVars.hoFactor + 1) * poolVars.Hi, poolVars.Ho);
```

### 修改点 5：ProcessSmallPoolD 函数（第 312-333 行）

**修改前**:
```cpp
int32_t kerDStartIdxTotal = ((curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
int32_t kerDEndIdx = Ceil((kernelIdx + curDoIdx * poolVars.doFactor + 1) * poolVars.Di, poolVars.Do);
```

**修改后**:
```cpp
int64_t kerDStartIdxTotal = ((curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
int64_t kerDEndIdx = Ceil((kernelIdx + curDoIdx * poolVars.doFactor + 1) * poolVars.Di, poolVars.Do);
```

### 修改点 6：ProcessSmallPool 中第二处分块计算（第 458-463 行）

**修改前**:
```cpp
int32_t kerDStartIdxTotal = ((blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
// ... 其余 5 个变量同样 int32_t
```

**修改后**:
```cpp
int64_t kerDStartIdxTotal = ((blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
// ... 其余 5 个变量同样改为 int64_t
```

### 级联影响检查

由于 `kerDStartIdxTotal` 等变量随后用于：
1. `diFactor = kerDEndIdxTotal - kerDStartIdxTotal`（已在上文处理）
2. `kerWStartIdx = kerWStartIdxTotal`（已修改为 int64_t）
3. GM 偏移计算中与 `poolVars.VL_NUM` 相乘，最终作为 DataCopy 参数

在 AscendC 中，DataCopy 参数通常接受 `uint64_t` 或 `uint32_t`，int64_t 到 uint32_t 的隐式截断可能引入新问题，建议在最终传给 API 前显式 cast 为 `uint32_t`（因为偏移量已被分块限制在 UB 范围内，实际值 < UB_SIZE）。

---

## 修改方案三：avg_pool3_d（中风险）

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

`Max`/`Min` 是 AscendC 的模板函数，参数类型会自动推导，兼容 int64_t。

---

## 修改方案四：adaptive_max_pool2d（中风险）⭐ 新增

### 涉及文件

`pooling/adaptive_max_pool2d/op_kernel/arch35/adaptive_max_pool2d_simt.h`

### 问题回顾

`AdaptiveMaxPool2dTilingData` 中所有维度字段（N, C, Hi, Wi, Ho, Wo）均为 `int64_t`，但 kernel 实例化使用 `int32_t, uint32_t` 模板参数，导致：
1. `totalSize = hw * N * C` 被截断为 int32_t
2. `ncSize = Hi * Wi` 被截断为 int32_t
3. `hw = Ho * Wo` 被截断为 uint32_t
4. `startIndexNoMagic`/`endIndexNoMagic` 内部使用 uint64_t 计算但返回值截断为 uint32_t

### 方案设计

该算子使用 arch35 SIMT 架构的 SIMD 编程模型。需要将模板参数从 `int32_t, uint32_t` 升级为 `int64_t, uint64_t`，同时确保 `UintDiv` 和 `GetUintDivMagicAndShift` 等 SIMT 内置函数支持 uint64_t 参数。

### 修改点 1：kernel 入口函数 adaptive_max_pool2d.cpp（第 29 行）

**修改前**:
```cpp
AdaptiveMaxPool2DSimt<DTYPE_X, DTYPE_INDICES, int32_t, uint32_t> op(&pipeBase, &tilingData);
```

**修改后**:
```cpp
AdaptiveMaxPool2DSimt<DTYPE_X, DTYPE_INDICES, int64_t, uint64_t> op(&pipeBase, &tilingData);
```

### 修改点 2：总尺寸计算（simt.h 第 185-190 行）

升级前，这些计算已将 int64_t 窄化为 uint32_t/int32_t。升级模板参数后，`DIV_T = uint64_t`, `FORMAT_T = int64_t`，乘法将自动在宽范围内进行。

无需修改代码行，仅需升级模板实例化参数即可消除此处的类型窄化。

### 修改点 3：startIndexNoMagic/endIndexNoMagic（simt.h 第 55-63 行）

`DIV_T` 升级为 `uint64_t` 后，`static_cast<uint32_t>()` 需要对应修改：

**修改前**:
```cpp
template <typename DIV_T>
__simt_callee__ ... inline static DIV_T startIndexNoMagic(DIV_T a, DIV_T b, DIV_T c) {
    uint64_t x = static_cast<uint64_t>(a);
    uint64_t y = static_cast<uint64_t>(b);
    uint64_t z = static_cast<uint64_t>(c);
    return static_cast<uint32_t>((x / y) * z + ((x % y) * z) / y);
}
```

**修改后**:
```cpp
template <typename DIV_T>
__simt_callee__ ... inline static DIV_T startIndexNoMagic(DIV_T a, DIV_T b, DIV_T c) {
    uint64_t x = static_cast<uint64_t>(a);
    uint64_t y = static_cast<uint64_t>(b);
    uint64_t z = static_cast<uint64_t>(c);
    return static_cast<DIV_T>((x / y) * z + ((x % y) * z) / y);
}
```

`endIndexNoMagic` 同理。

### 修改点 4：UintDiv 和 Magic 计算的兼容性

`Simt::UintDiv<DIV_T>()` 和 `GetUintDivMagicAndShift<DIV_T>()` 依赖 `DIV_T` 是无符号整数。当 `DIV_T = uint64_t` 时，需要确认：

1. SIMT 架构是否支持 64 位整数除法指令
2. Magic/shift 算法在 uint64_t 下的正确性（Magic 值可能超过 uint32_t 范围）

如果 SIMT 架构不直接支持 uint64_t 除法，可考虑：
- **备选方案**: 在 kernel 入口处使用 `IsOverflowInt32` 类工具函数检查 tiling 参数范围，若超出 int32_t 范围则在 tiling 阶段拒绝或回退到 SafeKernel
- **备选方案**: 使用 arch32 风格的 `int64_t` 除法实现（如 `adaptive_max_pool3d_small_pool.h` 的做法）

### 级联影响检查

该修改主要涉及模板参数升级，需要确认：
- `UintDiv<uint64_t>` 在目标 NPU 架构上可用
- `GetUintDivMagicAndShift<uint64_t>` 生成的 magic 值正确
- 所有使用 `FORMAT_T`/`DIV_T` 的函数签名自动适配（模板自动推导）

---

## 五、修改影响范围汇总

| 算子 | 修改文件数 | 修改行数（估计） | 性能影响 | 兼容性风险 |
|------|-----------|-----------------|---------|-----------|
| max_pool3d_with_argmax_v2 | ~6 | ~50 行 | 无（uint64_t 在 DaVinci 上的开销与 uint32_t 相同） | 中（outSize 类型变更影响多个下游函数签名） |
| adaptive_max_pool3d | 1 | ~30 行 | 无（int64_t 在 DaVinci 上的开销与 int32_t 相同） | 低（需验证 DataCopy API 的参数类型兼容） |
| avg_pool3_d | 1 | ~10 行 | 无 | 低 |
| adaptive_max_pool2d | 2 | ~10 行 | 取决于 SIMT uint64_t 除法支持 | 高（依赖 SIMT 架构对 64 位除法的支持，需架构团队确认） |

## 六、建议修改顺序

1. **max_pool3d_with_argmax_v2** - 风险最高（全量尺寸溢出，直接影响 GM 地址正确性），级联影响范围最大
2. **adaptive_max_pool3d** - 高风险（SmallPool 模式索引溢出），修改独立性强
3. **avg_pool3_d** - 中风险（Normal 模式索引溢出），修改独立性强
4. **adaptive_max_pool2d** - 中风险（arch35 SIMT 模式，受限于 SIMT 架构对 uint64_t 的支持，可能需要架构团队评估后采用备选方案）