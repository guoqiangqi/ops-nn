# Pooling 算子溢出风险扫描报告

> 扫描范围: adaptive_avg_pool3d, adaptive_avg_pool3d_grad, adaptive_max_pool3d, adaptive_max_pool3d_grad, avg_pool_3d, avg_pool_3d_grad, max_pool3d_grad_with_argmax, max_pool3d_with_argmax_v2
> 排除路径: arch35
> 扫描日期: 2026-05-28

---

## 一、扫描总览

| 算子 | 风险等级 | 问题类型 |
|------|----------|----------|
| adaptive_avg_pool3d | 无风险 | - |
| adaptive_avg_pool3d_grad | 无风险 | - |
| adaptive_max_pool3d | 高风险 | int64_t→int32_t 类型窄化 |
| adaptive_max_pool3d_grad | 无风险 | - |
| avg_pool_3d | 中风险 | int64_t→int32_t 类型窄化 |
| avg_pool_3d_grad | 无风险 | - |
| max_pool3d_grad_with_argmax | 无风险 | - |
| max_pool3d_with_argmax_v2 | 高风险 | uint64_t→uint32_t 类型窄化 + int64_t→int32_t 类型窄化 |

---

## 二、无风险算子（快速审查结论）

### 2.1 adaptive_avg_pool3d
- **索引计算**: 全部使用 `int64_t` (PoolVars) 和 `uint64_t` (TilingData)
- **shape 乘积**: `int64_t DiHiWi = Di * Hi * Wi`，乘法也在 int64_t 范围内
- **Tiling 到 Kernel 一致性**: TilingData 使用 `uint64_t` globalShapes，Kernel 使用 `int64_t` PoolVars，转换安全

### 2.2 adaptive_avg_pool3d_grad
- **索引计算**: `start_index()`/`end_index()` 入参和返回值均为 `uint64_t`
- **Kernel 成员变量**: `istartD, iendD, kD, istartH, iendH, kH, istartW, iendW, kW` 均为 `uint64_t`
- **GM 地址计算**: `(kd * inHeight * inWidth + kh * inWidth + kw) * ncNum` 使用 uint64_t 乘法

### 2.3 adaptive_max_pool3d_grad
- **Tiling 数据**: `AdaptiveMaxPool3dTilingData` 全部使用 `uint64_t` 字段
- **Kernel 基础类型**: `inN/c/Di/Hi/Wi/Do/Ho/Wo/DiHiWi` 等均为 `int64_t`
- **无类型窄化**: 索引计算链全线使用宽类型

### 2.4 avg_pool_3d_grad
- **Tiling 数据**: 使用 `uint64_t` 和 `int64_t` 混合定义
- **Kernel 变量**: `ncNum, ncAlign, Di, Hi, Wi, DiHiWi` 等均为 `int64_t`
- **GM 偏移**: `dstOffset = nCopyi * DiHiWi + dCopyi * HiWi` 使用 int64_t 乘法

### 2.5 max_pool3d_grad_with_argmax
- **Tiling 数据**: `MaxPool3DWithArgmaxV2TilingData` 全部 `uint64_t`
- **Base Kernel**: `hwInputSize`, `inputSize`, `outSize` 等均为 `uint64_t`
- **安全**: 全线无类型窄化问题

---

## 三、风险算子详细分析

### 3.1 adaptive_max_pool3d（高风险）

**风险文件**: `pooling/adaptive_max_pool3d/op_kernel/adaptive_max_pool3d_small_pool.h`

**问题描述**: SmallPool 模式的 Kernel 索引计算中，对输入/输出空间跨度的起始和结束索引使用了 `int32_t` 类型存储，但计算链的中间值是 `int64_t`。

**风险代码**（第 163-167 行）:

```cpp
int32_t kerDStartIdxTotal = ((blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di) / poolVars.Do;
int32_t kerDEndIdxTotal = Ceil((blockVar.curDoFactor + blockVar.curDoIdx * poolVars.doFactor) * poolVars.Di, poolVars.Do);
int32_t kerHStartIdxTotal = ((blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi) / poolVars.Ho;
int32_t kerHEndIdxTotal = Ceil((blockVar.curHoFactor + blockVar.curHoIdx * poolVars.hoFactor) * poolVars.Hi, poolVars.Ho);
int32_t kerWStartIdxTotal = ((blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi) / poolVars.Wo;
int32_t kerWEndIdxTotal = Ceil((blockVar.curWoFactor + blockVar.curWoIdx * poolVars.woFactor) * poolVars.Wi, poolVars.Wo);
```

以及第二处分块逻辑（第 459-463 行）也存在相同模式。

**触发条件分析**:

- `poolVars.Di`, `Hi`, `Wi` 为 `int64_t`，存储输入维度，最大可达约 3.2×10¹⁰（64GB 内存下 FP16 单维度倾斜场景）
- `blockVar.curDoIdx * poolVars.doFactor` 为 `int64_t`，表示分块起始偏移
- 乘积 `curDoIdx * doFactor * Di` 可能达到 ~10⁹ × 3.2×10¹⁰ = 3.2×10¹⁹，远超 INT32_MAX (2,147,483,647)
- 虽然除以 `poolVars.Do` 后结果被约束在输入维度范围内（≤Di），但当 Di > 2.14×10⁹ 时结果直接溢出 int32_t

**触发场景示例**:

| 场景 | tensor shape (NCDHW) | Di/Hi/Wi | 溢出风险 |
|------|---------------------|----------|----------|
| 正常 3D | 1×1×100×100×100 | 100 | 无 |
| 极端 D 维度倾斜 | 1×1×22000×10×10 | 22000 | 无 |
| 极限单维度 | 1×1×2147483648×1×1 | 2.14×10⁹ | 临界 |
| 极限单维度 | 1×1×3000000000×1×1 | 3×10⁹ | **溢出** |

虽然当前 NPU 硬件内存 64GB 限制下，FP16 单维度最大约 3.2×10¹⁰ 个元素，正常训练/推理场景不易触发，但随着硬件升级或未来更大内存 NPU 的出现，此风险将变为现实威胁。

---

### 3.2 avg_pool_3d（中风险）

**风险文件**: `pooling/avg_pool3_d/op_kernel/avg_pool3d_normal.h`

**问题描述**: Normal 模式 Kernel 的滑动窗口索引起止变量使用 `int32_t` 声明，但其值由 `int64_t` 的池化参数计算而来。

**风险代码**（第 87-94 行）:

```cpp
int32_t kerWStartIdx = Max(wStart + kernelIdx * dW, curWEndIdx - kW);
int32_t kerWEndIdx = Min(poolVars.Wi, wEnd + kernelIdx * dW);
int32_t kerHStartIdx = Max(hStart + kernelIdx * dH, curHEndIdx - kH);
int32_t kerHEndIdx = Min(poolVars.Hi, hEnd + kernelIdx * dH);
int32_t kerDStartIdx = dStart;
int32_t kerDEndIdx = dEnd;
```

**触发条件分析**:

- `wStart`, `hStart`, `dStart`, `wEnd`, `hEnd`, `dEnd` 为 `int64_t`，其值范围与输出空间维度相关
- `kernelIdx * dW` 乘积使用 int64_t 计算，但最终结果被窄化为 int32_t
- `poolVars.Wi`, `Hi` 等为 `int64_t`，`Min/Max` 宏在 int64_t 范围比较后返回 int64_t，再窄化为 int32_t
- 触发条件：poolVars.Wi > INT32_MAX (2.14×10⁹)

**触发场景示例**: 与 adaptive_max_pool3d 类似，当输入 W/H/D 维度超过 2.14×10⁹ 时触发。在同算子 BigKernel 模式（`avg_pool3d_ncdhw_big_kernel.h`）中，`dataCount` 等关键变量同样使用 int32_t。

---

### 3.3 max_pool3d_with_argmax_v2（高风险）

**风险文件 1**: `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_base.h`

**问题 A - uint64_t→uint32_t 类型窄化**（第 107-113 行）:

```cpp
const uint32_t outSize = depthOut * heightOut * widthOut;
const uint32_t hwInputSize = heightInput * widthInput;
const uint32_t inputSize = depthInput * hwInputSize;
const uint32_t kernelDHW = kD * kH * kW;
```

构造函数入参 `depthOut`, `heightOut`, `widthOut`, `heightInput`, `depthInput`, `widthInput` 均为 `uint64_t`（来自 tiling 数据），但乘积被截断存入 `uint32_t`。

`outSize` 和 `inputSize` 是**全量空间尺寸**（非 tile 尺寸），后续用于 GM 地址偏移计算：

```cpp
uint64_t inputOffsetPerCore = batchOffset * inputSize;   // inputSize 已溢出则偏移错误
uint64_t outputOffsetPerCore = batchOffset * outSize;    // 同上
uint64_t inputPerCore = batchesCurCore * inputSize;      // 同上
```

**触发条件**: output spatial size (Do × Ho × Wo) 或 input spatial size (Di × Hi × Wi) > UINT32_MAX (4,294,967,295)。

例如: 输入 shape = 1×1×1626×1626×1626，DiHiWi = 1626³ ≈ 4.30×10⁹ > UINT32_MAX。

**风险文件 2**: `pooling/max_pool3d_with_argmax_v2/op_kernel/max_pool3d_with_argmax_v2_opt_kernel.h`

**问题 B - int64_t→int32_t Kernel 起始偏移窄化**:

SplitD/H/W 各模式的 InitSplit 方法中，`dKernelStart`, `hKernelStart`, `wKernelStart` 为 `LocalTensor<int>`（int32_t），但计算如下：

```cpp
curD = offD + (int)this->partOutD * (int)this->sD  // sD 来自 uint64_t tiling 数据
```

当池化 stride (sD/sH/sW) 较大且分块较多时，偏移累加值可能超过 INT32_MAX。

---

## 四、风险等级定义

| 等级 | 定义 |
|------|------|
| 无风险 | 全线使用 int64_t/uint64_t，无类型窄化，无乘法链溢出隐患 |
| 低风险 | 存在 uint32_t→int32_t 窄化，但触发需要极端非现实输入 |
| 中风险 | int64_t→int32_t 窄化，触发条件在硬件演进后可达到 |
| 高风险 | 多处类型窄化，或 uint64_t→uint32_t 窄化在全量尺寸计算中 |

---

## 五、总结

本次扫描覆盖 8 个 Pooling 算子（排除 arch35），其中：

- **5 个算子无风险**：adaptive_avg_pool3d, adaptive_avg_pool3d_grad, adaptive_max_pool3d_grad, avg_pool_3d_grad, max_pool3d_grad_with_argmax
- **3 个算子存在溢出风险**：
  - **adaptive_max_pool3d** (SmallPool): int64_t→int32_t 窄化，高输入维度时溢出
  - **avg_pool_3d** (Normal): int64_t→int32_t 窄化，高输入维度时溢出
  - **max_pool3d_with_argmax_v2**: uint64_t→uint32_t 窄化（全量尺寸）+ int64_t→int32_t 窄化（kernel 偏移）