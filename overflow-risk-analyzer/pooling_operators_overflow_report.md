# Pooling 算子溢出风险扫描报告（全量）

> 扫描范围: pool 目录下全部 26 个算子/公共库
> 排除规则: 除 adaptive_max_pool2d 外，所有算子排除 arch35 路径
> 扫描日期: 2026-05-28

---

## 一、全量扫描总览

| 序号 | 算子/公共库 | 扫描状态 | 风险等级 | 问题类型 |
|------|-----------|----------|----------|----------|
| 1 | adaptive_avg_pool2d | 跳过（仅含arch35内核代码） | - | - |
| 2 | adaptive_avg_pool3d | 已扫描 | 无风险 | - |
| 3 | adaptive_avg_pool3d_grad | 已扫描 | 无风险 | - |
| 4 | adaptive_max_pool2d | 已扫描（含arch35） | **中风险** | int64_t→int32_t 类型窄化 |
| 5 | adaptive_max_pool3d | 已扫描 | **高风险** | int64_t→int32_t 类型窄化 |
| 6 | adaptive_max_pool3d_grad | 已扫描 | 无风险 | - |
| 7 | adaptive_pool3d_common | 跳过（仅含arch35内核代码） | - | - |
| 8 | avg_pool | 跳过（仅含arch35内核代码） | - | - |
| 9 | avg_pool_grad | 跳过（仅含apt.cpp包装） | - | - |
| 10 | avg_pool_v2 | 跳过（仅含apt.cpp包装） | - | - |
| 11 | avg_pool_v2_grad | 跳过（仅含arch35内核代码） | - | - |
| 12 | avg_pool3_d | 已扫描 | **中风险** | int64_t→int32_t 类型窄化 |
| 13 | avg_pool3_d_grad | 已扫描 | 无风险 | - |
| 14 | max_pool_grad | 跳过（仅含arch35内核代码） | - | - |
| 15 | max_pool_grad_with_argmax | 跳过（仅含arch35内核代码） | - | - |
| 16 | max_pool_grad_with_argmax_v3 | 跳过（仅含arch35内核代码） | - | - |
| 17 | max_pool_v2 | 跳过（仅含apt.cpp包装） | - | - |
| 18 | max_pool_v3 | 跳过（仅含arch35内核代码） | - | - |
| 19 | max_pool_with_argmax | 跳过（仅含arch35内核代码） | - | - |
| 20 | max_pool_with_argmax_v3 | 跳过（仅含arch35内核代码） | - | - |
| 21 | max_pool3_d | 跳过（仅含apt.cpp包装） | - | - |
| 22 | max_pool3d_grad | 跳过（仅含arch35内核代码） | - | - |
| 23 | max_pool3d_grad_with_argmax | 已扫描 | 无风险 | - |
| 24 | max_pool3d_with_argmax_v2 | 已扫描 | **高风险** | uint64_t→uint32_t 类型窄化 |
| 25 | pool_3d_common | 已扫描 | 无风险 | - |
| 26 | pool_grad_common | 跳过（仅含arch35内核代码） | - | - |

### 统计

| 类别 | 数量 |
|------|------|
| 总扫描对象 | 26 |
| 实际扫描（有非arch35内核代码） | 9 |
| 跳过（仅含arch35/apt.cpp） | 17 |
| 有风险 | 4 |
| 无风险 | 5 |

---

## 二、跳过算子清单（快速说明）

以下算子仅包含 arch35 内核代码或仅有 apt.cpp 包装文件，不纳入本次扫描范围：

| 算子 | op_kernel 内容 | 说明 |
|------|---------------|------|
| adaptive_avg_pool2d | arch35/ + adaptive_avg_pool2d_apt.cpp | 仅 arch35 内核实现 |
| adaptive_pool3d_common | arch35/ | 公共库，仅 arch35 内核模板 |
| avg_pool | arch35/ + avg_pool_apt.cpp | 仅 arch35 内核实现 |
| avg_pool_grad | avg_pool_grad_apt.cpp | 仅 apt.cpp 包装 |
| avg_pool_v2 | avg_pool_v2_apt.cpp | 仅 apt.cpp 包装 |
| avg_pool_v2_grad | arch35/ + avg_pool_v2_grad_apt.cpp | 仅 arch35 内核实现 |
| max_pool_grad | arch35/ + max_pool_grad.cpp | 仅 arch35 内核实现 |
| max_pool_grad_with_argmax | 引用 ../pool_grad_common/arch35/ | 仅 arch35 内核实现 |
| max_pool_grad_with_argmax_v3 | 引用 ./arch35/ + ../pool_grad_common/arch35/ | 仅 arch35 内核实现 |
| max_pool_v2 | max_pool_v2_apt.cpp (引用 max_pool_v3/arch35/) | 仅 arch35 内核实现 |
| max_pool_v3 | arch35/ + max_pool_v3_apt.cpp | 仅 arch35 内核实现 |
| max_pool_with_argmax | arch35/ + max_pool_with_argmax.cpp | 仅 arch35 内核实现 |
| max_pool_with_argmax_v3 | arch35/ + max_pool_with_argmax_v3.cpp | 仅 arch35 内核实现 |
| max_pool3_d | max_pool3_d_apt.cpp | 仅 apt.cpp 包装 |
| max_pool3d_grad | arch35/ + max_pool3d_grad.cpp | 仅 arch35 内核实现 |
| pool_grad_common | arch35/ | 公共库，仅 arch35 内核模板 |

---

## 三、无风险算子（详细审查结论）

### 3.1 adaptive_avg_pool3d

- **索引计算**: 全部使用 `int64_t` (PoolVars) 和 `uint64_t` (TilingData)
- **shape 乘积**: `int64_t DiHiWi = Di * Hi * Wi`，乘法也在 int64_t 范围内
- **Tiling 到 Kernel 一致性**: TilingData 使用 `uint64_t` globalShapes，Kernel 使用 `int64_t` PoolVars，转换安全

### 3.2 adaptive_avg_pool3d_grad

- **索引计算**: `start_index()`/`end_index()` 入参和返回值均为 `uint64_t`
- **Kernel 成员变量**: `istartD, iendD, kD, istartH, iendH, kH, istartW, iendW, kW` 均为 `uint64_t`
- **GM 地址计算**: `(kd * inHeight * inWidth + kh * inWidth + kw) * ncNum` 使用 uint64_t 乘法
- **nc_large_float.h**: 全部使用 uint64_t 进行偏移计算

### 3.3 adaptive_max_pool3d_grad

- **Tiling 数据**: `AdaptiveMaxPool3dTilingData` 全部使用 `uint64_t` 字段
- **Kernel 基础类型**: `inN/c/Di/Hi/Wi/Do/Ho/Wo/DiHiWi` 等均为 `int64_t`
- **Shared Scatter 模板**: `pool_3d_common/arch32/max_pool3d_grad_scatter_base_template.h` 全线 uint64_t
- **无类型窄化**: 索引计算链全线使用宽类型

### 3.4 avg_pool3_d_grad

- **Tiling 数据**: 使用 `uint64_t` 和 `int64_t` 混合定义
- **Kernel 变量**: `ncNum, ncAlign, Di, Hi, Wi, DiHiWi` 等均为 `int64_t`
- **GM 偏移**: `dstOffset = nCopyi * DiHiWi + dCopyi * HiWi` 使用 int64_t 乘法

### 3.5 max_pool3d_grad_with_argmax

- **Tiling 数据**: `MaxPool3DWithArgmaxV2TilingData` 全部 `uint64_t`
- **Base Kernel**: `hwInputSize`, `inputSize`, `outSize` 等均为 `uint64_t`
- **安全**: 全线无类型窄化问题

### 3.6 pool_3d_common (arch32)

- **scatter_base_template.h**: `TilingParamsCommon` 全部 uint64_t，`BlockParamsCommon` 全部 uint64_t
- **scatter_unified.h**: GM 偏移计算使用 uint64_t
- **scatter_overlap_unified.h**: GM 偏移计算使用 uint64_t
- **memory_optimized_utils.h**: 维度变量使用 int64_t
- **安全**: 全线无类型窄化问题

---

## 四、风险算子详细分析

### 4.1 adaptive_max_pool3d（高风险）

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

以及 ProcessSmallPoolH/ProcessSmallPoolD/ProcessSmallPool（第 459-463 行）中存在相同的 int32_t 窄化模式。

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

### 4.2 avg_pool3_d（中风险）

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

**额外检查**: 同算子 BigKernel/ReduceD/MultiW/SplitC/SplitW 模式均使用 int64_t 进行索引计算，无溢出风险。仅 Normal 模式存在此问题。

---

### 4.3 max_pool3d_with_argmax_v2（高风险）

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

**补充分析 - splitd/splith/splitw/nosplit 文件**:

各分片 kernel 中使用 `uint32_t` 存储 inputOffset/outputOffset，计算涉及 `this->inputSize` 和 `this->outSize`（来自 Base 类的 uint32_t 成员）。当 Base 类中的 `inputSize`/`outSize` 溢出后，所有分片模式均受影响：

```cpp
// splitd.h / splith.h / splitw.h / nosplit.h 中相同模式:
uint32_t inputOffset = b * this->inputSize + (d >= this->pD ? d - this->pD : 0) * this->hwInputSize + ...;
uint32_t outputOffset = b * this->outSize + dOut * hwOut + ...;
```

---

### 4.4 adaptive_max_pool2d（中风险）⭐ 新增

**风险文件**: `pooling/adaptive_max_pool2d/op_kernel/arch35/adaptive_max_pool2d_simt.h`

> **注意**: 本算子是唯一未排除 arch35 路径的算子（按用户要求）。

**问题 A - int64_t Tiling→int32_t/uint32_t Kernel 窄化**（第 185-190 行）:

```cpp
DIV_T hw = tilingData_->Ho * tilingData_->Wo;              // DIV_T = uint32_t, 入参 int64_t
FORMAT_T totalSize = hw * tilingData_->N * tilingData_->C; // FORMAT_T = int32_t
FORMAT_T ncSize = tilingData_->Hi * tilingData_->Wi;        // FORMAT_T = int32_t
```

`AdaptiveMaxPool2dTilingData` 中所有维度字段（N, C, Hi, Wi, Ho, Wo）均为 `int64_t`，但 kernel 中使用 `int32_t`/`uint32_t` 接收。Kernel 实例化模板参数为 `int32_t, uint32_t`：

```cpp
AdaptiveMaxPool2DSimt<DTYPE_X, DTYPE_INDICES, int32_t, uint32_t> op(...);
```

**问题 B - startIndexNoMagic/endIndexNoMagic 返回类型窄化**（第 55-63 行）:

```cpp
template <typename DIV_T>
__simt_callee__ ... inline static DIV_T startIndexNoMagic(DIV_T a, DIV_T b, DIV_T c) {
    uint64_t x = static_cast<uint64_t>(a);
    uint64_t y = static_cast<uint64_t>(b);
    uint64_t z = static_cast<uint64_t>(c);
    return static_cast<uint32_t>((x / y) * z + ((x % y) * z) / y);
}

template <typename DIV_T>
__simt_callee__ ... inline static DIV_T endIndexNoMagic(DIV_T a, DIV_T b, DIV_T c) {
    uint64_t x = static_cast<uint64_t>(a);
    uint64_t y = static_cast<uint64_t>(b);
    uint64_t z = static_cast<uint64_t>(c);
    return static_cast<uint32_t>(1 + ((x + 1) * z - 1) / y);
}
```

中间计算使用 `uint64_t` 保护乘法溢出，但返回值被截断为 `uint32_t`（DIV_T = uint32_t）。

**触发条件分析**:

- `totalSize = Ho * Wo * N * C`: N×C 通常≤数千，但 Ho×Wo 可能较大。当 Ho×Wo > UINT32_MAX / (N×C) 时溢出。
- `ncSize = Hi * Wi`: 输入单通道空间尺寸，当 Hi×Wi > INT32_MAX (2.14×10⁹) 时溢出。
- `startIndexNoMagic`/`endIndexNoMagic` 返回值截断: 当中间计算结果 > UINT32_MAX 时溢出。

| 场景 | Hi | Wi | ncSize | 溢出风险 |
|------|-----|-----|--------|----------|
| 4K 图像 | 2160 | 3840 | 8,294,400 | 无 |
| 极限 2D | 46340 | 46340 | 2.14×10⁹ | 临界 |
| 极限 2D | 50000 | 50000 | 2.5×10⁹ | **溢出** |

---

## 五、风险等级定义

| 等级 | 定义 |
|------|------|
| 无风险 | 全线使用 int64_t/uint64_t，无类型窄化，无乘法链溢出隐患 |
| 低风险 | 存在 uint32_t→int32_t 窄化，但触发需要极端非现实输入 |
| 中风险 | int64_t→int32_t 窄化，触发条件在硬件演进后可达到 |
| 高风险 | 多处类型窄化，或 uint64_t→uint32_t 窄化在全量尺寸计算中 |

---

## 六、总结

本次扫描覆盖 pool 目录下全部 26 个算子/公共库，其中：

- **9 个有非 arch35 内核代码**，实际扫描
- **17 个仅含 arch35/apt.cpp**，跳过扫描
- **5 个算子无风险**：adaptive_avg_pool3d, adaptive_avg_pool3d_grad, adaptive_max_pool3d_grad, avg_pool3_d_grad, max_pool3d_grad_with_argmax
- **1 个公共库无风险**：pool_3d_common (arch32)
- **4 个算子存在溢出风险**：
  - **adaptive_max_pool3d** (SmallPool): int64_t→int32_t 窄化，高风险
  - **avg_pool3_d** (Normal): int64_t→int32_t 窄化，中风险
  - **max_pool3d_with_argmax_v2**: uint64_t→uint32_t 窄化（全量尺寸）+ int64_t→int32_t 窄化，高风险
  - **adaptive_max_pool2d** (arch35 SIMT): int64_t→int32_t/uint32_t 窄化，中风险 ⭐ 新增