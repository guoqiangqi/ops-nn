# renorm 算子详细设计文档

## spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 说明 |
|-----------|-------------|------|
| dtype_policy.supported_combinations | Kernel 模板 dtype 分支 | FP32/FP16/BF16 三路分支，中间累加 FP32 |
| outputs[].shape_rule (out.shape = self.shape) | Tiling shape 一致 | 输出与输入同 shape |
| numerical_tolerance.per_dtype | 精度策略 §4 | FP32=2^-14, FP16=2^-11, BF16=2^-9 |
| boundary_conditions | 测试设计 TEST.md §边界用例 | rank=0→报错、空tensor→返回空等 |
| extreme_inputs | 测试设计 TEST.md §极端用例 | NaN/Inf/全零/上溢边界 |
| math_semantics.formula | Kernel 计算流程 §3 | Abs→Power→ReduceSum→Root→Scale→Mul |
| numerical_stability.techniques (AP-007) | 精度策略 §4 | fp16/bf16 输入时中间计算升精度到 fp32 |
| composition.primitives | Kernel 计算流程 §3 | 与 composition DAG 一致 |

## 1. 算子分类与设计思路

renorm 属于 **Reduction + FusedComposite** 算子（reduction_composite），核心流程：
1. 沿 dim 维度切片获取子张量（dim 为保留轴/切片轴）
2. 对每个子张量计算 p-范数（归约发生在 dim 以外的所有轴上）
3. 比较范数与 maxNorm，计算缩放因子（Elementwise）
4. 逐元素乘缩放因子（Elementwise）

**关键理解**：`dim` 是保留轴（切片轴），归约发生在所有其他轴上。
- 例如 shape=[2,3,4]，dim=1 时：3个子张量（沿 dim=1 切片），每个子张量 shape=[2,4]
- 每个子张量的 p-范数是对 [2,4] 的所有 8 个元素做归约
- 因此归约是多轴归约（所有非 dim 轴）

**关键约束**：dim 轴可跨核切分（每个子张量独立处理）；归约轴（非 dim 轴）不可跨核切分。

## 1.1 数据布局模式与性能分析

renorm 的归约发生在所有非 dim 轴上，根据 dim 的位置，数据布局分为三种模式：

### AR 模式（dim = 最外层，归约轴在内层）

```
示例：shape = [N, H, W], dim = 0
子张量个数 = N，每个子张量 shape = [H, W]
归约轴 = H, W（内层，连续存储）
```

**性能特征**：
| 子张量规模 | 性能分析 | 优化策略 |
|-----------|----------|---------|
| 极小 (H*W ≤ 8) | 单次 Vector API 无法填满对齐要求；归约开销占比高 | 批处理模式：合并多个子张量为一个 tile |
| 适中 (8 < H*W ≤ UB容量) | 子张量可一次装入 UB；AR 模式下内层连续，归约效率高 | 单次处理模式：每个子张量一次完成 |
| 极大 (H*W > UB容量) | 子张量需分 chunk；但内层连续，DataCopy 效率高 | 分 chunk 模式：沿 H*W 切分 chunk |

**AR 优势**：归约轴在内存连续方向，ReduceSum/ReduceMax 效率最高

### RA 模式（dim = 最内层，归约轴在外层）

```
示例：shape = [H, W, N], dim = -1 (dim=2)
子张量个数 = N，每个子张量 shape = [H, W]
归约轴 = H, W（外层，非连续存储：每行之间有 stride）
```

**性能特征**：
| 子张量规模 | 性能分析 | 优化策略 |
|-----------|----------|---------|
| 极小 (H*W ≤ 8) | 子张量虽小但非连续，DataCopy 需 stride | 批处理模式：沿 dim 轴连续合并多个子张量 |
| 适中 | 子张量需按 stride 分行加载；每行连续但行间有间隔 | 行级处理：逐行加载+归约，行内连续处理 |
| 极大 | 大量非连续数据加载，性能瓶颈在 DataCopy | 优先 Transpose 到 AR 格式后处理；或分行 chunk |

**RA 挑战**：归约轴非连续，需 stride 访存；对大 shape 建议先 transpose

### A1RA0 模式（dim 在中间，归约轴分布在两侧）

```
示例：shape = [H, N, W], dim = 1
子张量个数 = N，每个子张量 shape = [H, W]
归约轴 = H（外层, stride） + W（内层, 连续）
```

**性能特征**：
| 子张量规模 | 性能分析 | 优化策略 |
|-----------|----------|---------|
| 极小 (H*W ≤ 8) | 两侧归约，数据非完全连续 | 批处理模式：沿 dim 轴合并子张量 |
| 适中 | H 部分需 stride，W 部分连续；混合访存模式 | 分行处理：H 行逐行加载，W 维连续归约 |
| 极大 | 两侧都有大量数据，非连续部分成为瓶颈 | 优先 Transpose 到 AR 格式；或分层 chunk |

**A1RA0 挑战**：归约轴分布在 dim 两侧，一半连续一半非连续

### 各模式性能优化建议汇总

| 模式 | 最优 shape | 最差 shape | 核心优化 |
|------|-----------|-----------|---------|
| AR (dim=0) | [小N, 大H*W] | [大N, 极小H*W] | 子张量小时批处理；大时单次/分chunk |
| RA (dim=last) | [大H*W, 小N] | [极小H*W, 大N] | 批处理沿 dim 连续合并；大时 transpose |
| A1RA0 (dim=mid) | [小H, 中N, 大W] | [大H, 大N, 极小W] | 批处理+分行；大时 transpose 到 AR |

## 2. Tiling 策略

### 2.1 多核切分

```
输入 shape = [D0, D1, ..., D_dim, ..., Dn]
dim = 保留轴（切片轴），沿此轴切片获取子张量
归约轴 = 所有非 dim 轴
子张量元素数 = totalElements / shape[dim]（即所有非 dim 轴的元素乘积）
子张量个数 = shape[dim]（沿 dim 切片个数）

多核切分策略：沿 dim 轴切分
- 每核处理 shape[dim] / num_cores 个子张量
- 每个子张量（包含所有非 dim 轴的元素）由单个核独立完成归约
- 确保同一子张量的归约不跨核切分
```

**TilingKey 设计**：

| TilingKey | 场景 | 说明 |
|-----------|------|------|
| 0 | p > 0 且 p != inf，子张量小（批处理模式） | A1大A0小，多个子张量合并为 tile 批量处理 |
| 1 | p > 0 且 p != inf，子张量大（分 chunk 模式） | A0大A1小，子张量需分 chunk 归约 |
| 2 | p > 0 且 p != inf，子张量适中（单次处理） | A0和A1均适中，子张量一次装入 UB |
| 3 | p = 0 | 统计非零值个数（0-范数） |
| 4 | p = inf | 取绝对值最大值（inf-范数） |
| 5 | maxNorm = 0 | 直接输出全零，无需计算范数 |

### 2.2 UB 切分

**A5 (dav-3510) UB 容量**: 248KB ≈ 248000 字节

**Buffer 规划**（以 FP32 为例，每个元素 4 字节）：

| Buffer | 用途 | 大小 | 说明 |
|--------|------|------|------|
| inQueueX | 输入数据 | tile_elem * sizeof(dtype) | Double Buffer |
| tmpBufAbs | abs(x) 结果 | tile_elem * sizeof(fp32) | 中间计算 |
| tmpBufPow | |x|^p 结果 | tile_elem * sizeof(fp32) | 中间计算 |
| normBuf | 归约后范数 | slice_count * sizeof(fp32) | 每个子张量一个范数值（slice_count = shape[dim]） |
| scaleBuf | 缩放因子 | slice_count * sizeof(fp32) | 每个子张量一个缩放值 |
| outQueueY | 输出数据 | tile_elem * sizeof(dtype) | Double Buffer |

**tile_elem 计算**：
```
UB 总容量 = 248KB
预留空间 = ~8KB (normBuf + scaleBuf + 临时)
可用空间 ≈ 240KB

FP32 场景：tile_elem ≈ 240KB / (4 * 4) ≈ 15000 元素（4个fp32 buffer）
FP16 场景：tile_elem ≈ 240KB / (2 * 2 + 4 * 2) ≈ 20000 元素（输入输出fp16，中间fp32）
```

### 2.3 UB 切分 - 分 chunk 处理大 shape

当子张量元素数 > tile_elem 时，需分 chunk 处理（子张量包含所有非 dim 轴的元素）：
1. 第一轮：加载 chunk_size 个元素（沿子张量的非 dim 轴切分），计算 |x|^p 并部分归约
2. 中间轮：累加到归约结果
3. 最后一轮：计算 root + scale + 乘法

**chunk 大小 = min(子张量元素数, tile_elem)**

## 3. Kernel 计算流程

### 3.1 主流程 (p > 0, p != inf)

```
Phase 1: 计算范数（对每个子张量做多轴归约）
  for each sub-tensor (slice along dim):
    norm_partial = 0.0
    for each chunk of sub-tensor elements:
      Copy GM → UB: input_chunk (子张量的一块数据)
      Abs(input_chunk) → tmpBufAbs
      Cast(fp32 if needed) → tmpBufAbs_fp32
      Power(tmpBufAbs_fp32, p) → tmpBufPow
      ReduceSum(tmpBufPow) → chunk_partial (单块内的 |x|^p 之和)
      累加 chunk_partial 到 norm_partial

    norm = Power(norm_partial, 1/p) → normBuf[sub_idx]

Phase 2: 计算缩放因子
  Compare(normBuf > maxNorm) → maskBuf
  Div(maxNorm, Max(normBuf, eps)) → scaleBuf_over
  Set(scaleBuf_not_over = 1.0)
  Select(mask, scaleBuf_over, scaleBuf_not_over) → scaleBuf

Phase 3: 逐元素乘缩放因子
  for each sub-tensor:
    for each chunk:
      Copy GM → UB: input_chunk
      Broadcast(scaleBuf[sub_idx] → scale_per_elem)
      Mul(input_chunk, scale_per_elem) → outBuf
      Cast(original dtype if needed) → outBuf
      Copy UB → GM: output_chunk
```

### 3.2 p = 0 流程（0-范数）

```
Phase 1: 统计非零值个数（对每个子张量做多轴归约）
  for each sub-tensor (slice along dim):
    count = 0
    for each chunk of sub-tensor elements:
      Copy GM → UB: input_chunk
      Compare(input_chunk != 0) → nonzero_mask
      ReduceSum(nonzero_mask) → chunk_count
      累加 chunk_count 到 count

    normBuf[sub_idx] = count

Phase 2/3: 同主流程，用 count 作为 norm
```

### 3.3 p = inf 流程（inf-范数）

```
Phase 1: 取绝对值最大值（对每个子张量做多轴归约）
  for each sub-tensor (slice along dim):
    max_val = -inf
    for each chunk of sub-tensor elements:
      Copy GM → UB: input_chunk
      Abs(input_chunk) → tmpBufAbs
      ReduceMax(tmpBufAbs) → chunk_max
      max_val = Max(max_val, chunk_max)

    normBuf[sub_idx] = max_val

Phase 2/3: 同主流程
```

### 3.4 maxNorm = 0 流程

```
直接 Fill(output, 0) → GM
无需计算范数
```

## 4. 精度策略

**核心原则**：中间计算在 FP32 下完成，最终结果 Cast 回原始 dtype。

| 输入 dtype | Abs | Power | ReduceSum | Root | Scale | Mul | 输出 |
|-----------|-----|-------|-----------|------|-------|-----|------|
| FP32 | FP32 | FP32 | FP32 | FP32 | FP32 | FP32 | FP32 |
| FP16 | FP32 | FP32 | FP32 | FP32 | FP32 | FP32 | FP16 |
| BF16 | FP32 | FP32 | FP32 | FP32 | FP32 | FP32 | BF16 |

**Cast 时机**：
- 输入加载后立即 Cast(fp16/bf16 → fp32)
- 最终乘法在 FP32 下完成，结果最后 Cast(fp32 → fp16/bf16)

**eps 取值**：
- FP32: 1e-12
- FP16: 1e-7（fp16 最小正常值约 6e-8）
- BF16: 1e-5（bf16 最小正常值约 9.2e-4）

## 5. 数据流设计

```
GM (input) → UB (inQueueX) → [Cast fp32] → UB (tmpBufAbs)
  → UB (tmpBufPow) → [ReduceSum partial] → UB (normBuf)
  → [Root 1/p] → UB (normBuf) → [Scale compute] → UB (scaleBuf)
  → [Broadcast + Mul] → UB (outBuf) → [Cast original dtype] → GM (output)
```

**Double Buffer 优化**：inQueueX 和 outQueueY 使用双缓冲，Phase 1 和 Phase 3 的 Copy 和计算可流水并行。

## 6. A5 架构适配

### 6.1 条件编译

```cpp
#if defined(__DAV_3510__) || defined(__DAV_3510_E3000__)
  // A5 特定实现：使用 248KB UB，高精度 Vector API
#else
  // 旧架构实现（如 dav-2201 使用 192KB UB）
#endif
```

### 6.2 A5 Vector API 选择

| 操作 | A5 API | 说明 |
|------|--------|------|
| Abs | `Abs(tmpBuf, inQueue)` | 绝对值 |
| Power | `Power(tmpBuf, inQueue, p)` | 幂运算，注意对齐要求 |
| Cast | `Cast(dst, src, dtype)` | 精度转换 |
| ReduceSum | `ReduceSum(dst, src, axis_len)` | 沿轴求和 |
| ReduceMax | `ReduceMax(dst, src, axis_len)` | 沿轴取最大值 |
| Compare | `Compare(mask, a, b, CMP_GT)` | 比较操作 |
| Div | `Div(dst, a, b)` | 除法 |
| Mul | `Mul(dst, a, b)` | 乘法 |
| Max | `Max(dst, src0, src1)` | 二元逐元素最大值（支持 BinaryRepeatParams 广播） |
| Select | `Select(dst, mask, a, b)` | 条件选择 |
| Fill | `Fill(dst, value)` | 填充常量 |
| Broadcast | `Broadcast(dst, src, shape)` | 广播 |

### 6.3 对齐要求

- A5 Vector 计算要求 32 字节对齐
- FP32: 8 元素对齐
- FP16: 16 元素对齐
- BF16: 16 元素对齐
- 非 32 字节对齐的尾部元素需单独处理（tail 处理）

## 7. op_host 设计

### 7.1 Tiling 参数结构

```cpp
struct RenormTilingData {
    int64_t totalElements;     // 输入总元素数
    int64_t dim;               // 保留维度（归一化后的正值），沿此轴切片
    int64_t sliceCount;        // 子张量个数 = shape[dim]
    int64_t subTensorElements; // 每个子张量的元素数 = totalElements / shape[dim]
    int64_t tileNum;           // 子张量内的 chunk 数
    int64_t tileLength;        // 每个 chunk 的长度
    int64_t tailLength;        // 最后一个 chunk 的尾部长度
    float    p;                // 范数幂次
    float    maxNorm;          // 最大范数值
    float    eps;              // 防除零极小值
    int32_t  tilingKey;        // 场景分支标识
    int32_t  dtype;            // 数据类型标识
    int64_t  ubSize;           // UB 大小
};
```

### 7.2 Tiling 计算逻辑

```
1. 归一化 dim（负值 → 正值）
2. 计算 sliceCount = shape[dim]
3. 计算 subTensorElements = totalElements / shape[dim]
4. 根据 dtype + UB 大小计算 tileLength
5. 计算 tileNum = ceil(subTensorElements / tileLength)
6. 计算 tailLength = subTensorElements - (tileNum - 1) * tileLength
7. 根据 p / maxNorm 确定 tilingKey
8. 根据 dtype 确定 eps
```

### 7.3 GetWorkspaceSize

- 检查参数有效性（空指针、dtype、shape、dim范围、p>=0、maxNorm>=0）
- 调用 Tiling 计算逻辑生成 TilingData
- 计算 workspace 大小（normBuf + scaleBuf 在 GM 上的大小）
- 返回 workspaceSize 和 executor

## 8. op_api 设计

### 8.1 aclnnRenormGetWorkspaceSize

```cpp
aclnnStatus aclnnRenormGetWorkspaceSize(
    const aclTensor* self,
    const aclScalar* p,
    int64_t          dim,
    const aclScalar* maxNorm,
    aclTensor*       out,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
{
    // 参数校验
    // Tiling 计算
    // workspace 计算
    // executor 构建
}
```

### 8.2 aclnnInplaceRenormGetWorkspaceSize

```cpp
aclnnStatus aclnnInplaceRenormGetWorkspaceSize(
    aclTensor*       selfRef,
    const aclScalar* p,
    int64_t          dim,
    const aclScalar* maxNorm,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
{
    // 与 aclnnRenorm 相同，selfRef 同时作为输入和输出
}
```

## 9. 非连续 Tensor 处理

- 非连续 Tensor 在 op_host 中按 strides 重新计算数据偏移
- Kernel 中按 strides 逐元素访问，或先 Copy 到连续临时 buffer 再计算
- 建议：小 shape 非连续 → 按 strides 直接访问；大 shape 非连续 → 先连续化再计算
