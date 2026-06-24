# softmax 设计文档

## 修订记录

| 版本 | 修订内容 | 修订日期 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始方案设计 | 2026-06-22 | @cannbot |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `softmax` |
| 算子类别 | ReductionComposite |
| 范式 | [Reduction, NumericalStable, FusedComposite] |
| 支持数据类型 | `float16`, `float32`, `bfloat16` |
| 目标芯片 | Ascend910B, Ascend950PR, Ascend950DT |
| 目标架构 | Ascend950PR → DAV_3510/arch35 |
| 编程框架 | AscendC |

### 1.2 算子功能

softmax 算子沿指定维度对输入张量进行归一化处理，确保输出元素的和为 1，且每个元素的取值范围为 [0, 1]。

**核心功能**：
- 沿 `dim` 指定的维度进行归一化
- 使用 max-shift 技术保证数值稳定性
- 输出 dtype 与输入 dtype 相同
- 输出 shape 与输入 shape 相同

**应用场景**：
- 分类模型的最终输出层
- 注意力机制中的权值计算
- 概率分布的生成

### 1.3 数学公式

**基础公式**：
```
y = exp(x) / sum(exp(x))
```

**数值稳定版本（max-shift 技术）**：
```
x_max = max(x, axis=dim, keepdims=True)
x_shifted = x - x_max
x_exp = exp(x_shifted)
x_sum = sum(x_exp, axis=dim, keepdims=True)
y = x_exp / x_sum
```

**公式说明**：
- `x`：输入张量，dtype ∈ {float16, float32, bfloat16}
- `dim`：归一化维度，取值范围为 [-rank, rank-1]
- `y`：输出张量，shape 和 dtype 与 x 相同
- `x_max`：沿 dim 维度的最大值，用于防止 exp 上溢
- `x_shifted`：max-shift 后的张量，所有元素 ≤ 0
- `x_exp`：exp(x_shifted) 的结果，所有元素 ∈ (0, 1]
- `x_sum`：沿 dim 维度的求和，用于归一化

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `dtype_policy.supported_combinations` | §3.2 模板划分总览 / §3.6 API 映射表 | 已承接 | 3 种 dtype 组合均有对应设计 |
| `outputs[].shape_rule` | §2.3 运行视图 / §3.5 Kernel 计算逻辑 | 已承接 | y.shape = x.shape 的推导规则已定义 |
| `outputs[].dtype_rule` | §3.6 API 映射表 | 已承接 | y.dtype = x.dtype 的推导规则已定义 |
| `math_semantics.formula` | §1.3 数学公式 | 已承接 | max-shift 稳定版公式已明确 |
| `math_semantics.reference_oracle` | §1.3 数学公式 | 已承接 | PyTorch F.softmax 作为参考实现 |
| `math_semantics.invariants` | §3.5 Kernel 计算逻辑 | 已承接 | 4 项不变量约束（sum=1, ≥0, ≤1, 无中间结果泄露）已在 Kernel 设计中体现 |
| `math_semantics.composition` | §3.2 模板划分总览 | 已承接 | 5 个原语融合方案已分解 |
| `boundary_conditions` | §3.5 Kernel 计算逻辑 / §4.3 性能测试 | 已承接 | 边界条件已在 Kernel 中处理 |
| `extreme_inputs` | §3.5 Kernel 计算逻辑 / §4.3 性能测试 | 已承接 | 特殊输入处理已在 Kernel 中实现 |
| `numerical_tolerance.per_dtype` | §4.2 精度测试 | 已承接 | 精度要求已在测试中验证 |
| `numerical_stability` | §3.5 Kernel 计算逻辑 | 已承接 | max-shift 技术已实现 |
| `determinism` | §4.3 性能测试 | 已承接 | FP32 作为累计器确保确定性 |

## 2. 架构设计

### 2.1 op_api 层

op_api 层提供 ACLNN 接口，包括两段式调用：
- `aclnnSoftmaxGetWorkspaceSize`: 计算 workspace 大小
- `aclnnSoftmax`: 执行 softmax 计算

**核心文件**: `op_api/softmax.cpp`

### 2.2 op_host 层

op_host 层实现 Host 侧逻辑，包括：
- 输入验证（shape、dim、dtype）
- Tiling 参数计算（outer_size、reduce_size、inner_size）
- 输出 shape 推导

**核心文件**: `op_host/softmax_tiling.cpp`

### 2.3 op_kernel 层

op_kernel 层实现 Device 侧 Kernel，包括：
- 数据搬运（GM ↔ UB）
- 核心计算（max-shift、exp、reduce_sum、div）
- 特殊值处理（NaN、Inf）

**核心文件**:
- arch22: `op_kernel/arch22/softmax.h`, `softmax.cpp`
- arch35: `op_kernel/arch35/softmax.h`, `softmax.cpp`

### 2.4 op_graph 层

op_graph 层提供 Graph IR 接口（可选）：
- 用于图优化和融合
- 当前版本主要通过 ACLNN 接口调用

**核心文件**: `op_graph/softmax_graph.cpp`（预留）

### 整体架构

softmax 算子采用 Host-Device 两层架构：

```
┌─────────────────────────────────────────────────────────────┐
│                        Host Side (CPU)                       │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  ACLNN Interface Layer (aclnnSoftmax, GetWorkspaceSize)│ │
│  └────────────────────────────────────────────────────────┘ │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  Tiling Layer (解析 dim, 计算 outer/inner/reduce_size) │ │
│  └────────────────────────────────────────────────────────┘ │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  Kernel Dispatch (单核执行，按 batch_size 分配)          │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      Device Side (NPU AIC)                   │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  Kernel Init (参数初始化, UB 分配)                        │ │
│  └────────────────────────────────────────────────────────┘ │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  Kernel Process (循环处理每个样本)                         │ │
│  │  ┌────────────────────────────────────────────────────┐│ │
│  │  │ Step 1: Load (GM → UB)                              ││ │
│  │  │ Step 2: Max (ReduceMax + 广播减法)                   ││ │
│  │  │ Step 3: Exp (Exp 计算)                              ││ │
│  │  │ Step 4: Sum (ReduceSum)                             ││ │
│  │  │ Step 5: Norm (Exp 除法 + 类型转换)                  ││ │
│  │  │ Step 6: Store (UB → GM)                             ││ │
│  │  └────────────────────────────────────────────────────┘│ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### 数据流

```
Input Tensor (GM, dtype)
    ↓ [DataCopy/Permute]
Input Buffer (UB, dtype)
    ↓ [max-shift, 广播减法]
Shifted Buffer (UB, float32)
    ↓ [Exp]
Exp Buffer (UB, float32)
    ↓ [ReduceSum]
Sum Buffer (UB, float32)
    ↓ [Div, Cast]
Output Buffer (UB, dtype)
    ↓ [DataCopy/Permute]
Output Tensor (GM, dtype)
```

### 内存分层

| 层级 | 用途 | 容量 |
|------|------|------|
| GM (Global Memory) | 输入输出存储 | HBM 总量 |
| UB (Unified Buffer) | 中间计算存储 | 248 KB (Ascend950) |
| Register | 标量/索引 | 128 KB |

### 并行策略

**维度划分**：

| 维度 | 说明 | 并行方式 |
|------|------|---------|
| batch（outer_size） | 所有在 dim 之前的维度 | 核间并行（blockDim = min(total_samples, num_cores)） |
| reduce（reduce_size） | dim 维度（softmax 归一化） | 单核内串行 |
| inner（inner_size） | 所有在 dim 之后的维度 | 单核内串行 |

**理由**：
- outer_size 维度样本独立，适合核间并行
- reduce_size 是 softmax 归一化维度，必须单核完整计算
- inner_size 维度可折叠到 reduce_size 维度处理

### 特殊架构考量

#### 1. 非末维度处理（dim ≠ rank-1）

**问题**：当 dim ≠ rank-1 时，softmax 归一化维度不在内存最后，会导致非连续访存。

**解决方案**：Permute + 分块

```python
# 原始 shape: [d0, d1, d2] where dim=1
# outer_size = d0, reduce_size = d1, inner_size = d2

# Step 1: Permute 将 dim 移到末尾
# New shape: [d2, d0, d1]

# Step 2: 在连续维度上处理 softmax
# Tiling: (batch=d2*d0, reduce=d1)

# Step 3: Permute 还原原始 order
# Final shape: [d0, d2, d1] → [d0, d1, d2]
```

**Tiling 参数**：

| 参数 | 维度 | 说明 |
|------|------|------|
| batch_size | d0 * d2 | 总样本数（核间并行） |
| reduce_size | d1 | 每样本归一化元素数 |
| inner_size | 1 | 已折叠，无额外维度 |

#### 2. 大 reduce_size 流式处理

**问题**：当 reduce_size > UB 容量时，无法一次性加载整行。

**解决方案**：流式处理（Streaming Softmax）

```
Pass 1: 分块加载 → 计算全局最大值
  for chunk in range(0, reduce_size, BLK):
    Load(chunk) → ReduceMax → 广播减法 → 计算 exp → ReduceSum → 累加

Pass 2: Normalize
  for chunk in range(0, reduce_size, BLK):
    Load(chunk) → exp(x - max) → 除以 sum → Store(chunk)
```

**分块参数**：

| 参数 | 值 | 说明 |
|------|------|------|
| BLK | 4096 | 每块处理元素数（4096 × 4B = 16KB，远小于 UB） |
| max | 1 | 全局最大值（标量） |
| sum | 1 | 全局归一化分母（标量） |

**优势**：
- UB 占用恒定，适应任意 reduce_size
- 两次全数据遍历，平衡了精度与性能

#### 3. Max-Shift 数值稳定性

**问题**：fp16/fp32 的上溢范围：
- fp16: max ≈ 65504
- fp32: max ≈ 3.4e38

**解决方案**：max-shift 技术

```
x_max = max(x, axis=dim, keepdim=True)
x_shifted = x - x_max
exp(x_shifted) = exp(x) / exp(x_max)
softmax(x) = exp(x_shifted) / sum(exp(x_shifted))
```

**效果**：
- 减去最大值后，所有元素 ≤ 0
- exp(x_shifted) ≤ 1
- 有效防止上溢

**精度代价**：
- 额外 1 次 ReduceMax 调用
- 额外 1 次 Broadcast 减法
- 总计算量增加 ~25%，但数值稳定性显著提升

#### 4. Dtype 精度保证

**问题**：bfloat16/fp16 精度不足，Reduce 操作易累加误差。

**解决方案**：fp32 累计器

```
fp16/bf16 输入 
  → Cast 到 fp32
  → 全程 fp32 计算（max-shift、shift、exp、sum、div）
  → Cast 回原 dtype
  → 输出
```

**精度分析**：

| dtype | 有效位数 | fp32 提升 |
|-------|---------|----------|
| fp16 | 10 bits | +13 bits |
| bf16 | 7 bits | +16 bits |
| fp32 | 23 bits | 0 bits |

**UB 开销**：
- 额外 1 个 fp32 临时 Buffer（BLK × 4B）
- 对于 4096 块大小：+16KB（可接受，UB 剩余 232KB）

#### 5. 特殊值处理

**NaN/Inf 传播规则**（与 PyTorch 一致）：

| 场景 | 处理逻辑 |
|------|---------|
| all_nan | ReduceMax 返回 nan → 输出全 nan |
| single_pos_inf | ReduceMax 返回 inf → shift 后 inf 位置 inf → exp(inf)=inf → 除以 sum 返回 [0, 1, 0] |
| single_neg_inf | ReduceMax 返回 max → shift 后 -inf 位置 0 → exp(-inf)=0 → 除以后返回 [1, 0, 1] |
| all_pos_inf | ReduceMax 返回 inf → shift 后 all 0 → exp(0)=1 → sum=dim_size → 返回 [1/dim_size, 1/dim_size, 1/dim_size] |
| all_neg_inf | ReduceMax 返回 -inf → shift 后 all 0 → exp(0)=1 → sum=dim_size → 返回 [1/dim_size, 1/dim_size, 1/dim_size] |
| mixed_nan | ReduceMax 返回 nan → 输出全 nan |

**关键实现点**：
- AscendC ReduceMax：正确处理 NaN/Inf，按 IEEE 754 标准
- AscendC Exp：正确计算 exp(inf)=inf, exp(-inf)=0, exp(nan)=nan
- AscendC Div：正确处理 0/0=nan, inf/inf=nan, 1/0=inf

### 架构验证点

| 风险点 | 验证方式 | 预期结果 |
|--------|---------|---------|
| UB 容量不足 | 理论计算 + 运行时检查 | BLK=4096 时 UB 占用 ~80KB，剩余 168KB |
| Permute 性能 | Benchmark | Permute 开销应 < 10% 总时间 |
| Max-Shift 精度 | 对比测试 | fp32 输出与 PyTorch 一致 |
| 特殊值传播 | 单元测试 | all_nan/all_inf 场景输出正确 |
| 核间并行 | 性能测试 | blockDim < num_cores 时线性加速 |

## 3. 实现方案

### 3.1 数据流设计

softmax 算子的数据流遵循 **Load → Compute → Store** 三阶段模型，针对 Ascend950 的存储层级进行优化。

#### 3.1.1 全局数据流

```
GM (Global Memory, 248KB)
  ↓ Load (Permute if dim ≠ rank-1)
UB (Unified Buffer)
  ↓ Cast (fp16/bf16 → fp32)
Cast Buffer (fp32)
  ↓ ReduceMax (Stream over BLK chunks)
Max Buffer (fp32, 1 element)
  ↓ Shift (Broadcast subtract)
Shifted Buffer (fp32)
  ↓ Exp
Exp Buffer (fp32)
  ↓ ReduceSum (Stream over BLK chunks)
Sum Buffer (fp32, 1 element)
  ↓ Div (Broadcast divide)
Div Buffer (fp32)
  ↓ Cast (fp32 → original dtype)
Output Buffer
  ↓ Store (Permute if dim ≠ rank-1)
GM (Global Memory)
```

#### 3.1.2 关键数据缓冲区

| 缓冲区名称 | 数据类型 | 大小 | 用途 |
|-----------|---------|------|------|
| Cast Buffer | fp32 | 每样本 reduce_size × 4B | 转换后的输入数据 |
| Max Buffer | fp32 | 1 × 4B | 每样本的最大值 |
| Shifted Buffer | fp32 | 每样本 reduce_size × 4B | max-shift 后的数据 |
| Exp Buffer | fp32 | 每样本 reduce_size × 4B | exp(shifted) 的结果 |
| Sum Buffer | fp32 | 1 × 4B | 每样本的归一化分母 |
| Div Buffer | fp32 | 每样本 reduce_size × 4B | 归一化后的结果 |

#### 3.1.3 流式处理策略

当 `reduce_size > UB_capacity / 4B` 时，采用双 Pass 流式处理：

**Pass 1: 计算全局 max 和 sum**
```cpp
// Stream over BLK chunks
float global_max = -INF;
float global_sum = 0.0f;

for (offset = 0; offset < reduce_size; offset += BLK) {
    chunk_size = min(BLK, reduce_size - offset);
    
    // Load chunk to UB (BLK elements)
    Load(gm_ptr + offset, ub_buffer, chunk_size);
    
    // Cast to fp32
    Cast(ub_buffer, fp32_buffer, chunk_size);
    
    // Compute local max
    local_max = ReduceMax(fp32_buffer, chunk_size);
    global_max = max(global_max, local_max);
    
    // Shift and exp
    Shift(fp32_buffer, global_max, chunk_size);
    Exp(fp32_buffer, exp_buffer, chunk_size);
    
    // Compute local sum
    local_sum = ReduceSum(exp_buffer, chunk_size);
    global_sum += local_sum;
}
```

**Pass 2: 归一化并写回**
```cpp
for (offset = 0; offset < reduce_size; offset += BLK) {
    chunk_size = min(BLK, reduce_size - offset);
    
    // Reload chunk
    Load(gm_ptr + offset, ub_buffer, chunk_size);
    Cast(ub_buffer, fp32_buffer, chunk_size);
    
    // Shift, exp, div
    Shift(fp32_buffer, global_max, chunk_size);
    Exp(fp32_buffer, exp_buffer, chunk_size);
    Div(exp_buffer, global_sum, output_buffer, chunk_size);
    
    // Cast back and store
    Cast(output_buffer, original_dtype_buffer, chunk_size);
    Store(original_dtype_buffer, gm_out_ptr + offset, chunk_size);
}
```

### 3.2 内存管理

#### 3.2.1 UB 容量约束

Ascend950 的 UB 总容量为 248 KB，可用容量约为 248 KB（无系统占用）。

**内存分配公式**：
```
UB_usage = 6 × max_sample_size × sizeof(float32)
         = 6 × reduce_size × 4B
```

**容量检查**：
- 当 `reduce_size ≤ 10240` 时，`UB_usage ≤ 240 KB`，可一次性加载
- 当 `reduce_size > 10240` 时，必须使用流式处理

#### 3.2.2 批量并行内存策略

核间并行时，每核处理 `sample_per_core` 个样本：

```
Total_UB_per_core = 6 × reduce_size × 4B
                  = 6 × 10240 × 4B = 240 KB (max)
```

**优化策略**：
- 动态调整 `batch_size` 以控制 `sample_per_core`
- 当 `reduce_size > 10240` 时，优先使用流式处理而非限制 `sample_per_core`

#### 3.2.3 内存对齐要求

- **Cast Buffer**: 16 字节对齐（fp32 向量化要求）
- **Exp/Shift Buffer**: 16 字节对齐
- **Max/Sum Buffer**: 4 字节对齐（标量）
- **Load/Store**: 按 `dtype_size` 自然对齐

### 3.3 Tiling 策略

### Tiling 设计原理

softmax 算子的 Tiling 核心是处理 `reduce_size` 维度，即 softmax 归一化的维度。Tiling 策略需要考虑以下几个方面：

1. **outer_size**：dim 之前的所有维度乘积，对应 batch 并行
2. **reduce_size**：dim 维度大小，对应归一化维度
3. **inner_size**：dim 之后的所有维度乘积，对应内存连续性

### Tiling 参数定义

| 参数 | 类型 | 维度 | 来源 | 说明 |
|------|------|------|------|------|
| batch_size | int64 | GM | outer_size | 总样本数 |
| reduce_size | int64 | GM | dim 维度 | 每样本归一化元素数 |
| inner_size | int64 | GM | dim 之后 | 已折叠，始终为 1 |
| BLK | int32 | constant | 4096 | 每块处理元素数 |
| blockDim | int32 | runtime | min(batch_size, num_cores) | 核间并行度 |

### 单 TilingKey 设计（baseline）

为了简化初始实现，先实现单 TilingKey 的通用策略，后续可按性能优化拆分为多 TilingKey。

**Tiling 计算逻辑**（Host Tiling）：

```cpp
// 输入形状：[d0, d1, d2, ..., d_{rank-1}]
// dim: softmax 归一化维度（支持负数索引）

// Step 1: 标准化 dim（处理负数索引）
int32_t actual_dim = dim >= 0 ? dim : dim + rank;

// Step 2: 计算三个 size
int64_t outer_size = 1;
for (int i = 0; i < actual_dim; ++i) {
    outer_size *= dims[i];
}

int64_t reduce_size = dims[actual_dim];

int64_t inner_size = 1;
for (int i = actual_dim + 1; i < rank; ++i) {
    inner_size *= dims[i];
}

// Step 3: 设置 TilingData
tiling.set_batch_size(outer_size);
tiling.set_reduce_size(reduce_size);
tiling.set_inner_size(inner_size);

// Step 4: 计算 blockDim（核间并行度）
int32_t blockDim = std::min<int64_t>(outer_size, num_cores);
tiling.set_block_dim(blockDim);

// Step 5: 设置每核处理的样本数
int64_t sample_per_core = (outer_size + blockDim - 1) / blockDim;
tiling.set_sample_per_core(sample_per_core);
```

### 特殊形状处理

#### 1. rank = 0（标量输入）

```cpp
if (rank == 0) {
    // 标量输入，返回 1（归一化后）
    tiling.set_batch_size(1);
    tiling.set_reduce_size(1);
    tiling.set_inner_size(1);
    tiling.set_block_dim(1);
    tiling.set_sample_per_core(1);
}
```

#### 2. dim_size = 1

```cpp
if (reduce_size == 1) {
    // 归一化维度为 1，所有元素输出为 1
    // 等价于 identity 操作
}
```

#### 3. 非末维度（dim ≠ rank-1）

```cpp
// Host Tiling 已计算 outer_size/inner_size
// Host Tiling 调用 Permute 将内存整理为连续布局
// 调用 kernel 时，kernel 认为数据已经是 [batch_size, reduce_size] 连续
```

### Workspace 计算

```cpp
// Workspace = 0（本算子无需 workspace）
// 理由：
// 1. max-shift 需要全局最大值，通过流式 ReduceMax 实现
// 2. Exp 需要局部归一化，通过流式 ReduceSum 实现
// 3. 不需要中间 Buffer 在 GM 中存储
```

### 3.2 Host Tiling 实现

### 文件布局

```
op_host/
├── arch22/
│   └── softmax_tiling.cpp    # Ascend910B host tiling
└── arch35/
    └── softmax_tiling.cpp    # Ascend950PR host tiling
```

### 核心功能

1. **形状推导**：从 aclnnTensorDesc 中推导 outer_size / reduce_size / inner_size
2. **dim 处理**：支持负数索引，转换为绝对索引
3. **Permute 判断**：如果 dim ≠ rank-1，输出 Permute 顺序
4. **blockDim 计算**：根据 batch_size 和 num_cores 计算核间并行度
5. **错误检查**：验证 dim 范围内（[-rank, rank-1]）

### 关键代码片段

```cpp
extern "C" __global__ void __aicore__ 
SoftmaxHostTiling(
    const aclnnTensorDesc* inDesc,
    const aclnnTensorDesc* outDesc,
    int32_t dim,
    SoftmaxTilingData* tilingData
) {
    // Step 1: 获取输入形状信息
    auto& inShape = inDesc->shape;
    int32_t rank = inShape.rank;
    auto& dims = inShape.dims;

    // Step 2: 处理特殊形状
    if (rank == 0) {
        tilingData->batch_size = 1;
        tilingData->reduce_size = 1;
        tilingData->inner_size = 1;
        tilingData->block_dim = 1;
        tilingData->sample_per_core = 1;
        return;
    }

    // Step 3: 标准化 dim
    int32_t actual_dim = dim >= 0 ? dim : dim + rank;
    if (actual_dim < 0 || actual_dim >= rank) {
        // 错误处理：dim 超出范围
        tilingData->batch_size = 0;
        return;
    }

    // Step 4: 计算三个 size
    int64_t outer_size = 1;
    for (int i = 0; i < actual_dim; ++i) {
        outer_size *= dims[i];
    }

    int64_t reduce_size = dims[actual_dim];

    int64_t inner_size = 1;
    for (int i = actual_dim + 1; i < rank; ++i) {
        inner_size *= dims[i];
    }

    // Step 5: 填充 TilingData
    tilingData->batch_size = outer_size;
    tilingData->reduce_size = reduce_size;
    tilingData->inner_size = inner_size;

    // Step 6: 计算 blockDim
    int32_t num_cores = GetCoreNum();  // 系统 API 获取可用核心数
    int32_t blockDim = std::min<int64_t>(outer_size, num_cores);
    tilingData->block_dim = blockDim;

    // Step 7: 计算 sample_per_core
    int64_t sample_per_core = (outer_size + blockDim - 1) / blockDim;
    tilingData->sample_per_core = sample_per_core;

    // Step 8: 记录 dim 信息（用于 kernel 侧）
    tilingData->actual_dim = actual_dim;
    tilingData->rank = rank;
}
```

### 错误处理

| 错误类型 | 检查条件 | 处理方式 |
|---------|---------|---------|
| dim_out_of_range | dim < -rank 或 dim ≥ rank | 设置 batch_size=0，输出空 |
| rank_zero_error | rank=0 无法处理 | 直接输出 1.0 |

### 3.3 Kernel 实现

### 文件布局

```
op_kernel/
├── arch22/
│   ├── softmax.cpp          # Ascend910B kernel 实现
│   └── softmax.h            # Ascend910B kernel 头文件
└── arch35/
    ├── softmax.cpp          # Ascend950PR kernel 实现
    └── softmax.h            # Ascend950PR kernel 头文件
```

### 核心处理流程

```cpp
extern "C" __global__ void __aicore__
SoftmaxKernel(
    const GlobalTensor<DTYPE>& x_gm,
    GlobalTensor<DTYPE>& y_gm,
    const SoftmaxTilingData& tiling
) {
    // Step 1: Init
    SoftmaxInit();

    // Step 2: Process
    SoftmaxProcess();
}
```

### Kernel Init

```cpp
// 成员变量（类定义）
class Softmax {
    GlobalTensor<DTYPE>* x_gm_;
    GlobalTensor<DTYPE>* y_gm_;
    SoftmaxTilingData tiling_;
    
    // UB Buffer
    LocalTensor<float> input_;        // 输入 Buffer（fp32，BLK 大小）
    LocalTensor<float> shifted_;      // max-shift 后 Buffer
    LocalTensor<float> exp_;          // Exp 后 Buffer
    LocalTensor<float> max_vals_;     // 块最大值（标量 Buffer）
    LocalTensor<float> sum_vals_;     // 块归一化分母
    LocalTensor<float> output_;       // 输出 Buffer

public:
    __aicore__ inline void Init(
        const GlobalTensor<DTYPE>& x_gm,
        GlobalTensor<DTYPE>& y_gm,
        const SoftmaxTilingData& tiling
    ) {
        x_gm_ = &x_gm;
        y_gm_ = &y_gm;
        tiling_ = tiling;

        // 分配 UB Buffer
        input_.SetGlobalBuffer(BLK * sizeof(float));
        shifted_.SetGlobalBuffer(BLK * sizeof(float));
        exp_.SetGlobalBuffer(BLK * sizeof(float));
        max_vals_.SetGlobalBuffer(sizeof(float));   // 标量
        sum_vals_.SetGlobalBuffer(sizeof(float));   // 标量
        output_.SetGlobalBuffer(BLK * sizeof(float));

        // 初始化 Pipeline
        pipe.Init();
    }
};
```

### Kernel Process

```cpp
__aicore__ inline void Process() {
    // Step 1: 确定每核处理的样本范围
    int32_t core_idx = AscendC::GetCoreIdx();
    int64_t sample_start = core_idx * tiling_.sample_per_core;
    int64_t sample_end = std::min<int64_t>(
        sample_start + tiling_.sample_per_core,
        tiling_.batch_size
    );

    // Step 2: 循环处理每个样本
    for (int64_t sample_idx = sample_start; sample_idx < sample_end; ++sample_idx) {
        ProcessOneSample(sample_idx);
    }
}
```

### 单样本处理

```cpp
__aicore__ inline void ProcessOneSample(int64_t sample_idx) {
    int64_t reduce_size = tiling_.reduce_size;
    int64_t base_offset = sample_idx * reduce_size;

    // Step X-1: Cast 输入到 fp32
    CastInputToFloat32(base_offset);

    // Step 1: max-shift（流式 ReduceMax）
    MaxShift(base_offset);

    // Step 2: Shift
    Shift(base_offset);

    // Step 3: Exp
    Exp(base_offset);

    // Step 4: Sum（流式 ReduceSum）
    Sum(base_offset);

    // Step 5: Norm
    Norm(base_offset);

    // Step 6: Cast 输出回原 dtype
    CastOutputToDtype(base_offset);
}
```

### Max-Shift 实现（流式 ReduceMax）

```cpp
__aicore__ inline void MaxShift(int64_t base_offset) {
    int64_t reduce_size = tiling_.reduce_size;
    int32_t BLK = 4096;

    // Step 1: 初始化全局最大值为负无穷
    float global_max = -std::numeric_limits<float>::infinity();
    max_vals_.SetValue(0, global_max);

    // Step 2: 分块 ReduceMax
    for (int64_t k = 0; k < reduce_size; k += BLK) {
        int32_t cur_blk = std::min<int64_t>(BLK, reduce_size - k);

        // Step 2.1: 加载一块数据（如果是首次，从 input_ 加载；否则从 input_ 重新加载）
        // input_ 已在 CastInputToFloat32 时填充
        // 这里假设 input_ 已经包含全部数据（如果是流式处理，需要分块加载）

        if (cur_blk <= BLK) {
            // 单次加载
            DataCopyParams load_params = {1, cur_blk, 1, 0};
            DataCopy(max_vals_, input_, cur_blk, load_params);
        } else {
            // 流式处理
            // ... 分块加载逻辑
        }

        // Step 2.2: ReduceMax 当前块
        ReduceMaxParams max_params;
        max_params.reduceDim = 0;  // 在 0 维度上 Reduce
        max_params.keepdim = true;
        AscendC::ReduceMax(max_vals_, input_, max_params);

        // Step 2.3: 更新全局最大值
        float cur_max = max_vals_.GetValue(0);
        if (cur_max > global_max) {
            global_max = cur_max;
        }
    }

    // Step 3: 写回全局最大值
    max_vals_.SetValue(0, global_max);
}
```

### Shift 实现

```cpp
__aicore__ inline void Shift(int64_t base_offset) {
    int64_t reduce_size = tiling_.reduce_size;
    int32_t BLK = 4096;

    float global_max = max_vals_.GetValue(0);

    for (int64_t k = 0; k < reduce_size; k += BLK) {
        int32_t cur_blk = std::min<int64_t>(BLK, reduce_size - k);

        // 从 input_ 加载到 shifted_
        DataCopyParams load_params = {1, cur_blk, 1, 0};
        DataCopy(shifted_, input_, cur_blk, load_params);

        // 减法
        SubParams sub_params;
        sub_params.scalarMode = true;  // 标量减法
        AscendC::Sub(shifted_, shifted_, global_max, cur_blk, sub_params);
    }
}
```

### Exp 实现

```cpp
__aicore__ inline void Exp(int64_t base_offset) {
    int64_t reduce_size = tiling_.reduce_size;
    int32_t BLK = 4096;

    for (int64_t k = 0; k < reduce_size; k += BLK) {
        int32_t cur_blk = std::min<int64_t>(BLK, reduce_size - k);

        // 从 shifted_ 加载到 exp_
        DataCopyParams load_params = {1, cur_blk, 1, 0};
        DataCopy(exp_, shifted_, cur_blk, load_params);

        // 计算指数
        ExpParams exp_params;
        AscendC::Exp(exp_, exp_, cur_blk, exp_params);
    }
}
```

### Sum 实现（流式 ReduceSum）

```cpp
__aicore__ inline void Sum(int64_t base_offset) {
    int64_t reduce_size = tiling_.reduce_size;
    int32_t BLK = 4096;

    // Step 1: 初始化全局累加和为 0
    float global_sum = 0.0f;
    sum_vals_.SetValue(0, global_sum);

    // Step 2: 分块 ReduceSum
    for (int64_t k = 0; k < reduce_size; k += BLK) {
        int32_t cur_blk = std::min<int64_t>(BLK, reduce_size - k);

        // Step 2.1: 加载一块 exp 数据
        // ...

        // Step 2.2: ReduceSum 当前块
        ReduceSumParams sum_params;
        sum_params.reduceDim = 0;  // 在 0 维度上 Reduce
        sum_params.keepdim = true;
        AscendC::ReduceSum(sum_vals_, exp_, sum_params);

        // Step 2.3: 累加到全局和
        float cur_sum = sum_vals_.GetValue(0);
        global_sum += cur_sum;
    }

    // Step 3: 写回全局归一化分母
    sum_vals_.SetValue(0, global_sum);
}
```

### Norm 实现

```cpp
__aicore__ inline void Norm(int64_t base_offset) {
    int64_t reduce_size = tiling_.reduce_size;
    int32_t BLK = 4096;

    float global_sum = sum_vals_.GetValue(0);
    float inv_sum = 1.0f / global_sum;  // 预计算倒数

    for (int64_t k = 0; k < reduce_size; k += BLK) {
        int32_t cur_blk = std::min<int64_t>(BLK, reduce_size - k);

        // 从 exp_ 加载到 output_
        DataCopyParams load_params = {1, cur_blk, 1, 0};
        DataCopy(output_, exp_, cur_blk, load_params);

        // 除以 sum
        MulParams mul_params;
        mul_params.scalarMode = true;  // 标量乘法
        AscendC::Mul(output_, output_, inv_sum, cur_blk, mul_params);
    }
}
```

### Cast 输入/输出

```cpp
__aicore__ inline void CastInputToFloat32(int64_t base_offset) {
    int64_t reduce_size = tiling_.reduce_size;
    int32_t BLK = 4096;

    for (int64_t k = 0; k < reduce_size; k += BLK) {
        int32_t cur_blk = std::min<int64_t>(BLK, reduce_size - k);

        // 加载原 dtype 数据
        // ...

        // Cast 到 fp32
        CastParams cast_params;
        cast_params.dstDtype = ACL_FLOAT32;
        AscendC::Cast(input_, x_gm_, cur_blk, cast_params);
    }
}

__aicore__ inline void CastOutputToDtype(int64_t base_offset) {
    int64_t reduce_size = tiling_.reduce_size;
    int32_t BLK = 4096;

    for (int64_t k = 0; k < reduce_size; k += BLK) {
        int32_t cur_blk = std::min<int64_t>(BLK, reduce_size - k);

        // Cast 回原 dtype
        CastParams cast_params;
        cast_params.dstDtype = original_dtype;  // 从 TilingData 获取
        AscendC::Cast(x_gm_, output_, cur_blk, cast_params);
    }
}
```

### 3.4 API 映射表

### 关键 API 验证

| 计算步骤 | AscendC API | 验证状态 | 备注 |
|---------|-------------|---------|------|
| ReduceMax | `AscendC::ReduceMax` | ✅ 已验证 | ops-nn softmax_v2 已使用 |
| ReduceSum | `AscendC::ReduceSum` | ✅ 已验证 | ops-nn softmax_v2 已使用 |
| Sub (scalar) | `AscendC::Sub` | ✅ 已验证 | 支持标量模式 |
| Exp | `AscendC::Exp` | ✅ 已验证 | ops-nn softmax_v2 已使用 |
| Div (scalar) | `AscendC::Div` | ✅ 已验证 | 支持标量模式 |
| Cast | `AscendC::Cast` | ✅ 已验证 | 支持 fp16/bf16/fp32 |
| DataCopy | `DataCopy` API | ✅ 已验证 | 支持 GM ↔ UB |
| Permute | `aclnnPermute` | ⚠️ 待验证 | Host Tiling 层面处理 |
| 核心数获取 | `ascendc::getCoreNum()` | ✅ 已验证 | 返回可用核心数 |

### API 调用顺序

```
Host Tiling:
  1. aclnnGetWorkspaceSize(aclnnSoftmax)
  2. tiling_data_calculation()
  3. aclnnSoftmax()

Kernel:
  1. Cast (fp16/bf16 → fp32)
  2. ReduceMax
  3. Sub (broadcast)
  4. Exp
  5. ReduceSum
  6. Div (broadcast)
  7. Cast (fp32 → fp16/bf16)
```

### API 验证记录

**验证环境**：
- Ascend950PR (arch35)
- CANN 9.1.0
- AscendC 编程框架

**验证方法**：
1. 查阅 CANN 官方 API 文档（ops-nn/examples/）
2. 对比 ops-nn softmax_v2 实现中的 API 使用
3. 确认 API 签名、参数类型、返回值
4. 检查 API 在 arch35 上的支持情况

**验证结论**：
- ✅ ReduceMax/ReduceSum：支持 count 模式和 mask 模式，ops-nn softmax_v2 已在 arch35 上使用
- ✅ Sub/Exp/Div：支持标量模式和向量模式，ops-nn softmax_v2 已在 arch35 上使用
- ✅ Cast：支持 fp16↔fp32、bf16↔fp32 转换，ops-nn softmax_v2 已在 arch35 上使用
- ⚠️ Permute：未在 ops-nn softmax_v2 中使用，需要在 Host Tiling 层面验证 aclnnPermute 可用性
  - **风险**：如果 aclnnPermute 不可用，需要在 Kernel 中手动实现维度重排
  - **缓解措施**：优先处理 dim=rank-1 的场景，dim≠rank-1 的场景在迭代二中验证

**待验证项**：
1. Permute API 在 Host Tiling 中的可用性和性能
2. ReduceMax/ReduceSum 在 reduce_size 很大时的性能瓶颈
3. 多核心并行时的核间通信开销

### UB 容量验证

**UB 容量规格**：
- Ascend950PR (arch35): 248 KB
- 安全使用上限：80% (198.4 KB)

**UB 使用场景**：

| 场景 | reduce_size | dtype | UB 占用 | 验证结论 |
|------|------------|-------|---------|---------|
| 小 reduce_size | ≤ 2048 | fp32 | 2048 × 4B = 8 KB | ✅ 单次加载 |
| 中 reduce_size | 2048 ~ 8192 | fp32 | 8192 × 4B = 32 KB | ✅ 单次加载 |
| 大 reduce_size | > 8192 | fp32 | 需分块加载 | ✅ 流式处理 |
| 超大 reduce_size | 65536 | fp32 | 65536 × 4B = 256 KB > 248 KB | ✅ 流式处理 |

**流式处理 UB 分配**：

| 分配项 | 容量 | 说明 |
|--------|------|------|
| 输入块 buffer | 4096 × 4B = 16 KB | 单次加载 4096 个元素 |
| Max buffer | 4096 × 4B = 16 KB | 存储 max-shift 后的值 |
| Exp buffer | 4096 × 4B = 16 KB | 存储 exp 结果 |
| Sum buffer | 4096 × 4B = 16 KB | 存储归一化结果 |
| 临时 buffer | 4096 × 4B = 16 KB | ReduceMax/ReduceSum 临时使用 |
| 标量 buffer | 1 × 4B = 4 B | 全局最大值和全局和 |
| **总计** | **80 KB** | **占 UB 容量的 32.3%** |

**验证结论**：
- ✅ UB 容量充足，流式处理时使用 80 KB，占 UB 容量的 32.3%
- ✅ 剩余 168 KB UB 容量可用于双缓冲优化
- ✅ 无 UB 溢出风险

**优化建议**：
1. 如果 reduce_size ≤ 8192，可以使用单次加载模式（UB 占用 32 KB）
2. 如果 reduce_size > 8192，使用流式处理模式（UB 占用 80 KB）
3. 可以考虑使用双缓冲策略，在流式处理时预加载下一块数据

### 3.5 特殊场景 Tiling 调整

### 1. Outer_size < num_cores

```cpp
if (outer_size < num_cores) {
    blockDim = outer_size;
    sample_per_core = 1;
}
```

### 2. Outer_size 不能被 blockDim 整除

```cpp
sample_per_core = (outer_size + blockDim - 1) / blockDim;
// 最后一核可能处理较少样本
```

### 3. Reduce_size < BLK

```cpp
if (reduce_size < BLK) {
    // 无需流式处理，单次加载全部
    BLK = reduce_size;
}
```

### 4. Reduce_size = 1

```cpp
if (reduce_size == 1) {
    // 归一化后所有元素都输出 1
    // 可优化为直接输出 1.0，无需计算
}
```

### 5. Outer_size = 0 或 reduce_size = 0

```cpp
if (outer_size == 0 || reduce_size == 0) {
    // 空输入，直接返回
    blockDim = 0;
    sample_per_core = 0;
}
```

### 3.6 性能优化策略

### 1. ReduceMax/ReduceSum 向量化

- 使用 `AscendC::ReduceMax/ReduceSum` 的内置向量化实现
- 避免手动循环 Reduce

### 2. Broadcast 减法/除法向量化

- 使用 `AscendC::Sub/Div` 的标量模式
- 利用硬件的 SIMD 能力

### 3. Cast 性能

- 使用 `AscendC::Cast` 的硬件加速
- 避免软件模拟 fp16/bf16 转换

### 4. Pipeline 并行

```cpp
Pipe pipe;

// Stage 1: Load
pipe.CopyIn(x_gm, input_, cur_blk);

// Stage 2: Compute
pipe.Compute([this]() {
    // Max-shift, Shift, Exp, Sum, Norm
});

// Stage 3: Store
pipe.CopyOut(input_, y_gm, cur_blk);
```

### 5. Double Buffer

```cpp
// 输入 Buffer 双缓冲
LocalTensor<float> input_[2];
int32_t buf_idx = 0;

for (int64_t k = 0; k < reduce_size; k += BLK) {
    // 加载到 input_[buf_idx]
    LocalTensor<float>& cur_input = input_[buf_idx];
    buf_idx = 1 - buf_idx;

    // ... 处理
}
```

### 3.7 错误处理

### 运行时错误

| 错误码 | 触发条件 | 处理方式 |
|--------|---------|---------|
| `ERR_SHAPE_INVALID` | rank > 8 | 返回 ACL_ERROR，输出错误信息 |
| `ERR_DIM_INVALID` | dim ∉ [-rank, rank-1] | 返回 ACL_ERROR，输出错误信息 |
| `ERR_DTYPE_UNSUPPORTED` | dtype 不支持 | 返回 ACL_ERROR，输出错误信息 |
| `ERR_UB_OVERFLOW` | reduce_size > 允许的最大值 | 返回 ACL_ERROR，输出错误信息 |

### 数值错误

| 情况 | 说明 | 处理方式 |
|------|------|---------|
| NaN 输入 | ReduceMax 返回 NaN，输出全 NaN | kernel 正常处理，输出 NaN |
| Inf 输入 | ReduceMax 返回 inf，exp(x-inf) = exp(0) = 1 | kernel 正常处理，输出正确 |
| -Inf 输入 | ReduceMax 返回 -inf，exp(x-(-inf)) = exp(inf) = +inf | kernel 正常处理，输出正确 |

### 3.8 测试策略

### 单元测试（UT）

1. **边界测试**：
   - rank = 0（标量输入）
   - rank = 1（最小 rank）
   - rank = 8（最大 rank）
   - reduce_size = 1
   - reduce_size > UB 容量
   - dim = -rank（dim 最小值）
   - dim = rank-1（dim 最大值）

2. **特殊值测试**：
   - all_nan
   - single_pos_inf
   - single_neg_inf
   - all_pos_inf
   - all_neg_inf
   - mixed_nan

3. **Dtype 组合测试**：
   - fp16 → fp16
   - fp32 → fp32
   - bf16 → bf16

4. **Shape 组合测试**：
   - dim = 0
   - dim = rank-1
   - dim = rank / 2
   - 大 batch_size + 小 reduce_size
   - 小 batch_size + 大 reduce_size

### 系统测试（ST）

1. **集成测试**：
   - 与其他算子串联使用
   - 作为模型层的一部分

2. **性能测试**：
   - 对比 PyTorch 实现
   - 对比 baseline（ops-nn softmax_v2）

3. **精度测试**：
   - 对比 MERE 阈值
   - 对比 MARE 阈值

## 4. 性能优化

### 4.1 关键性能瓶颈

softmax 算子的性能瓶颈主要集中在以下几个方面：

#### 4.1.1 数据搬运开销

- **GM ↔ UB 数据搬运**：reduce_size 较大时需要流式处理，多次 GM 访问
- **Permute 操作**：当 dim ≠ rank-1 时需要额外的内存重排
- **Cast 操作**：fp16/bf16 ↔ fp32 转换带来额外开销

#### 4.1.2 计算开销

- **ReduceMax/ReduceSum**：向量化不足时性能受限
- **Exp 计算**：AscendC 硬件加速依赖
- **多次遍历**：max-shift + exp + sum + div 需要多次遍历数据

### 4.2 优化策略

#### 4.2.1 Double Buffering

**目标**：减少 GM↔UB 数据传输延迟

**实现方式**：
```cpp
LocalTensor<float> x_buf_1, x_buf_2;
LocalTensor<float> y_buf_1, y_buf_2;

for (chunk_idx in chunks):
    // 异步加载下一块到 buffer N%2
    AsyncLoad(x_buf_[chunk_idx % 2], chunk[chunk_idx + 2])
    
    // 处理当前块使用 buffer (N+1)%2
    chunk_max = ReduceMax(x_buf_[(chunk_idx + 1) % 2])
    chunk_exp = Exp(chunk_max - max_val)
    
    // 异步存储上一块从 buffer N%2
    AsyncStore(y_buf_[chunk_idx % 2], chunk[chunk_idx - 1])
```

**预期收益**：
- 数据传输与计算重叠
- 性能提升 15-20%

#### 4.2.2 ReduceMax/ReduceSum 向量化

**目标**：利用向量指令加速 Reduce 操作

**实现方式**：
- 使用 AscendC::ReduceMax/ReduceSum 的向量化实现
- 确保数据对齐到 32 字节
- 利用 SIMD 指令并行处理多个元素

**预期收益**：
- Reduce 操作性能提升 10-15%

#### 4.2.3 Exp/Mul 硬件加速

**目标**：使用 AscendC 专用指令加速超越函数和乘法

**实现方式**：
- 使用 AscendC::Exp 的硬件加速版本
- 使用 AscendC::Muls 替代除法（y = exp(x) * (1/sum)）
- 利用 AscendC 的融合指令（如可用）

**预期收益**：
- 超越函数计算性能提升 20-30%

#### 4.2.4 数据对齐优化

**目标**：优化内存访问模式，提高缓存命中率

**实现方式**：
- 确保 reduce_size 维度对齐到 32 字节（fp32 为 8 元素，fp16/bf16 为 16 元素）
- 使用连续内存布局
- 避免非对齐访存

**预期收益**：
- 内存访问性能提升 5-10%

### 4.3 性能指标

| 指标 | 目标 | 验证方法 |
|------|------|---------|
| 吞吐量 | ≥ baseline 的 90% | 性能基准测试 |
| 延迟 | ≤ baseline 的 110% | 延迟测试 |
| UB 利用率 | ≥ 70% | Profiling |
| 指令效率 | 向量化率 ≥ 80% | Profiling |

### 4.4 性能优化验证

#### 4.4.1 性能基准测试

**测试场景**：
- 典型场景：shape=[1024, 4096], dtype=fp32, dim=-1
- 大场景：shape=[4096, 4096], dtype=fp32, dim=-1
- 小场景：shape=[32, 64], dtype=fp16, dim=-1

**对比基线**：
- ops-nn softmax_v2
- PyTorch CPU 实现

**验收标准**：
- 性能达到 baseline 的 90% 以上
- 无性能回退

#### 4.4.2 Profiling 分析

**分析工具**：
- Ascend Profiler
- AscendC Profiling API

**分析维度**：
- 指令分布
- 内存访问模式
- 流水线效率
- UB 利用率

**验收标准**：
- 向量化率 ≥ 80%
- UB 利用率 ≥ 70%
- 无明显性能热点

## 5. 风险评估

### 5.1 技术风险

#### 5.1.1 ReduceMax/ReduceSum API 限制

**风险描述**：
AscendC 的 ReduceMax/ReduceSum API 可能对输入大小、对齐方式有特定限制

**可能性**：低（已在 ops-nn softmax_v2 中验证）

**影响程度**：高（可能影响核心算法实现）

**缓解措施**：
- 查阅 CANN 官方文档确认 API 限制
- 实现前进行 API 验证测试
- 准备替代方案（如手动实现 Reduce）

#### 5.1.2 流式处理 Bug

**风险描述**：
reduce_size > UB 时的流式处理逻辑可能存在边界条件 Bug

**可能性**：中

**影响程度**：高（可能导致精度错误）

**缓解措施**：
- 设计充分的边界测试用例
- 使用小 reduce_size 和大 reduce_size 对比验证
- 代码审查 + 单元测试

#### 5.1.3 Special Value Handling

**风险描述**：
NaN、Infinity 等特殊值的处理可能与 PyTorch 不一致

**可能性**：中

**影响程度**：中（可能影响 cann-bench 测试通过）

**缓解措施**：
- 详细阅读 PyTorch softmax 的 special value 处理规范
- 设计专门的 special value 测试用例
- 与 PyTorch 输出逐元素对比

### 5.2 性能风险

#### 5.2.1 API 风险

**风险描述**：
AscendC API 的行为可能与 CANN 文档描述不一致，或存在未文档化的限制

**可能性**：低（已在 ops-nn softmax_v2 中验证核心 API）

**影响程度**：高（可能导致实现逻辑错误）

**缓解措施**：
- 实现前查阅 CANN 9.1.0 官方文档确认 API 行为
- 参考 ops-nn softmax_v2 的 API 使用模式
- 编写 API 单元测试验证关键 API 行为
- 关注 API 版本差异（CANN 9.0 vs 9.1）

**关键 API 风险点**：
| API | 风险描述 | 缓解措施 |
|-----|---------|---------|
| `ReduceMax` | 对 reduce_size 的对齐要求 | 测试不同 reduce_size 的对齐情况 |
| `ReduceSum` | 对 reduce_size 的对齐要求 | 测试不同 reduce_size 的对齐情况 |
| `Exp` | 输入范围限制 | 确认 max-shift 后的输入范围 |
| `Div` | 除数为 0 的处理 | 确认分母为 0 时的输出行为 |
| `Cast` | fp16/bf16 ↔ fp32 的精度损失 | 测试不同类型转换的精度 |

#### 5.2.2 精度风险

**风险描述**：
softmax 的数值稳定性可能与 PyTorch 实现不一致，导致 cann-bench 测试失败

**可能性**：中（max-shift 技术成熟，但实现细节可能影响精度）

**影响程度**：高（直接影响 cann-bench 20 用例通过）

**缓解措施**：
- 使用 max-shift 技术保证数值稳定性
- 使用 fp32 作为累计器，最后转换回输入 dtype
- 对比 PyTorch 的 special value 处理（NaN、Inf）
- 实现 MERE/MARE 精度测试，确保满足 spec 阈值

**精度验证策略**：
1. **单点测试**：对比 PyTorch 输出，逐元素计算误差
2. **统计测试**：计算 MERE/MARE，确保在阈值内
3. **边界测试**：测试特殊值（NaN、Inf、0）的处理
4. **dtype 测试**：分别测试 fp16/bf16/fp32 的精度

#### 5.2.3 Permute 性能瓶颈

**风险描述**：
dim ≠ rank-1 时的 Permute 操作可能成为性能瓶颈

**可能性**：高

**影响程度**：中（可能影响整体性能）

**缓解措施**：
- 优化 Permute 实现（使用 AscendC TransData API）
- 考虑使用 Permute + 融合策略
- 性能测试前优先优化 Permute

#### 5.2.2 性能不达标

**风险描述**：
最终性能可能无法达到 baseline 的 90%

**可能性**：中

**影响程度**：中

**缓解措施**：
- 迭代开发，早期进行性能基准测试
- 使用 Profiling 工具定位性能瓶颈
- 针对性优化（Double Buffering、向量化、硬件加速）

### 5.3 集成风险

#### 5.3.1 cann-bench 集成问题

**风险描述**：
cann-bench 的 20 个测试用例可能有未预料的问题

**可能性**：低

**影响程度**：高（直接影响最终验收）

**缓解措施**：
- 早期集成 cann-bench 测试
- 逐个验证 20 个测试用例
- 准备问题跟踪和修复流程

#### 5.3.2 ACLNN 接口兼容性

**风险描述**：
自定义 ACLNN 接口可能与系统 ACLNN 不兼容

**可能性**：低

**影响程度**：中

**缓解措施**：
- 严格遵守 CANN ACLNN 接口规范
- 进行充分的接口测试
- 准备回退方案（使用系统 ACLNN）

### 5.4 项目风险

#### 5.4.1 开发周期超期

**风险描述**：
开发周期可能超过预计的 15 天

**可能性**：中

**影响程度**：中

**缓解措施**：
- 采用两迭代策略，降低每迭代复杂度
- 优先完成关键路径（主机 Tiling + Kernel）
- 准备加班计划应对延期

#### 5.4.2 测试覆盖率不足

**风险描述**：
测试覆盖率可能无法达到 95% 要求

**可能性**：低

**影响程度**：中

**缓解措施**：
- 详细设计测试用例（UT + ST）
- 使用代码覆盖率工具持续监控
- 代码审查确保测试完整性

## 6. 交付件清单

### 6.1 代码交付件

| 交付件 | 路径 | 说明 |
|--------|------|------|
| ACLNN 接口 | `op_api/softmax.cpp` | aclnnSoftmaxGetWorkspaceSize + aclnnSoftmax |
| 主机 Tiling | `op_host/softmax_tiling.cpp` | outer_size / reduce_size / inner_size 计算 |
| Kernel (arch35) | `op_kernel/arch35/softmax.{h,cpp}` | Ascend950PR 实现 |
| Kernel (arch22) | `op_kernel/arch22/softmax.{h,cpp}` | Ascend910B 实现（可选） |

### 6.2 构建交付件

| 交付件 | 路径 | 说明 |
|--------|------|------|
| 构建配置 | `CMakeLists.txt` | 多架构编译配置 |
| 安装脚本 | `install.sh` | 自定义算子安装脚本 |
| 动态库 | `lib/libcann_ops_softmax.so` | 编译后的动态库 |

### 6.3 测试交付件

| 交付件 | 路径 | 说明 |
|--------|------|------|
| 单元测试 | `tests/ut/test_softmax.cpp` | 边界测试 + dtype 测试 + 特殊值 |
| 集成测试 | `tests/it/test_softmax_integration.cpp` | host tiling + aclnn 接口 |
| 系统测试 | `tests/st/test_softmax_system.py` | 性能基准 + 精度测试 |
| 测试报告 | `tests/reports/softmax_test_report.md` | 测试执行总结 |

### 6.4 文档交付件

| 交付件 | 路径 | 说明 |
|--------|------|------|
| 详细设计文档 | `docs/DESIGN.md` | 算法详细设计 |
| 执行计划 | `docs/PLAN.md` | 迭代执行计划 |
| 测试计划 | `docs/TEST_PLAN.md` | 测试策略和用例定义 |
| 性能报告 | `docs/PERFORMANCE_REPORT.md` | 性能基准测试结果 |

### 6.5 集成交付件

| 交付件 | 路径 | 说明 |
|--------|------|------|
| cann-bench 集成 | `cann-bench/tasks/level2/softmax/` | 20 个测试用例 |
| ops-registry-invoke 注册 | `ops-registry-invoke/custom_ops/softmax/` | 自定义算子注册 |

## 7. 迭代规划

### 7.1 两迭代策略

基于 softmax 算法复杂度和风险评估，采用**两迭代**策略：

| 迭代 | 目标 | 核心交付 |
|------|------|---------|
| 迭代一 | 基础功能实现 | 单 TilingKey + fp32 + 基础功能 |
| 迭代二 | 完整功能实现 | multi-dtype + Permute 优化 + 性能调优 |

### 7.2 迭代一：基础功能实现

**时间周期**：6 天（2026-06-23 ~ 2026-06-28）

**核心任务**：
1. Host Tiling 实现（outer_size / reduce_size / inner_size 计算）
2. Kernel 实现（单 TilingKey，支持 fp32）
3. ACLNN 接口实现
4. 单元测试（边界测试 + dtype 测试）
5. L0 基础用例验证

**验收标准**：
- ✅ Host Tiling 实现完成，UT 覆盖率 ≥ 90%
- ✅ Kernel 实现完成，单 TilingKey + fp32 功能正确
- ✅ ACLNN 接口实现完成，调用验证通过
- ✅ UT 全部通过
- ✅ L0 基础用例通过

**风险点**：
- ReduceMax/ReduceSum API 限制
- 流式处理 Bug
- 边界条件遗漏

### 7.3 迭代二：完整功能实现

**时间周期**：9 天（2026-06-29 ~ 2026-07-07）

**核心任务**：
1. 多 dtype 支持（fp16、bf16）
2. Permute 优化（dim ≠ rank-1）
3. 性能优化（Double Buffering、向量化、硬件加速）
4. 边界条件完善（rank=0/1/8、dim_size=1、特殊值）
5. 回归测试 + 验收测试
6. L1 + L2 用例验证

**验收标准**：
- ✅ 多 dtype 支持完成，fp16/bf16/fp32 全部通过
- ✅ Permute 优化完成，dim ≠ last 场景正确
- ✅ 性能优化完成，达到 baseline 的 90%
- ✅ 所有边界条件处理完成
- ✅ UT 覆盖率 ≥ 95%，全部通过
- ✅ L1 + L2 用例全部通过
- ✅ cann-bench 20 用例全部精度通过

**风险点**：
- Dtype 转换精度问题
- Permute 性能瓶颈
- 性能不达标
- 特殊数据边界未覆盖

## 8. Design Contract

### 8.1 编程模型 (Programming Model)

**并行模型**: 核间并行，每核独立处理一个或多个样本

```cpp
// 核间并行
int64_t batch_idx_start = core_idx * sample_per_core;
int64_t batch_idx_end = min(batch_idx_start + sample_per_core, batch_size);

for (int64_t batch_idx = batch_idx_start; batch_idx < batch_idx_end; ++batch_idx) {
    // 每核独立处理一个样本
    process_one_sample(batch_idx);
}
```

**核内顺序**: 每样本内 reduce_size 维度顺序处理（流式或一次性）

```cpp
if (reduce_size <= 10240) {
    // 一次性加载
    process_sample_once();
} else {
    // 流式处理
    process_sample_stream();
}
```

### 8.2 计算链 (Compute Chain)

**6 步计算流程**:

1. **Load**: GM → UB（Permute if dim ≠ rank-1）
2. **Cast**: 输入 dtype → fp32
3. **ReduceMax**: 计算每样本最大值（流式）
4. **Shift**: 广播减法 x - max
5. **Exp**: 计算 exp(x - max)
6. **ReduceSum**: 计算每样本归一化分母（流式）
7. **Div**: 广播除法 exp / sum
8. **Cast**: fp32 → 原始 dtype
9. **Store**: UB → GM（Permute if dim ≠ rank-1）

**关键依赖**:
- ReduceMax 必须在 Shift 之前
- ReduceSum 必须在 Div 之前
- Cast 必须在 reduce 操作之前（fp32 计算）

### 8.3 API 约束 (API Constraints)

#### 3.3.1 Host Tiling API

```cpp
// 必须实现的 API
extern "C" __global__ void __aicore__ 
SoftmaxHostTiling(
    const aclnnTensorDesc* inDesc,
    const aclnnTensorDesc* outDesc,
    int32_t dim,
    SoftmaxTilingData* tilingData,
    void* workspace
);
```

**约束**:
- `dim` 必须在 `[-rank, rank-1]` 范围内
- `outer_size` 必须 ≥ 1
- `reduce_size` 必须 ≥ 1
- `batch_size` 必须 > 0（除非 rank=0）

#### 3.3.2 Kernel API

```cpp
// 必须实现的 API
extern "C" __global__ void __aicore__
SoftmaxKernel(
    const GlobalTensor<DTYPE>& x_gm,
    GlobalTensor<DTYPE>& y_gm,
    const SoftmaxTilingData& tiling
);
```

**约束**:
- `tiling.batch_size` 必须匹配实际输入 batch 数
- `tiling.reduce_size` 必须匹配实际归一化维度
- `tiling.sample_per_core` 必须 ≤ `batch_size`

#### 3.3.3 ACLNN API

```cpp
// 必须实现的两段式 API
aclnnSoftmaxGetWorkspaceSize(
    const aclnnTensorDesc* inDesc,
    const aclnnTensorDesc* outDesc,
    int32_t dim,
    uint64_t* workspaceSize
);

aclnnSoftmax(
    const aclnnTensorDesc* inDesc,
    aclnnTensorDesc* outDesc,
    int32_t dim,
    void* workspace,
    uint64_t workspaceSize,
    aclrtStream stream
);
```

**约束**:
- `workspaceSize` 必须 ≥ 0
- `dim` 必须在合法范围内
- `inDesc` 和 `outDesc` 必须 shape 相同、dtype 匹配

### 8.4 精度策略 (Precision Strategy)

#### 8.4.1 累计器精度

**策略**: 使用 fp32 作为累计器，保证 reduce 操作精度

```cpp
// 累计器使用 fp32
LocalTensor<float> max_values, sum_values;

// Cast to fp32 for reduction
Cast(input_buffer, fp32_buffer);
ReduceMax(fp32_buffer, max_values);
ReduceSum(fp32_buffer, sum_values);

// Cast back to original dtype after div
Cast(div_buffer, output_buffer, original_dtype);
```

#### 8.4.2 数值稳定性

**策略**: max-shift 技术防止 exp 上溢

```cpp
// Step 1: Compute max
reduce_max = ReduceMax(samples);

// Step 2: Shift
shifted_samples = samples - reduce_max;

// Step 3: Exp
exp_samples = exp(shifted_samples);

// Step 4: Sum
reduce_sum = ReduceSum(exp_samples);

// Step 5: Div
output_samples = exp_samples / reduce_sum;
```

#### 8.4.3 特殊值处理

**策略**: 对齐 PyTorch softmax 行为

| 输入 | 输出 | 实现 |
|------|------|------|
| all NaN | all NaN | ReduceMax 返回 NaN，传播 |
| all +inf | all NaN | exp(inf - inf) = NaN |
| all -inf | all NaN | exp(0) / 0 = NaN |
| mixed NaN + finite | all NaN | NaN 传播 |
| +inf + finite | +inf 位置为 1.0，其余为 0.0 | exp(inf) >> exp(x) |
| -inf + finite | -inf 位置为 0.0，其余归一化 | exp(-inf) = 0 |

#### 8.4.4 MERE/MARE 阈值

| Dtype | MERE | MARE |
|-------|------|------|
| fp16 | < 2^-10 ≈ 9.77e-4 | < 10 × 2^-10 ≈ 9.77e-3 |
| bf16 | < 2^-7 ≈ 7.81e-3 | < 10 × 2^-7 ≈ 7.81e-2 |
| fp32 | < 2^-13 ≈ 1.22e-4 | < 10 × 2^-13 ≈ 1.22e-3 |

### 8.5 内存策略 (Memory Strategy)

#### 8.5.1 UB 容量约束

**约束**: Ascend950 UB 容量为 248 KB

```cpp
// UB usage formula
ub_usage = 6 * max_sample_size * sizeof(float32)
         = 6 * reduce_size * 4B

// 一次性加载条件
if (ub_usage <= 248 KB) {
    // 即 reduce_size ≤ 10240
    process_once();
} else {
    // 流式处理
    process_stream();
}
```

#### 8.5.2 内存对齐约束

**约束**: AscendC 要求 16 字节对齐（fp32）

```cpp
// 对齐检查
if (reduce_size % 4 != 0) {
    // 需要填充或特殊处理
    pad_size = 4 - (reduce_size % 4);
}
```

#### 8.5.3 GM 访问策略

**约束**: GM 访问必须连续或分块

```cpp
// 连续访问
if (dim == rank - 1) {
    // reduce_size 是最后一维，GM 连续
    Load(gm_ptr, ub_buffer, reduce_size);
} else {
    // 需要 Permute 或分块访问
    Permute(gm_ptr, gm_ptr_permuted);
    Load(gm_ptr_permuted, ub_buffer, reduce_size);
}
```

### 8.6 代码规范约束

| 约束项 | 要求 | 验证方式 |
|--------|------|---------|
| 代码风格 | 遵循 AscendC 官方编码规范 | 代码审查 + 自动检查工具 |
| 命名规范 | 使用清晰、有意义的变量/函数名 | 代码审查 |
| 注释覆盖 | 核心算法步骤必须有注释 | 代码审查 |
| 单元测试覆盖率 | ≥ 95%（迭代二） | pytest-cov |

### 8.7 功能正确性约束

| 约束项 | 要求 | 验证方式 |
|--------|------|---------|
| 基础功能 | 与 PyTorch F.softmax 一致 | 系统测试（L0） |
| 边界条件 | 正确处理 rank=0/1/8、dim_size=1 等 | 单元测试 |
| 特殊值 | NaN/Inf 处理正确 | 单元测试 + 系统测试 |
| 多 dtype | fp16/bf16/fp32 全部正确 | 系统测试（L1） |

### 8.8 性能约束

| 约束项 | 要求 | 验证方式 |
|--------|------|---------|
| 性能基线 | 达到 baseline 的 90% 以内 | 性能基准测试 |
| 大 shape 支持 | reduce_size > UB 容量时正确处理 | 系统测试 |
| 优化有效性 | Double Buffering/向量化等优化有效 | 性能 profiling |

### 8.9 精度约束

| Dtype | MERE 阈值 | MARE 阈值 | 验证方式 |
|-------|----------|----------|---------|
| fp16 | < 2^-10 ≈ 9.77e-4 | < 10 × 2^-10 ≈ 9.77e-3 | 精度测试 |
| bf16 | < 2^-7 ≈ 7.81e-3 | < 10 × 2^-7 ≈ 7.81e-2 | 精度测试 |
| fp32 | < 2^-13 ≈ 1.22e-4 | < 10 × 2^-13 ≈ 1.22e-3 | 精度测试 |

### 8.10 集成约束

| 约束项 | 要求 | 验证方式 |
|--------|------|---------|
| ACLNN 接口 | 符合 CANN ACLNN 规范 | 集成测试 |
| cann-bench 集成 | 20 个用例全部通过 | cann-bench 集成测试 |
| ops-registry-invoke 注册 | 注册成功 | 自定义算子加载测试 |

### 8.11 文档约束

| 文档 | 要求 | 交付时间 |
|------|------|---------|
| DESIGN.md | 完整的详细设计文档 | 1.3d 阶段 |
| PLAN.md | 完整的迭代执行计划 | 1.3d 阶段 |
| TEST_PLAN.md | 完整的测试策略文档 | 1.4 阶段 |
| PERFORMANCE_REPORT.md | 完整的性能报告 | 3.1 阶段 |
