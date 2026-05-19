# SwiGLU + MX Quantization 融合算子算法文档

## 概述

本算子实现了 **SwiGLU 激活函数 + 动态块级 MX 量化** 的融合计算，主要应用于大型语言模型（LLM）推理场景中的激活值量化。

**SwiGLU** = Swish(x1) × x2，其中输入沿 `activate_dim` 维度均分为 x1 和 x2 两部分。

**MX 量化**（Micro Scaling Quantization）采用 OCP（Open Compute Project）Micro Scaling 格式，以 32 个元素为一个 block，共享一个 E8M0 格式的缩放因子（scale factor）。

## 文件结构

```
op_graph/
  swiglu_mx_quant_proto.h          -- 算子原型定义（输入/输出/属性声明）
op_host/
  swiglu_mx_quant_infershape.cpp   -- 形状推导和数据类型推导
  swiglu_mx_quant_def.cpp          -- 算子定义（数据类型组合注册）
  arch35/
    swiglu_mx_quant_tiling_arch35.h    -- Tiling 计算类声明（Ascend 950）
    swiglu_mx_quant_tiling_arch35.cpp  -- Tiling 计算实现
op_kernel/
  swiglu_mx_quant_apt.cpp             -- Kernel 入口函数
  arch35/
    swiglu_mx_quant_tiling_data.h     -- Tiling 数据结构
    swiglu_mx_quant_common.h          -- 公共常量和 CastTrait 定义
    swiglu_mx_quant_last_last.h       -- 核心 Kernel 实现（activate_dim=-1, axis=-1）
```

## 数据类型支持

| 角色 | 支持类型 | 说明 |
|------|---------|------|
| 输入 x | FLOAT16, BFLOAT16 | 原始激活值 |
| 输出 y | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 | 量化后的激活值 |
| 输出 mxscale | FLOAT8_E8M0 | 每个 block 的缩放因子 |
| 所有输入输出 | ND 格式 | Ascend 的标准 N-D 张量格式 |

支持 16 种数据类型组合（输入 2 种 × 输出 4 种 × scale 1 种 = 8 种基础组合，各有高低精度变体）。

## 计算流程图

```
输入 x (shape: [..., 2N])
  │
  ├── 沿 activate_dim 分割 ──→ x1 (shape: [..., N])
  │                           x2 (shape: [..., N])
  │
  ├── SwiGLU 计算 ──→ swiglu_result (shape: [..., N])
  │     │
  │     ├── V1（标准）:
  │     │   Swish(x1) = x1 / (1 + exp(-x1))
  │     │   result = Swish(x1) × x2
  │     │
  │     └── V2（变体）:
  │         x1' = clamp(x1, -clampLimit, clampLimit)
  │         x2' = clamp(x2, -clampLimit, clampLimit) + gluBias
  │         Swish(x1') = x1' / (1 + exp(-gluAlpha × x1'))
  │         result = Swish(x1') × x2'
  │
  ├── 找每32个元素的block中的最大指数 ──→ max_exp (每32元素1个)
  │     │
  │     ├── OCP 算法 (scaleAlg=0):
  │     │   对 block 内 32 个元素的指数取最大值
  │     │   处理 INF/NaN 特殊值
  │     │
  │     └── cuBLAS 算法 (scaleAlg=1):
  │       对 block 内 32 个元素的 abs 取最大值
  │       再做归一化计算
  │
  ├── 计算缩放因子 ──→ scale (FLOAT8_E8M0)
  │     │
  │     ├── OCP 算法: scale = max(0, max_exp - target_type_max_exp)
  │     │   其中 max_exp 和 target_type_max_exp 均为 E8M0 格式的指数值
  │     │
  │     └── cuBLAS 算法: scale = max_exp_in_target / 4 * 2^(-127...)
  │       更复杂的归一化流程，适用于 cuBLAS 兼容场景
  │
  └── 量化数据 ──→ y (FP4/FP8)
        │
        ├── FP4 路径 (ComputeData):
        │   input × (1/scale)  → cast 到 FP4 (E2M1 或 E1M2)
        │   支持 RINT/ROUND/FLOOR 三种舍入模式
        │   对于 FP4_E1M2 特殊处理：先乘4，计算完再除4
        │
        └── FP8 路径 (ComputeDataF8):
           input × (1/scale)  → 升 FP32 计算 → cast 到 FP8 (E4M3 或 E5M2)
```

## 各模块详解

### 1. 算子原型 (swiglu_mx_quant_proto.h)

声明算子的输入、输出和属性：

- **输入**: x (ND), group_index (ND, optional)
- **输出**: y (ND), mxscale (ND)
- **属性**: activate_dim, activate_left, swiglu_mode, clamp_limit, glu_alpha, glu_bias, axis, dst_type, round_mode, block_size(固定32), scale_alg

### 2. 形状推导 (swiglu_mx_quant_infershape.cpp)

核心逻辑：

```
输出 y 的 shape 与输入 x 相同，但 activate_dim 维度减半
输出 mxscale 的 shape 基于 y 的 shape：
  - 在 axis 维度上做 ceil(dim / 32)
  - 最后一维扩展为 2（packed 存储，每16位存2个E8M0）
```

### 3. Tiling 计算 (swiglu_mx_quant_tiling_arch35)

Tiling 是编译期执行的预处理步骤，计算运行时参数：

**合轴（Axis Merging）**：
将任意维度的输入合并为三维 `[1, dim1, dim2]`：
- `dim1` = activate_dim 之前所有维度的乘积
- `dim2` = activate_dim 维度的大小

**UB 空间预算**：
计算每个迭代需要的 UB 空间（以 bytes 为单位）：
```
输入 x buffer: basicDim1 × basicDim2 × 2 × sizeof(FP16)    (x1和x2)
输出 y buffer: basicDim1 × basicDim2 × sizeof(target)        (FP4时0.5byte)
输出 scale buffer: basicDim1 × basicDim2 / 32 × sizeof(E8M0)
SwiGLU buffer: basicDim1 × basicDim2 × sizeof(FP16)
中间 buffer: max_exp + reciprocal_scale
```

**核间负载均衡**：
- 将 dim1 维度的任务按行分到所有可用核
- 前核组（front cores）多处理一行
- 后核组（tail cores）少处理一行
- 例如：172 行 ÷ 64 核 = 2 行/核余 44 行
  → 前 44 核每核处理 3 行，后 20 核每核处理 2 行

### 4. Kernel 实现 (swiglu_mx_quant_last_last.h)

#### 4.1 数据流

```
Global Memory (GM)                Local Memory (UB)
─────────────────                 ────────────────
xGm_ (输入)   ──CopyIn──→     inQuex_ (输入队列)
                                  │
                           SwiGLU 计算 (FP32精度)
                                  │
                           MX 量化计算
                                  │
                              outQuey_ (输出y队列)
yGm_ (输出y)  ←──CopyOut────      │
                              outQueScale_ (输出scale队列)
scaleGm_ (scale)←──CopyOut───┘
```

#### 4.2 CopyIn（数据加载）

根据 `swigluMode` 决定加载方式：
- **swigluMode=0**: 将输入沿 activate_dim 均分为两半，分别加载到 x1 和 x2 buffer
- **swigluMode=1**: 奇偶分割，每两个元素取一个

#### 4.3 SwiGLU 计算

**ComputeVfSwigluV1（标准 SwiGLU）**：

```
Swish(x1) = x1 / (1 + exp(-x1))
result = Swish(x1) × x2
```

计算过程（全部在 FP32 精度下）：
1. 加载 x1, x2 → 寄存器
2. Cast 到 FP32
3. `neg = -x1`
4. `exp = exp(neg)`
5. `denom = 1 + exp`
6. `sigmoid = x1 / denom`
7. `result = sigmoid × x2`
8. Cast 回原始精度 → 写回 UB

**ComputeVfSwigluV2（变体 SwiGLU）**：

```
x1' = clamp(x1, -clampLimit, clampLimit)
x2' = clamp(x2, -clampLimit, clampLimit) + gluBias
Swish(x1') = x1' / (1 + exp(-gluAlpha × x1'))
result = Swish(x1') × x2'
```

#### 4.4 动态块级 MX 量化

**步骤 1: 找最大指数（ComputeVfMaxExpVf）**

- 输入为 SwiGLU 计算结果
- 每 256 个元素为一次处理单位，内部以 32 个元素为 1 个 block
- 提取每个元素的指数
- 对每个 block 内的 32 个指数取最大值（`ReduceMaxWithDataBlock`）
- 特殊值处理：INF/NaN 的指数设为全 1

**步骤 2: 计算缩放因子（ComputeScale）**

OCP 算法（scale store=E8M0 format）：
```
shared_exp = max_exp - target_type_max_exp    // 需要缩放的量
scale = shared_exp >> 7                        // 提取高5位作为E8M0
scale = clamp(scale, 0, 255)                   // 限制到E8M0范围
half_scale = BF16_EXP_BIAS - shared_exp        // 用于量化的倒数

// 特殊值处理：
// INF/NaN → scale = 0xFF (全1)
// 全零block → scale = 0x00 (全0)
// shared_exp=0 (不用缩放) → half_scale = 特殊值
```

**cuBLAS 算法（ComputeScaleBLAS）**：

```
max_abs = max(|element|)                        // 取绝对值最大值
normalized = max_abs / dtype_max                // 除以目标类型最大值
exp = extract_exp(normalized)                   // 提取指数
man = extract_man(normalized)                   // 提取尾数
scale = adjust_by_exp_and_man(exp, man)         // 精细调整
```

**步骤 3: 量化数据**

FP4 路径 (ComputeData)：
1. 加载 SwiGLU 结果和 scale
2. Cast 到 FP32（如果是 FP16 输入）
3. `scaled = input × half_scale`
4. FP4_E1M2 特殊情况：`scaled × 4` → 量化 → `÷ 4`
5. Cast 到目标 FP4 类型
6. 处理负零、特殊值

FP8 路径 (ComputeDataF8)：
1. 加载 SwiGLU 结果和 scale
2. FP16 输入时升 FP32，BF16 时直接在原始精度计算
3. Cast 到 FP8（使用 SAT 饱和模式）
4. 打包写回

### 5. Kernel 入口 (swiglu_mx_quant_apt.cpp)

根据 TilingKey 分派到不同模板实例化：
- TilingKey = 1000 + groupIndexType×100 + activateDimIndex×10 + axisIndex
- 1000: activate_dim=-1, axis=-1, 无 group_index
- 1100: activate_dim=-1, axis=-1, group_index(int32)
- 1200: activate_dim=-1, axis=-1, group_index(int64)

## 性能优化策略

### 1. 流水线并行（Pipeline）
CopyIn → Compute → CopyOut 三级流水线，通过 `TQue` 双缓冲实现计算与数据传输重叠。

### 2. 向量化计算
使用 AscendC MicroAPI 的向量指令，单条指令处理 128 个元素（Vector Length = 128）。

### 3. FP32 中间计算
SwiGLU 计算在 FP32 精度下进行，避免精度损失。

### 4. 负载均衡
前核/后核调度策略，使各核心处理的数据量差异不超过 1 基本块。

### 5. 对齐优化
数据按 32 字节（UbBlockSize）对齐，减少内存访问开销。

## 数据类型转换关系

```
输入精度       →  中间精度                 →  计算精度      →  目标精度
FLOAT16          BFLOAT16                FLOAT32         FP4_E2M1
BFLOAT16                                                                 FP4_E1M2
                                                                          FP8_E4M3FN
                                                                          FP8_E5M2
```

## 核心概念详解

### 1. 激活轴（activate_dim）与量化轴（axis）

#### 激活轴 activate_dim

**定义**：SwiGLU 计算时，输入 x 沿哪个维度均分为 x1 和 x2 两半。

**取值规则**（以 2D 输入 `[rows, cols]` 为例）：

| activate_dim | 物理含义 | 分割方式 |
|-------------|---------|---------|
| `-1`（尾轴） | 沿最后一列维度分割 | `x1 = x[:, :cols/2]`, `x2[:, cols/2:]` |
| `-2`（倒数第二轴） | 沿行维度分割 | `x1[:rows/2, :]`, `x2[rows/2:, :]` |

**合轴机制**（Axis Merging）：
对于 N 维输入，Tiling 阶段先将 shape 合成为三维 `[dim0, dim1, dim2]`：

```
activate_dim = -1 时：
  输入 [a, b, c, d, e, f, g]
→ 合轴 [1, a×b×c×d×e×f, g]
  dim0=1(占位), dim1=前序轴乘积(前序轴), dim2=激活轴

activate_dim = -2 时：
  输入 [a, b, c, d, e, f, g]
→ 合轴 [a×b×c×d×e, f, g]
  dim0=前序轴乘积, dim1=激活轴, dim2=最后一维
```

**SwiGLU 分割**：始终沿合轴后的 dim1（激活轴）进行均分。

#### 量化轴 axis

**定义**：MX 量化时，沿哪个维度以 32 元素为一个 block 计算缩放因子。

| axis | 物理含义 | block 划分方式 |
|------|---------|---------------|
| `-1`（尾轴） | 沿最后一列维度划分 block | `blocks = ceil(dim2 / 32)` |
| `-2`（倒数第二轴） | 沿倒数第二维划分 block | `blocks = ceil(dim1 / 32)` |

#### 四种组合场景

| activate_dim | axis | 场景说明 | 当前支持状态 |
|:---:|:---:|----------|:----------:|
| -1 | -1 | SwiGLU 沿最后一维分割，量化也沿最后一维 | ✅ 已实现 |
| -1 | -2 | SwiGLU 沿最后一维，量化沿倒数第二维 | ❌ 未实现 |
| -2 | -1 | SwiGLU 沿倒数第二维，量化沿最后一维 | ❌ 代码框架预留 |
| -2 | -2 | SwiGLU 和量化都沿倒数第二维 | ❌ 未实现 |

> **当前代码限制**：Tiling 阶段 `ParseAttrs()` 中对 `activateDim!=-1` 和 `axis!=-1` 均返回 `GRAPH_FAILED`。但 TilingKey 编码公式（`1000 + groupIndexType×100 + activateDimIndex×10 + axisIndex`）已经为 4 种组合预留了分支位，表明架构设计上支持扩展。

### 2. group_index 详解

#### 定义与用途

`group_index` 是可选输入，用于 **MoE（Mixture of Experts，混合专家模型）路由场景**。

在 MoE 结构中：
- 多个"专家"（Expert）子网络并行处理不同的 token
- 路由网络决定每个 token 分配到哪个专家
- `group_index` 记录每个专家分配到的 token 数量

**数据结构**：一维张量 `[groupNum]`，取值范围 `[1, 256]`

**示例**：

```
group_index = [3, 5, 2]
含义：
  - 专家 0 分到 3 个 token（行 0-2）
  - 专家 1 分到 5 个 token（行 3-7）
  - 专家 2 分到 2 个 token（行 8-9）
  - sum(group_index) = 10 = 输入的总行数
```

#### group_index 的两种模式

| group_mode | 模式 | 说明 |
|:---:|------|------|
| 0 | count 模式 | 每个元素直接表示该组的行数 ✅ 当前支持 |
| 1 | cumsum 模式 | 每个元素表示截止到该组的累计行数（预留） |

#### 两种数据类型

| 类型 | TilingKey | 说明 |
|:---:|:---------:|------|
| int32 | 1100 | group_index 元素为 32 位整数 |
| int64 | 1200 | group_index 元素为 64 位整数 |

### 3. 激活轴-2 + 量化轴-1 场景深度分析

#### 场景描述

```
activate_dim = -2   (激活分割在倒数第二维)
axis = -1                  (量化在最后一维)
group_index = 存在   (MoE 分组)
```

以最常见的 LLM MoE 场景为例（2D 输入）：

```
输入 x shape: [num_tokens, 2 × hidden_dim]
                  ↑                  ↑
          activate_dim=-2      axis=-1(量化轴)

Tiling 合轴后: [1, num_tokens, 2×hidden_dim]
                  ↑     ↑            ↑
                dim0  dim1(激活轴)  dim2

SwiGLU 后: [1, num_tokens, hidden_dim]
                            ↑
                      量化沿 dim2 以32为block
```

#### 为何要求 x 必须是 2 维？

当 `group_index` 存在且 `activate_dim=-2, axis=-1` 时，输入 x **必须为 2 维**，原因如下：

**1. group_index 到数据的映射关系**
```
group_index = [g0, g1, ..., gk]    // 每个组的路由行数
  ↓ 映射
dim0 (激活轴) 上的行数 = sum(g0, g1, ..., gk) = num_tokens
```

group_index 是一维数组，每个元素对应一个组的行计数。这些行计数必须直接索引到激活维度的行索引上。如果输入是 3 维或更高维度（如 `[batch, seq_len, 2×hidden_dim]`），则 group_index 无法唯一确定每个 batch 或每个序列位置的行分配，因为存在多层级索引歧义。

**2. 合轴后的维度对应关系**

```
激活轴 = -2  →  合轴后 dim1 = 激活轴
量化轴 = -1  →  合轴后 dim2 = 量化轴

当 x 为 2 维 [R, 2×C]:
  - 合轴后: [1, R, 2×C]  →  dim1=R, dim2=2×C
  - group_index 元素之和  ==  R  ✓  一一对应

当 x 为 3 维 [B, S, 2×C]:
  - 合轴后: [B, S, 2×C]  →  dim1=S, dim2=2×C
  - group_index 元素之和  ==  S  →  但 B 个 batch 共享同一组划分？
  - 歧义：每个 batch 是否独立分组？group_index 无法表达跨 batch 分组
```

**3. 核间负载均衡要求**

`group_index` 模式下，kernel 在运行时（`InitGroupIndex()` 方法）通过 `allReduce` 在所有核之间同步 `group_index` 的总行数，然后动态计算每个核处理的行段。如果 x 不是 2D，核间任务的分割会变得异常复杂（需要跨多个维度做负载均衡）。

#### 为何需要激活轴-2，量化轴-1 这个场景？

该场景针对 **MoE 推理中的激活值量化**而设计：

```
LLM MoE Layer 典型数据流:

输入 tokens → Router → Expert 0 (处理 g0 个 token)
                      → Expert 1 (处理 g1 个 token)
                      → Expert 2 (处理 g2 个 token)
                                ↓
                    每个 Expert 内部有 SwiGLU + 量化

数据排布:
  [token_0, token_1, ..., token_{N-1}]     ← 行 = 不同 token
  [feature_0, feature_1, ..., feature_{2H-1}]  ← 列 = 2×隐藏维度

  activate_dim=-2: 沿行（token）进行 SwiGLU 分割？
```

**纠正说明**：仔细分析代码后，`activate_dim=-2` 在 `axis=-1` 的组合下，激活轴 dim1 是"倒数第二维"，这在 MoE 路由后的 `[num_tokens, 2×hidden_dim]` 2D 输入中就是 dim0（行方向）：

```
输入 x: [total_tokens, 2 * hidden_dim]
activate_dim = -2 → 激活轴 = dim0（行方向）
axis = -1         → 量化轴 = dim1（列方向）

SwiGLU 激活沿 dim0 分割:
  x1 = x[:total_tokens/2, :]
  x2 = x[total_tokens/2:, :]
  → 对前一半 token 和后一半 token 分别做 Swish(x1) × x2

量化沿 dim1（每32个 feature 一个 block）:
  y = quantize(swiglu_result, axis=-1)
```

这是为支持 **MoE + 激活量化的垂直融合** 而设计的场景预留。

#### 尚未加上的约束

当前代码中，以下约束尚未在 `swiglu_mx_quant_infershape.cpp` 中实现：

```cpp
// 待添加的约束检查逻辑（伪代码）
if (activateDim == -2 && axis == -1 && group_index 存在) {
    // group_index模式下，激活轴-2/量化轴-1要求输入必须是2维
    if (xShape.dimNum != 2) {
        OP_LOGE(..., "When activate_dim=-2, axis=-1 and group_index exists, "
                     "input x must be 2D, but got %ldD.", xShape.dimNum);
        return GRAPH_FAILED;
    }
    // 且 group_index 元素之和必须等于 dim0 的大小
    // 该检查在 kernel 运行时通过 allReduce 动态校验
}
```

#### TilingKey 编码的未来扩展

```
TilingKey = 1000 + groupIndexType × 100 + activateDimIndex × 10 + axisIndex

activateDimIndex: 0 → -1, 1 → -2
axisIndex: 0 → -1, 1 → -2

可能的 TilingKey（未来扩展后）：
  1000: activate_dim=-1, axis=-1, 无group_index
  1010: activate_dim=-1, axis=-2, 无group_index
  1100: activate_dim=-1, axis=-1, group_index(int32)
  1110: activate_dim=-1, axis=-2, group_index(int32)
  1200: activate_dim=-1, axis=-1, group_index(int64)
  1210: activate_dim=-1, axis=-2, group_index(int64)
  
  1310: activate_dim=-2, axis=-2, 无group_index
  1410: activate_dim=-2, axis=-2, group_index(int32)
  1510: activate_dim=-2, axis=-2, group_index(int64)
  
  1300: activate_dim=-2, axis=-1, 无group_index
  1400: activate_dim=-2, axis=-1, group_index(int32)
  1500: activate_dim=-2, axis=-1, group_index(int64)

```

当前代码仅实现了 1000、1100、1200 三个分支（activate_dim=-1, axis=-1 的三种子场景）。
其余分支为架构预留，需要后续扩展实现对应的 kernel 模板代码。

## 代码阅读导航

| 文件 | 阅读顺序 | 关键函数 |
|------|---------|---------|
| swiglu_mx_quant_proto.h | 1 | 算子原型声明 |
| swiglu_mx_quant_def.cpp | 2 | 数据类型组合 |
| swiglu_mx_quant_infershape.cpp | 3 | InferShape, InferDataType |
| swiglu_mx_quant_tiling_arch35.h/cpp | 4 | CalculateTiling, PreProcess |
| swiglu_mx_quant_common.h | 5 | 常量与 CastTrait |
| swiglu_mx_quant_tiling_data.h | 6 | TilingData 结构 |
| swiglu_mx_quant_apt.cpp | 7 | Kernel 入口 |
| swiglu_mx_quant_last_last.h | 8 | 核心算法实现 |

建议按上述顺序阅读，从算子定义到 Tiling 策略再到 Kernel 实现，逐步深入。