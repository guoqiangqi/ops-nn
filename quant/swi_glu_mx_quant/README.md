# swi_glu_mx_quant

## 产品支持情况

| 产品                                                         |  是否支持   |
| :----------------------------------------------------------- |:-------:|
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×    |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×    |
| <term>Atlas 推理系列产品</term>                             |    ×    |
| <term>Atlas 训练系列产品</term>                              |    ×    |
| <term>Kirin X90 处理器系列产品</term> | × |
| <term>Kirin 9030 处理器系列产品</term> | × |

## 功能说明

### 算子功能

**swi_glu_mx_quant** 是一个融合算子，实现了 SwiGLU 激活函数与动态块量化的组合计算。该算子先对输入计算 SwiGLU 激活函数，然后对结果进行基于块的动态量化，输出低精度的 FP4/FP8 张量和对应的缩放因子。

**计算流程**:

```
输入 x ──→ SwiGLU 激活 ──→ 动态块量化 ──→ 输出 y + mxscale
```

**阶段 1：SwiGLU 激活函数**

```
gate, hidden = split(x, dim=dim)  # 在指定维度上将 x 均分为两部分
swish = sigmoid(gate) * gate       # Swish 激活
act = swish * hidden               # 门控线性单元
```

**阶段 2：动态块量化**

将 SwiGLU 的输出按指定轴的 `blockSize` 分块，每个块独立计算缩放因子并进行量化：

```
# 将 act 按 axis 维度的 blockSize 分块
for each block in act沿axis维度的分块:
    mxscale[block_idx] = max(abs(block))  # 计算块内最大值作为缩放因子
    y[block_idx] = block / mxscale[block_idx]  # 量化到目标低精度类型
```

**组合公式**:

$$
\begin{aligned}
\text{gate}, \text{hidden} &= \text{split}(x, \text{dim}=dim) \\
\text{swish} &= \sigma(\text{gate}) \odot \text{gate} \\
\text{act} &= \text{swish} \odot \text{hidden} \\
\text{mxscale}_i &= \max_{j \in \text{block}_i}(|\text{act}_j|) \\
y_i &= \text{Cast}_{\text{dst\_type}}(\text{act}_i / \text{mxscale}_i)
\end{aligned}
$$

### 融合价值

- **减少内存访问**: SwiGLU 的中间结果保留在 UB 缓冲区，直接进行量化，避免写回全局内存
- **降低启动开销**: 一个算子完成两个操作，减少算子启动次数
- **提升性能**: 通过融合优化和数据复用，提高整体计算效率

### 与其他算子的区别

| 算子 | 量化类型 | 输出类型 | 使用场景 |
|------|----------|----------|----------|
| swi_glu_quant | 静态/动态 INT8/INT4 | INT8, INT4 | MoE 场景 |
| swi_glu_mx_quant | 动态 FP4/FP8 | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 | 通用场景 |

## 参数说明

### 输入参数

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|--------|-----------|------|----------|----------|
| x | 输入 | 输入张量，在 dim 维度上的尺寸必须是 2 的倍数 | FLOAT16, BFLOAT16 | ND (1-7维) |

### 输出参数

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|--------|-----------|------|----------|----------|
| y | 输出 | 量化后的输出张量，形状为 SwiGLU 输出的一半（沿 dim 维度） | FLOAT4_E2M1, FLOAT4_E1M2, FLOAT8_E4M3FN, FLOAT8_E5M2 | ND |
| mxscale | 输出 | 每个量化块的缩放因子 | FLOAT8_E8M0 | ND |

**mxscale 形状计算**:

```
假设:
- act_shape = SwiGLU(x) 的形状
- axis = 量化轴（默认 -1，表示最后一维）
- blockSize = 块大小（默认 32）

则:
mxscale_shape = act_shape
mxscale_shape[axis] = ceil(act_shape[axis] / blockSize)
mxscale_shape[-1] = (mxscale_shape[-1] + 1) // 2  # 打包存储
mxscale_shape = mxscale_shape + [2]  # 最后一维扩展为 2（实部和虚部）
```

### 属性参数

| 属性名 | 类型 | 默认值 | 范围 | 描述 |
|--------|------|--------|------|------|
| dim | INT64 | -1 | [-rank, rank-1] | SwiGLU 的分割维度，在此维度上将输入均分为两部分 |
| axis | INT64 | -1 | [-rank, rank-1] | 量化轴，沿此维度进行分块量化 |
| roundMode | STRING | "rint" | "rint", "floor", "round" | 舍入模式，用于量化时的类型转换 |
| dstType | INT64 | 0 | 0-3 | 目标量化类型：0=FP4_E2M1, 1=FP4_E1M2, 2=FP8_E4M3FN, 3=FP8_E5M2 |
| blockSize | INT64 | 32 | 仅支持32 | 必须是 32 |
| scaleAlg | INT64 | 0 | 0-1 | 缩放算法：0=OCP/cuBLAS（使用最大值和次大值），1=Max Only（仅使用最大值） |

## 约束说明

### 输入约束

| 约束项 | 约束条件 |
|--------|----------|
| 输入维度 | 支持 1-7 维张量 |
| dim 维度尺寸 | 在 dim 指定维度上的尺寸必须能被 2 整除 |
| 块大小 | blockSize 必须是 32 |
| FP4 输出 | 当 dstType 为 FP4 类型时，最后一维必须能被 2 整除（用于打包存储） |

### 数据类型约束

| 输入类型 | 支持的输出类型 |
|----------|----------------|
| FLOAT16  | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 |
| BFLOAT16 | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 |

### 舍入模式约束

| 输出类型 | 支持的舍入模式 |
|----------|----------------|
| FP4_E2M1 | rint, floor |
| FP4_E1M2 | rint, floor |
| FP8_E4M3FN | rint, floor, round |
| FP8_E5M2 | rint, floor, round |

### 形状约束示例

假设输入形状为 `[batch, seq_len, hidden_dim * 2]`，`dim=-1`，`axis=-1`，`blockSize=32`：

```
输入 x:           [batch, seq_len, hidden_dim * 2]
SwiGLU 输出 act:  [batch, seq_len, hidden_dim]
量化块数量:       ceil(hidden_dim / 32)
输出 y:           [batch, seq_len, hidden_dim]
输出 mxscale:     [batch, seq_len, (ceil(hidden_dim/32)+1)//2, 2]
```

## 实现方案

### 目录结构

```
swi_glu_mx_quant/
├── README.md                               # 本文档
├── CMakeLists.txt                          # 主构建配置
├── docs/                                   # 文档目录
│   └── aclnnSwiGluMxQuant.md              # API 文档
├── op_graph/                               # 图模式定义
│   ├── CMakeLists.txt
│   └── swi_glu_mx_quant_proto.h           # 算子原型定义
├── op_host/                                # 主机端实现
│   ├── CMakeLists.txt
│   ├── swi_glu_mx_quant_def.cpp           # 算子定义
│   ├── swi_glu_mx_quant_infershape.cpp    # 形状推断
│   └── arch35/
│       ├── swi_glu_mx_quant_tiling_arch35.cpp   # Tiling 实现
│       └── swi_glu_mx_quant_tiling_arch35.h    # Tiling 数据结构
├── op_kernel/                              # 核算子实现
│   ├── CMakeLists.txt
│   ├── swi_glu_mx_quant.cpp               # Kernel 入口（TilingKey 分发）
│   └── arch35/
│       ├── swi_glu_mx_quant_common.h      # 公共头文件
│       ├── swi_glu_mx_quant_regbase.h     # Regbase 主实现
│       ├── swi_glu_mx_quant_not_tail_axis.h  # 非尾轴实现
│       └── swi_glu_mx_quant_tail_axis.h      # 尾轴实现
└── examples/                               # 示例代码
    └── test_aclnn_swi_glu_mx_quant.cpp   # ACLNN 调用示例
```

### Tiling 设计

#### TilingData 数据结构

```cpp
BEGIN_TILING_DATA_DEF(SwiGluMxQuantTilingData)
    // 基础参数
    TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);         // 总核数
    TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);          // 实际使用核数
    TILING_DATA_FIELD_DEF(int64_t, blockDim);             // Block 维度

    // SwiGLU 相关参数
    TILING_DATA_FIELD_DEF(int64_t, splitDim);             // 分割维度
    TILING_DATA_FIELD_DEF(int64_t, halfSize);             // 分割后的大小

    // 量化相关参数
    TILING_DATA_FIELD_DEF(int64_t, axis);                 // 量化轴
    TILING_DATA_FIELD_DEF(int64_t, blockSize);            // 块大小
    TILING_DATA_FIELD_DEF(int64_t, blockSizeNumInAxis);   // 轴上块数
    TILING_DATA_FIELD_DEF(int64_t, isTailAxis);           // 是否尾轴
    TILING_DATA_FIELD_DEF(int64_t, roundMode);            // 舍入模式
    TILING_DATA_FIELD_DEF(int64_t, dstType);              // 目标类型
    TILING_DATA_FIELD_DEF(int64_t, scaleAlg);             // 缩放算法

    // 内存对齐参数
    TILING_DATA_FIELD_DEF(int64_t, mAlignSize);           // M 轴对齐大小
    TILING_DATA_FIELD_DEF(int64_t, nAlignSize);           // N 轴对齐大小

    // 数据形状信息
    TILING_DATA_FIELD_DEF(int64_t, inputM);               // 输入 M 维度
    TILING_DATA_FIELD_DEF(int64_t, inputN);               // 输入 N 维度
    TILING_DATA_FIELD_DEF(int64_t, inputK);               // 输入 K 维度（split 后）

    // TilingKey
    TILING_DATA_FIELD_DEF(uint64_t, tilingKey);

    // 优化标志
    TILING_DATA_FIELD_DEF(int64_t, useDoubleBuffer);      // 是否使用双缓冲
    TILING_DATA_FIELD_DEF(int64_t, useFusion);            // 是否使用融合优化
END_TILING_DATA_DEF
```

### TilingKey 设计

#### 编码规则

```
┌────────┬────────┬────────┬────────┬────────┬────────┐
│ Bit 63-60 │ Bit 59-56 │ Bit 55-52 │ Bit 51-48 │ Bit 47-44 │ Bit 43-0 │
│ 数据类型  │ 量化类型  │ 轴类型    │ 舍入模式  │ 策略标志  │ 保留      │
└────────┴────────┴────────┴────────┴────────┴────────┘
```

- **Bit 63-60**: 输入数据类型（1=FP16, 2=BF16）
- **Bit 59-56**: 量化输出类型（0=FP4_E2M1, 1=FP4_E1M2, 2=FP8_E4M3FN, 3=FP8_E5M2）
- **Bit 55-52**: 轴类型（0=尾轴, 1=非尾轴）
- **Bit 51-48**: 舍入模式（0=rint, 1=floor, 2=round）
- **Bit 47-44**: 策略标志（0=基础, 1=融合优化, 2=高性能）
- **Bit 43-0**: 保留

#### 枚举定义示例

```cpp
enum class SwiGluMxQuantTilingKey : uint64_t {
    // FP16 输入 + FP4_E2M1 输出
    FP16_FP4_E2M1_TAIL_AXIS_RINT_BASE = 0x1000000000000000,
    FP16_FP4_E2M1_NOT_TAIL_AXIS_RINT_BASE = 0x1010000000000000,

    // FP16 输入 + FP8_E4M3FN 输出 + 融合优化
    FP16_FP8_E4M3FN_TAIL_AXIS_RINT_FUSION = 0x1021000000000000,
    FP16_FP8_E4M3FN_NOT_TAIL_AXIS_RINT_FUSION = 0x1022000000000000,

    // BF16 输入
    BF16_FP4_E2M1_TAIL_AXIS_RINT_BASE = 0x2000000000000000,
    BF16_FP8_E4M3FN_NOT_TAIL_AXIS_RINT_FUSION = 0x2022000000000000,

    // ... 更多组合
};
```

#### tiling切分策略

### Kernel 实现（Regbase）

#### 实现概述

使用 Regbase 编程模型，针对 Ascend 950 (arch35) 芯片优化：

1. **融合计算**: SwiGLU 和量化在同一个 Kernel 中完成，中间结果保留在 UB
2. **向量化计算**: 使用 MicroAPI 接口进行批量数据处理
3. **多策略优化**: 支持尾轴/非尾轴、基础/融合/高性能等多种优化策略

#### 计算流程

```
┌─────────────────────────────────────────────────────────────┐
│  1. 数据输入                                                  │
│     从全局内存读取输入 x 到 UB 缓冲区                          │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  2. SwiGLU 计算                                               │
│     a. Split: 将 x 在 dim 维度分为 gate 和 hidden              │
│     b. Sigmoid: sigmoid(gate)                                │
│     c. Multiply 1: sigmoid(gate) * gate                      │
│     d. Multiply 2: swish * hidden                            │
│     → 结果保留在 UB，不写回全局内存                            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  3. 动态块量化                                                │
│     a. 按 axis 维度的 blockSize 分块                           │
│     b. 对每个块:                                               │
│        - 计算最大值作为缩放因子 mxscale                        │
│        - 将块内元素除以缩放因子                                │
│        - 转换到目标低精度类型                                  │
│     c. 输出量化的 y 和 mxscale                                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  4. 数据输出                                                  │
│     将量化的 y 和 mxscale 写回全局内存                         │
└─────────────────────────────────────────────────────────────┘
```

#### 核心实现模板

```cpp
template <typename T, typename ComputeT, typename QuantT, bool IsTailAxis>
class SwiGluMxQuantRegbase {
public:
    __aicore__ inline void Init(GM_ADDR x_gm, GM_ADDR y_gm, GM_ADDR mxscale_gm,
                                GM_ADDR workspace_gm, const Tiling* tiling, TPipe* tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void SwiGLUCompute(LocalTensor<T> gate, LocalTensor<T> hidden,
                                         LocalTensor<T> out);
    __aicore__ inline void QuantizeCompute(LocalTensor<T> input, LocalTensor<QuantT> output,
                                          LocalTensor<float> mxscale, int64_t axisSize);
    __aicore__ inline void ComputeMaxScale(LocalTensor<T> block, LocalTensor<float>& scale);

    // 数据成员
    GlobalTensor<T> x_gm_;
    GlobalTensor<QuantT> y_gm_;
    GlobalTensor<float> mxscale_gm_;
    LocalTensor<T> x_ub_;
    LocalTensor<T> swi_glu_ub_;
    LocalTensor<QuantT> y_ub_;
    LocalTensor<float> mxscale_ub_;
    LocalTensor<ComputeT> compute_ub_;
    const Tiling* tiling_;
    TPipe* pipe_;
};
```

### 性能优化策略

#### 1. 融合优化
- **中间结果驻留 UB**: SwiGLU 的计算结果保留在 UB 中，直接进行量化
- **计算流水线**: SwiGLU 和量化计算流水线化执行
- **内存复用**: 复用计算缓冲区，减少 UB 占用

#### 2. 切分策略
根据数据大小选择最优切分策略：
- **小数据**: 单核处理，避免核间通信开销
- **中等数据**: 多核切分 M 轴（batch 维度）
- **大数据**: 多核切分 M 轴和 N 轴（batch 和序列长度维度）

#### 3. 向量化优化
- **批处理**: 使用 MicroAPI 的批量处理能力
- **双缓冲**: 使用双缓冲机制提高吞吐
- **数据预取**: 预取下一批数据到 UB

#### 4. 特殊优化
- **尾轴优化**: 针对尾轴场景（axis=-1）的专门优化
- **小尾/大尾优化**: 根据 tail 大小选择不同的优化策略
- **FP8 特化**: 针对 FP8 量化的专门优化路径

## 调用说明

### ACLNN 调用

```cpp
// 参考 examples/test_aclnn_swi_glu_mx_quant.cpp
#include "aclnn_op.h"

// 创建输入输出 Tensor
aclTensor* x = ...;    // 输入: [batch, seq_len, hidden_dim * 2], FLOAT16/BF16
aclTensor* y = ...;    // 输出: [batch, seq_len, hidden_dim], FP4/FP8
aclTensor* mxscale = ...; // 输出: [batch, seq_len, ceil(hidden_dim/32)+1)//2, 2], FLOAT8_E8M0

// 设置属性
int64_t dim = -1;              // 默认最后一维分割
int64_t axis = -1;             // 默认最后一维量化
const char* roundMode = "rint"; // 舍入模式
int64_t dstType = 0;           // FP4_E2M1
int64_t blockSize = 32;        // 块大小
int64_t scaleAlg = 0;          // OCP/cuBLAS 算法

// 调用算子
aclnnStatus status = aclnnSwiGluMxQuant(
    x, dim, axis, roundMode, dstType, blockSize, scaleAlg,
    y, mxscale,
    workspace, workspaceSize,
    executorStream);
```

### 图模式调用

通过算子 IR（Intermediate Representation）构图：

```python
# 伪代码示例
from te import tvm

# 定义算子
x = tvm.placeholder(shape, dtype='float16', name='x')
y, mxscale = swi_glu_mx_quant(
    x,
    dim=-1,
    axis=-1,
    round_mode='rint',
    dst_type=0,
    block_size=32,
    scale_alg=0
)

# 构建计算图
s = tvm.create_schedule(y.op)
```

## 开发计划

### 开发阶段

| 阶段 | 任务 | 预计工作量 |
|------|------|-----------|
| 阶段 1 | Proto 定义 | 0.5 天 |
| 阶段 2 | Def 配置 | 0.5 天 |
| 阶段 3 | InferShape 实现 | 1 天 |
| 阶段 4 | Tiling 实现 | 2 天 |
| 阶段 5 | Kernel 实现 | 3 天 |
| 阶段 6 | 配置文件 | 0.5 天 |
| 阶段 7 | CMakeLists.txt | 0.5 天 |
| 阶段 8 | 单元测试 | 2 天 |
| **总计** | | **10 天** |

### 验证阶段

| 阶段 | 任务 | 预计工作量 |
|------|------|-----------|
| 阶段 1 | 编译验证 | 0.5 天 |
| 阶段 2 | 功能测试 | 1 天 |
| 阶段 3 | 精度验证（DYN_GOLD 100%） | 1 天 |
| 阶段 4 | 性能优化 | 2 天 |
| **总计** | | **4.5 天** |

## 参考资源

### 参考算子

| 算子 | 路径 | 参考内容 |
|------|------|----------|
| swi_glu | /home/code/ops-nn/activation/swi_glu | SwiGLU 激活函数实现 |
| dynamic_mx_quant | /home/code/ops-nn/quant/dynamic_mx_quant | 动态块量化实现 |

### 技能文档

| 技能 | 参考内容 |
|------|----------|
| ops-regbase | Regbase 编程指南 |
| ops-implementation | 算子实现指南 |
| ops-workflow | 算子开发流程 |

### 平台文档

| 文档 | 路径 |
|------|------|
| Ascend C API 文档 | asc-devkit/docs/ |
| atvoss 模板库 | opbase/pkg_inc/op_common/atvoss/ |

---

**版本**: v1.0
**更新日期**: 2026-03-03
**维护者**: 算子开发团队
