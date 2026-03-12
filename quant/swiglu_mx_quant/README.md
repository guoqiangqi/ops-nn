# swiglu_mx_quant

## 产品支持情况

| 产品                                                         |  是否支持   |
| :----------------------------------------------------------- |:-------:|
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×    |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×    |
| <term>Atlas 推理系列产品</term>                             |    ×    |
| <term>Atlas 训练系列产品</term>                              |    ×    |
| <term>Kirin X90 处理器系列产品</term> | × |
| <term>Kirin 9030 处理器系列产品</term> | × |

## 功能说明

### 算子功能

**swiglu_mx_quant** 是一个融合算子，实现了 SwiGLU 激活函数与动态块量化的组合计算。该算子先对输入计算 SwiGLU 激活函数，然后对结果进行基于块的动态量化，输出低精度的 FP4/FP8 张量和对应的缩放因子。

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
    scale[block_idx] = max(abs(block))  # 计算块内最大值作为缩放因子
    y[block_idx] = block / scale[block_idx]  # 量化到目标低精度类型
```

**组合公式**:

$$
\begin{aligned}
\text{gate}, \text{hidden} &= \text{split}(x, \text{dim}=dim) \\
\text{swish} &= \sigma(\text{gate}) \odot \text{gate} \\
\text{act} &= \text{swish} \odot \text{hidden} \\
\text{scale}_i &= \max_{j \in \text{block}_i}(|\text{act}_j|) \\
y_i &= \text{Cast}_{\text{dst\_type}}(\text{act}_i / \text{scale}_i)
\end{aligned}
$$

## 接口设计

### ACLNN API接口定义

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用“aclnnSwigluMxQuantGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnSwigluMxQuant”接口执行计算。

```Cpp
aclnnStatus aclnnSwigluMxQuantGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *groupIndexOptional,
  int64_t          activateDim,
  bool             activateLeft,
  int64_t          swigluMode,
  double           clampLimit,
  double           gluAlpha,
  double           gluBias,
  int64_t          groupMode,
  int64_t          axis,
  int64_t          dstType,
  char            *roundModeOptional,
  int64_t          scaleAlg,
  double           maxDtypeValue,
  const aclTensor *yOut,
  const aclTensor *mxscaleOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnSwigluMxQuant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

### 图模式IR

```Cpp
REG_OP(SwigluMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(y, TensorType({DT_FP8_E4M3FN, DT_FP8_E5M2, DT_FP4X2_E2M1, DT_FP4X2_E1M2}))
    .OUTPUT(mxscale, TensorType({DT_FLOAT, DT_FLOAT8_E8M0}))
    .ATTR(activate_dim, Int, -1)
    .ATTR(activate_left, Bool, false)
    .ATTR(swiglu_mode, Int, 0)
    .ATTR(clamp_limit, Float, 7.0)
    .ATTR(glu_alpha, Float, 1.702)
    .ATTR(glu_bias, Float, 1.0)
    .ATTR(group_mode, Int, 0)
    .ATTR(axis, Int, -1)
    .ATTR(dst_type, Int, DT_FP4X2_E2M1)
    .ATTR(round_mode, String, "rint")
    .ATTR(scale_alg, Int, 0)
    .ATTR(max_dtype_value, Float, 0)
    .OP_END_FACTORY_REG(SwigluMxQuant)
```

### Torch NPU API与AtenIR定义(PTA接口设计)

```Python
  - func: npu_swiglu_mx_quant(Tensor x, *, Tensor? group_index=None, int activate_dim=-1, bool activate_left=False, int swiglu_mode=0, float clamp_limit=7.0, float glu_alpha=1.702, float glu_bias=1.0, int group_mode=0, int axis=-1, int dst_type=1, int round_mode=0, int scale_alg=0, float max_dtype_value=0) -> (Tensor, Tensor)
```

## 参数说明

### 输入参数

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|--------|-----------|------|----------|----------|
| x | 输入 | 输入张量，在 dim 维度上的尺寸必须是 2 的倍数 | DT_FLOAT16, DT_BF16 | ND (1-7维) |
| group_index | 可选输入 | 预留参数 | DT_INT32, DT_INT64 | ND (1维) |

### 输出参数

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|--------|-----------|------|----------|----------|
| y | 输出 | 量化后的输出张量，形状为 SwiGLU 输出的一半（沿 dim 维度） | DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2 | ND |
| mxscale | 输出 | 每个量化块的缩放因子 | DT_FLOAT8_E8M0 | ND |

**mxmxscale 形状计算**:

```
假设:
- act_shape = SwiGLU(x) 的形状
- axis = 量化轴（默认 -1，表示最后一维）
- blockSize = 块大小（默认 32）

则:
mxmxscale_shape = act_shape
mxmxscale_shape[axis] = ceil(act_shape[axis] / blockSize)
mxmxscale_shape[-1] = (mxmxscale_shape[-1] + 1) // 2  # 打包存储
mxmxscale_shape = mxmxscale_shape + [2]  # 最后一维扩展为 2（实部和虚部）
```

### 属性参数

| 属性名 | 类型 | 默认值 | 范围 | 描述 |
|--------|------|--------|------|------|
| activate_dim | Int | -1 | [-1, -2] | SwiGLU 的分割维度，在此维度上将输入均分为两部分 |
| activate_left | Bool | false | [false, true] | 预留参数，表示Swiglu时激活左半部或右半部 |
| swiglu_mode | Int | 0 | [0, 1] | 预留参数，表示Swiglu时是否采用变体计算方式 |
| clamp_limit | Float | 7.0 | 大于0 | 预留参数，变体Swiglu时生效 |
| glu_alpha | Float | 1.702 | 无约束 | 预留参数，变体Swiglu时生效 |
| glu_bias | Float | 1.0 | 无约束 | 预留参数，变体Swiglu时生效 |
| group_mode | Int | 0 | [0, 1] | group_index存在时生效，表示group_index为count模式或cumsum模式 |
| axis | Int | -1 | [-1, -2] | 量化轴，沿此维度进行分块量化 |
| dst_type | Int | DT_FLOAT4_E2M1 | 四种输出类型对应的枚举值 | 目标量化类型：40=FP4_E2M1, 41=FP4_E1M2, 36=FP8_E4M3FN, 35=FP8_E5M2 |
| round_mode | String | "rint" | "rint", "floor", "round" **注意：dst_type为fp8时仅支持rint** | 舍入模式，用于量化时的类型转换 |
| scale_alg | Int | 0 | [0, 1, 2] | 缩放算法：0=OCP，1=cuBLAS, 2=RNE |
| max_dtype_value | Float | 0 | 无约束 | 预留参数，scale_alg=2且y为FP4_E1M2时生效 |

## 约束说明

### 输入约束

| 约束项 | 约束条件 |
|--------|----------|
| x输入维度 | 支持 1-7 维张量 |
| group输入维度 | 支持 1 维张量，shape最小为(1,)，最大为(256,) |
| activate_dim 维度尺寸 | 在 dim 指定维度上的尺寸必须能被 2 整除 |
| activate_dim 值 | 必须为-1轴或-2轴（转为负索引判断是否为倒数第一或第二根轴） |
| axis 值 | 必须为-1轴或-2轴（转为负索引判断是否为倒数第一或第二根轴） |
| FP4 输出 | 当 dstType 为 FP4 类型时，最后一维必须能被 2 整除（用于打包存储） |

**注意**：
- **当前实现限制**：仅支持 `activate_dim = -1` 且 `axis = -1` 的场景。
- **TilingKey 设计**：当前仅实现 `TilingKey = 1*00`（对应 activate_dim=-1, axis=-1 组合）。
- **未来扩展**：其他 TilingKey 组合将根据需求添加支持。

### 数据类型约束

| x输入类型 | 可选group输入类型 |支持的输出类型 |
|----------|----------------|
| FLOAT16  | INT32, INT64  | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 |
| BFLOAT16 | INT32, INT64  | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 |

### 舍入模式约束

| 输出类型 | 支持的舍入模式 |
|----------|----------------|
| FP4_E2M1 | rint, floor, round  |
| FP4_E1M2 | rint, floor, round  |
| FP8_E4M3FN | rint |
| FP8_E5M2 | rint |

### 形状约束示例

假设输入形状为 `[batch, seq_len, hidden_dim * 2]`，`dim=-1`，`axis=-1`，`blockSize=32`：

```
输入 x:           [batch, seq_len, hidden_dim * 2] (简写为B, S, 2H)
SwiGLU 输出 act:  [batch, seq_len, hidden_dim]
量化块数量:       ceil(hidden_dim / 32)
输出 y:           [batch, seq_len, hidden_dim] (B, S, H)
输出 mxscale:     [batch, seq_len, (ceil(hidden_dim/32)+1)//2, 2]
```

## 实现方案

### 目录结构

```
swiglu_mx_quant/
├── README.md                               # 本文档
├── CMakeLists.txt                          # 主构建配置
├── docs/                                   # 文档目录
│   └── aclnnSwigluMxQuant.md              # API 文档
├── op_graph/                               # 图模式定义
│   ├── CMakeLists.txt
│   └── swiglu_mx_quant_proto.h           # 算子原型定义
├── op_host/                                # 主机端实现
│   ├── CMakeLists.txt
│   ├── swiglu_mx_quant_def.cpp           # 算子定义
│   ├── swiglu_mx_quant_infershape.cpp    # 形状推断
│   └── arch35/
│       ├── swiglu_mx_quant_tiling_arch35.cpp   # Tiling 实现
│       └── swiglu_mx_quant_tiling_arch35.h    # Tiling 数据结构
├── op_kernel/                              # 核算子实现
│   ├── swiglu_mx_quant.cpp               # Kernel 入口（TilingKey 分发）
│   └── arch35/
│       ├── swiglu_mx_quant_common.h      # 公共头文件
│       ├── swiglu_mx_quant_regbase.h     # Regbase 主实现
│       ├── swiglu_mx_quant_not_tail_axis.h  # 非尾轴实现
│       └── swiglu_mx_quant_tail_axis.h      # 尾轴实现
└── examples/                               # 示例代码
    └── test_aclnn_swiglu_mx_quant.cpp   # ACLNN 调用示例
```

### 计算流程图

### Buffer 分配策略

### Tiling 设计

#### TilingData 数据结构

```cpp
struct SwigluMxQuantTilingData {
    // 基础参数
    uint64_t usedCoreNum;          // 实际使用核数

    // 数据形状信息
    uint64_t inputDimX;            // 输入x的-1轴维度
    uint64_t inputDimY;            // 输入x的-2轴维度
    uint64_t outputDimX;           // 输出y的-1轴维度

    // 内存分配参数
    uint64_t basicX;               // 基本块-1轴方向元素个数
    uint64_t basicY;               // 基本块-2轴方向元素个数
    uint64_t maxBasicNumUbDimX;    // Ub切分因子在-1轴上包含的基本块个数
    uint64_t maxBasicNumUbDimY;    // Ub切分因子在-2轴上包含的基本块个数
    uint64_t ubLoopPerRow;         // 非全载场景下，每一行需要的UB循环次数。全载场景不生效，保持初始化值0
    uint64_t ubTailPerRow;         // 非全载场景下，最后一次UB循环处理的元素个数。全载场景不生效，保持初始化值0
    uint64_t isFullLoad;           // 是否为全载场景 (1=全载, 0=非全载)

    // 核间切分参数
    uint64_t frontCoreNum;               // 前端核数量：处理一个额外块的核数
    uint64_t frontCoreBasicNumDimY;      // 前端核在-2轴方向的基本块数量
    uint64_t frontCoreLoopTimes;         // 前端核的循环次数
    uint64_t frontCoreLastLoopBasicNum;  // 前端核最后一次循环的基本块数量
    uint64_t tailCoreBasicNumDimY;       // 尾端核在-2轴方向的基本块数量
    uint64_t tailCoreLoopTimes;          // 尾端核的循环次数
    uint64_t tailCoreLastLoopBasicNum;   // 尾端核最后一次循环的基本块数量

    // SwiGLU 相关参数（预留，使用 float 类型）
    uint64_t activateLeft;         // swiGlu左激活或右激活（预留）
    uint64_t swiGluMode;           // 使用swiGlu或变体swiGlu（预留）
    float clampLimit;              // 使用swiGlu变体时的截断值（预留，float类型）
    float gluAlpha;                // 使用swiGlu变体时的alpha（预留，float类型）
    float gluBias;                 // 使用swiGlu变体时的bias（预留，float类型）

    // 量化相关参数
    uint64_t dstType;              // 目标量化类型
    uint64_t roundMode;            // 舍入模式
    uint64_t blockSize;            // 量化块大小（固定为32）
    uint64_t scaleAlg;             // 缩放算法 (0=OCP, 1=cuBLAS, 2=RNE)
    float maxDtypeValue;           // 最大dtype值（预留，用于 scale_alg=2 且 dst_type=FP4_E1M2 时）
    uint64_t groupMode;            // 组索引模式 (0=count, 1=cumsum)
};
```

#### TilingKey 设计

根据group_index、activate_dim和axis组合：

```cpp
// 1000 - 占位
// groupIndexIndex - 0表示group_index不存在，1表示int32类型，2表示int64类型
// activateDimIndex - 0表示-1轴激活，1表示-2轴激活
// axisIndex - 0表示-1轴量化，1表示-2轴量化
tilingkey = 1000 + groupIndexIndex * 100 + activateDimIndex * 10 + axisIndex
```

**TilingKey 组合表**：
| TilingKey | group_index | activate_dim | axis | 说明 | 支持状态 |
|-----------|--------------|--------------|------|------|----------|
| 1000 | 不存在 | -1 | -1 | group_index不存在 + 尾轴激活 + 尾轴量化 | ✅ 当前实现 |
| 1001 | 不存在 | -1 | -2 | group_index不存在 + 尾轴激活 + 倒数第二轴量化 | ⏸️ 计划中 |
| 1010 | 不存在 | -2 | -1 | group_index不存在 + 倒数第二轴激活 + 尾轴量化 | ⏸️ 计划中 |
| 1011 | 不存在 | -2 | -2 | group_index不存在 + 倒数第二轴激活 + 倒数第二轴量化 | ⏸️ 计划中 |
| 1100 | int32 | -1 | -1 | group_index为int32 + 尾轴激活 + 尾轴量化 | ✅ 当前实现 |
| 1101 | int32 | -1 | -2 | group_index为int32 + 尾轴激活 + 倒数第二轴量化 | ⏸️ 计划中 |
| 1110 | int32 | -2 | -1 | group_index为int32 + 倒数第二轴激活 + 尾轴量化 | ⏸️ 计划中 |
| 1111 | int32 | -2 | -2 | group_index为int32 + 倒数第二轴激活 + 倒数第二轴量化 | ⏸️ 计划中 |
| 1200 | int64 | -1 | -1 | group_index为int64 + 尾轴激活 + 尾轴量化 | ✅ 当前实现 |
| 1201 | int64 | -1 | -2 | group_index为int64 + 尾轴激活 + 倒数第二轴量化 | ⏸️ 计划中 |
| 1210 | int64 | -2 | -1 | group_index为int64 + 倒数第二轴激活 + 尾轴量化 | ⏸️ 计划中 |
| 1211 | int64 | -2 | -2 | group_index为int64 + 倒数第二轴激活 + 倒数第二轴量化 | ⏸️ 计划中 |

**当前实现说明**：
- 仅实现 `TilingKey = 1*00`（最常用场景）
- 其他组合将在后续版本中根据需求添加
- binary.json 配置目前只需包含 `TilingKey=1*00` 的场景

#### tiling切分策略

**设计原则**: 优先进行 UB 切分，保证 UB 利用率，尽量减少核间通信。

**切分粒度**:
- **基本块**: basicy × basicx 个输出元素（对应 2 × basicy × basicx 个输入元素）。当axis=-1时，基本块为1 × 256
- **UB 切分**: 每次处理 p × basicy × basicx 个输出元素
- **核间切分**: 沿 B 轴（batch）或 B+S 轴混合切分。当activate_dim=-1时，按照B+S轴混合切分


##### 核内 UB 切分策略

**容量计算**（基于 Ascend 950, avaliableUB = totalUBSize - reversedUBSize - group_reserve, Regbase 模式）:
group_reserve 表示预留给新增输入的buffer，固定为32 bytes

```
示例：axis = -1 时的UB空间占用即核内切分

单次处理 p 个基本块（p * 1 * 256 个输出y元素）的资源占用 (FP16 → FP8)，swiglu中间结果，reciprocal_mxscale中间结果使用与x相同类型暂存:

结果buffer:
  y_fp8_ub[256]     │ p × 256 × 1 = 256p bytes (FP8 量化输出)
  mxscale_f8_ub[8]  │ p × 8 × 1 = 8p bytes (每个基本块中包含 8 个量化缩放因子)


tmp buffer：
  reciprocal_mxscale[8] | p × 8 × 2 = 16p bytes (每个基本块中包含 8 个量化的缩放因子的倒数，使用fp16类型保存)
  max_exp[8] | p × 8 × 2 = 16p bytes (OCP算法下的指数，使用int16类型保存)
  act_fp32_ub[256]  │ p × 256 × 2 = 512p bytes   (SwiGLU 结果，fp16类型，用于量化)
    计算阶段 (SwiGLU，全部在 VF 寄存器完成):
    Cast FP16→FP32     (VF 寄存器，零 UB 占用)
    gate/hidden       (VF 寄存器视图)
    Sigmoid           (VF 寄存器)
    swish = sigmoid * gate  (VF 寄存器)
    act = swish * hidden    (结果写入 UB)

输入buffer:
  x_fp16_ub[512]    │ p × 512 × 2 = 1024p bytes   (从 GM 读取)

单次总计: 1832p bytes

UB 内最大同时处理 ubTotalBasicBlock = Ops::Base::FloorDiv(avaliableUB, 1832) 个基本块
输出y的每一行内包含 basicPerRow = Ops::Base::CeilDiv(H, basicx) 个基本块
输出y的每一列内包含 basicPerCol = Ops::Base::CeilDiv(B × S, basicy) 个基本块
如果 ubTotalBasicBlock ≥ basicPerRow： 
    此时单行可以一次性放入UB，称为全载场景
    maxBasicNumUbDimX = basicPerRow
    maxBasicNumUbDimY = Ops::Base::FloorDiv(ubTotalBasicBlock, basicPerRow)
    ubLoopPerRow = 1
    ubTailPerRow = 0
否则
    单行无法一次性放入UB，称为非全载场景
    maxBasicNumUbDimX = ubTotalBasicBlock
    maxBasicNumUbDimY = 1
    ubLoopPerRow = Ops::Base::CeilDiv(basicPerRow, maxBasicNumUbDimX)
    ubTailPerRow = H - (ubLoopPerRow - 1) × maxBasicNumUbDimX × basicx
```

##### 核间切分策略

**切分方法**
采用优先分核策略，B × S 合轴分核
每行最多只有1核处理

```
示例：axis = -1 时的核间切分
usedCoreNum = std::min(basicPerCol, totalCoreNum)
tailCoreBasicNumDimY = Ops::Base::Floor(basicPerCol, usedCoreNum)
tailCoreLoopTimes = Ops::Base::CeilDiv(tailCoreBasicNumDimY, maxBasicNumUbDimY)
tailCoreLastLoopBasicNum = tailCoreBasicNumDimY - (tailCoreLoopTimes - 1) × maxBasicNumUbDimY
frontCoreNum = basicPerCol % usedCoreNum
frontCoreBasicNumDimY = tailCoreBasicNumDimY + 1
frontCoreLoopTimes = Ops::Base::CeilDiv(frontCoreBasicNumDimY, maxBasicNumUbDimY)
frontCoreLastLoopBasicNum = frontCoreBasicNumDimY - (frontCoreLoopTimes - 1) × maxBasicNumUbDimY
```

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
│  2. SwiGLU 计算，在VF_CALL内部用regbase实现                              │  
│     a. View: 将 x 在 dim 维度通过view offset 分为 gate 和 hidden         │
│     b. Swiglu: 使用微指令API实现 (gate / (1 + e^(-gate))) * hidden 计算  │
│     → 结果保留在 UB，不写回全局内存                            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  3. 动态块量化，在VF_CALL内部用regbase实现                      │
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

**计算流程** (Regbase 链式，N=16 示例):

```cpp
// 1. 读取输入 (GM → UB)
DataCopy(x_fp16_ub, x_gm, 16*512);  // 8192 FP16 元素

// 2. SwiGLU 计算 (全部在 VF 寄存器完成)
for (int i = 0; i < 16; ++i) {
    auto x_slice = x_fp16_ub[i*512 : (i+1)*512];

    // Cast FP16 → FP32 (VF 寄存器)
    auto x_fp32 = Cast(x_slice);

    // 创建视图
    auto gate = x_fp32[0:256];
    auto hidden = x_fp32[256:512];

    // SwiGLU 链式计算 (VF 寄存器)
    auto temp = Sigmoid(gate);         // temp = sigmoid(gate) 实际实现时使用微指令API拼接
    temp = temp * gate;                // temp = swish
    auto act = temp * hidden;          // act = SwiGLU 结果

    // 保存结果到 UB
    act_fp32_ub[i*256 : (i+1)*256] = act;
}

// 3. 量化计算 (按 32 元素分块)
for (int i = 0; i < 16*8; ++i) {  // 128 个量化块
    auto block = act_fp32_ub[i*32 : (i+1)*32];

    // 计算缩放因子
    mxscale_fp32_ub[i] = ReduceMax(Abs(block));

    // 量化
    block = block / mxscale_fp32_ub[i];
    y_fp8_ub[i*32 : (i+1)*32] = Cast(block, FP8);
}

// 4. 写回输出 (UB → GM)
DataCopy(y_gm, y_fp8_ub, 16*256);
DataCopy(mxscale_gm, mxscale_fp32_ub, 16*8);
```

**单次迭代数据流**:

```
输入:  x[S×512] (GM → UB)
         ↓
SwiGLU: sigmoid(gate) * gate * hidden
         ↓
  act[S×256] (FP32)
         ↓
量化:   按 32 元素分块，计算每块的 max 作为 mxscale
        act / mxscale, 转换为 FP8
         ↓
输出:  y[S×256] (UB → GM)
       mxscale[S×8] (UB → GM)
```

#### 核心实现模板

**核心思路**
 - kernel中仅根据tilingdata中的内存分配参数计算地址偏移，并描述计算逻辑，全载场景与非全载场景的区别隐含在tilingdata中，不显式区分计算函数
 - 代码实现思路严格按照示例结构。如果示例结构存在缺失需要告知我
 - `__VEC_SCOPE__` 内的计算逻辑在swiglu_mx_quant_common.h中实现，并通过 `VF_CALL` 的方式调用

```cpp
template <typename T, typename ComputeT, typename QuantT, bool IsTailAxis>
class SwigluMxQuantRegbase {
public:
    __aicore__ inline void Init(GM_ADDR x_gm, GM_ADDR y_gm, GM_ADDR mxscale_gm,
                                GM_ADDR workspace_gm, const Tiling* tiling, TPipe* tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(GlobalTensor<T> x);
    __aicore__ inline void ComputeSwiglu(LocalTensor<T> gate, LocalTensor<T> hidden,
                                         LocalTensor<T> out);
    __aicore__ inline void QuantizeCompute(LocalTensor<T> input, LocalTensor<QuantT> output,
                                          LocalTensor<float> mxscale, int64_t axisSize);
    __aicore__ inline void ComputeMxQuant(LocalTensor<T> block, LocalTensor<float>& mxscale);
    __aicore__ inline void CopyOut(LocalTensor<T> y, LocalTensor<T> mxscale);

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

SwiGLU 实现（公式参考 swi_glu）
```cpp
template <typename T>
__aicore__ inline void ComputeSwiglu(
    __local_mem__ T* a, __local_mem__ T* b,
    __local_mem__ T* out, uint32_t count)
{
    uint32_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint16_t loopNum = (count + VL - 1) / VL;
    uint32_t sreg = count;

    __VEC_SCOPE__
    {
        RegTensor<float> vregA, vregB, vregSigmoid, vregOut;
        RegTensor<T> vregT;
        MaskReg mask;

        for (uint16_t i = 0; i < loopNum; i++) {
            mask = UpdateMask<float>(sreg);
            // Cast to fp32 for sigmoid computation
            DataCopy<T, LoadDist::DIST_UNPACK_B16>(vregT, a + i * VL);
            Cast<float, T, CAST_B16_TO_B32>(vregA, vregT, mask);

            // Compute sigmoid
            Sigmoid(vregSigmoid, vregA, mask);

            // Multiply with B
            DataCopy<T, LoadDist::DIST_UNPACK_B16>(vregT, b + i * VL);
            Cast<float, T, CAST_B16_TO_B32>(vregB, vregT, mask);
            Mul(vregOut, vregSigmoid, vregB, mask);

            // Cast back and store
            Cast<T, float, CAST_B32_TO_B16>(vregT, vregOut, mask);
            DataCopy<T, StoreDist::DIST_PACK_B32>(out + i * VL, vregT, mask);
        }
    }
}
```

MX 量化实现（参考 dynamic_mx_quant）
```cpp
template <typename T, typename DstT>
__aicore__ inline void ComputeMxQuant(
    __local_mem__ T* in, __local_mem__ DstT* out,
    __local_mem__ float* mxscale, uint32_t count,
    uint32_t blockSize, uint32_t scaleAlg)
{
    // 计算每个 block 的 mxscale
    // 对每个 block 进行量化
    // 使用 Fixpipe 进行格式转换
}
```

### 代码结构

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
// 参考 examples/test_aclnn_swiglu_mx_quant.cpp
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
aclnnStatus status = aclnnSwigluMxQuant(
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
y, mxscale = swiglu_mx_quant(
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

## 测试用例设计

### 测试覆盖维度

测试用例需要覆盖以下维度：

#### 1. 数据类型组合

| 维度 | 取值范围 |
|------|----------|
| 输入x类型 | FLOAT16, BF16 |
| 输入group类型 | 不存在(bool), INT32, INT64 |
| 输出y类型 | FP4_E2M1(40), FP4_E1M2(41), FP8_E4M3FN(36), FP8_E5M2(35) |
| round_mode | rint, floor, round（FP8仅支持rint）|

#### 2. 属性组合

| 属性 | 取值范围 | 说明 |
|------|----------|------|
| activate_left | false, true | 预留参数 |
| swiglu_mode | 0, 1 | 预留参数 |
| group_mode | 0, 1 | group存在时生效 |

#### 3. Shape泛化

| 场景类型 | 说明 |
|----------|------|
| 小shape | 元素数量少，适合单核处理 |
| 大shape | 元素数量多，触发多核切分 |
| 对齐shape | 维度能被blockSize整除 |
| 非对齐shape | 维度不能被blockSize整除，存在tail处理 |

#### 4. 网络真实场景

基于实际LLM推理场景的shape配置。

### 测试用例场景覆盖表

#### 场景1: 数据类型全组合（x类型 × group类型 × y类型 × round_mode）

| 用例ID | x类型 | group类型 | y类型 | round_mode | 说明 |
|--------|-------|-----------|-------|------------|------|
| DT-001 | FLOAT16 | bool(None) | FP4_E2M1 | rint | 基础场景：FP16输入，无group，FP4输出 |
| DT-002 | FLOAT16 | bool(None) | FP4_E2M1 | floor | FP4 floor舍入模式 |
| DT-003 | FLOAT16 | bool(None) | FP4_E2M1 | round | FP4 round舍入模式 |
| DT-004 | FLOAT16 | bool(None) | FP4_E1M2 | rint | FP4_E1M2输出 |
| DT-005 | FLOAT16 | bool(None) | FP4_E1M2 | floor | FP4_E1M2 floor舍入 |
| DT-006 | FLOAT16 | bool(None) | FP4_E1M2 | round | FP4_E1M2 round舍入 |
| DT-007 | FLOAT16 | bool(None) | FP8_E4M3FN | rint | FP8 E4M3输出（仅支持rint）|
| DT-008 | FLOAT16 | bool(None) | FP8_E5M2 | rint | FP8 E5M2输出（仅支持rint）|
| DT-009 | FLOAT16 | INT32 | FP4_E2M1 | rint | FP16输入，INT32 group |
| DT-010 | FLOAT16 | INT32 | FP4_E1M2 | rint | FP16输入，INT32 group，FP4_E1M2 |
| DT-011 | FLOAT16 | INT32 | FP8_E4M3FN | rint | FP16输入，INT32 group，FP8 |
| DT-012 | FLOAT16 | INT32 | FP8_E5M2 | rint | FP16输入，INT32 group，FP8_E5M2 |
| DT-013 | FLOAT16 | INT64 | FP4_E2M1 | rint | FP16输入，INT64 group |
| DT-014 | FLOAT16 | INT64 | FP4_E1M2 | rint | FP16输入，INT64 group，FP4_E1M2 |
| DT-015 | FLOAT16 | INT64 | FP8_E4M3FN | rint | FP16输入，INT64 group，FP8 |
| DT-016 | FLOAT16 | INT64 | FP8_E5M2 | rint | FP16输入，INT64 group，FP8_E5M2 |
| DT-017 | BF16 | bool(None) | FP4_E2M1 | rint | BF16输入，无group |
| DT-018 | BF16 | bool(None) | FP4_E2M1 | floor | BF16输入，FP4 floor舍入 |
| DT-019 | BF16 | bool(None) | FP4_E2M1 | round | BF16输入，FP4 round舍入 |
| DT-020 | BF16 | bool(None) | FP4_E1M2 | rint | BF16输入，FP4_E1M2 |
| DT-021 | BF16 | bool(None) | FP4_E1M2 | floor | BF16输入，FP4_E1M2 floor |
| DT-022 | BF16 | bool(None) | FP4_E1M2 | round | BF16输入，FP4_E1M2 round |
| DT-023 | BF16 | bool(None) | FP8_E4M3FN | rint | BF16输入，FP8 E4M3 |
| DT-024 | BF16 | bool(None) | FP8_E5M2 | rint | BF16输入，FP8 E5M2 |
| DT-025 | BF16 | INT32 | FP4_E2M1 | rint | BF16输入，INT32 group |
| DT-026 | BF16 | INT32 | FP4_E1M2 | rint | BF16输入，INT32 group，FP4_E1M2 |
| DT-027 | BF16 | INT32 | FP8_E4M3FN | rint | BF16输入，INT32 group，FP8 |
| DT-028 | BF16 | INT32 | FP8_E5M2 | rint | BF16输入，INT32 group，FP8_E5M2 |
| DT-029 | BF16 | INT64 | FP4_E2M1 | rint | BF16输入，INT64 group |
| DT-030 | BF16 | INT64 | FP4_E1M2 | rint | BF16输入，INT64 group，FP4_E1M2 |
| DT-031 | BF16 | INT64 | FP8_E4M3FN | rint | BF16输入，INT64 group，FP8 |
| DT-032 | BF16 | INT64 | FP8_E5M2 | rint | BF16输入，INT64 group，FP8_E5M2 |

**数据类型组合总计**: 32个基础场景

#### 场景2: 属性组合（activate_left × swiglu_mode × group_mode）

| 用例ID | activate_left | swiglu_mode | group_mode | group存在 | 说明 |
|--------|---------------|-------------|------------|-----------|------|
| ATTR-001 | false | 0 | 0 | 否 | 默认配置 |
| ATTR-002 | false | 0 | 0 | 是(INT32) | 有group，默认模式 |
| ATTR-003 | false | 0 | 1 | 是(INT32) | 有group，cumsum模式 |
| ATTR-004 | false | 0 | 0 | 是(INT64) | INT64 group，默认模式 |
| ATTR-005 | false | 0 | 1 | 是(INT64) | INT64 group，cumsum模式 |
| ATTR-006 | false | 1 | 0 | 否 | swiglu_mode=1变体 |
| ATTR-007 | false | 1 | 0 | 是(INT32) | swiglu_mode=1，有group |
| ATTR-008 | false | 1 | 1 | 是(INT32) | swiglu_mode=1，cumsum模式 |
| ATTR-009 | false | 1 | 0 | 是(INT64) | swiglu_mode=1，INT64 group |
| ATTR-010 | false | 1 | 1 | 是(INT64) | swiglu_mode=1，INT64 cumsum |
| ATTR-011 | true | 0 | 0 | 否 | activate_left=true |
| ATTR-012 | true | 0 | 0 | 是(INT32) | activate_left=true，有group |
| ATTR-013 | true | 0 | 1 | 是(INT32) | activate_left=true，cumsum |
| ATTR-014 | true | 0 | 0 | 是(INT64) | activate_left=true，INT64 group |
| ATTR-015 | true | 0 | 1 | 是(INT64) | activate_left=true，INT64 cumsum |
| ATTR-016 | true | 1 | 0 | 否 | activate_left=true，变体模式 |
| ATTR-017 | true | 1 | 0 | 是(INT32) | 全属性组合：left+mode1+group |
| ATTR-018 | true | 1 | 1 | 是(INT32) | 全属性组合：left+mode1+cumsum |
| ATTR-019 | true | 1 | 0 | 是(INT64) | 全属性：left+mode1+INT64 group |
| ATTR-020 | true | 1 | 1 | 是(INT64) | 全属性：left+mode1+INT64 cumsum |

**属性组合总计**: 20个场景

#### 场景3: Shape泛化（2D-7D维度泛化 × 对齐/非对齐）

| 用例ID | x_shape | 维度 | 对齐情况 | y_shape预期 | mxscale_shape预期 | 说明 |
|--------|---------|------|----------|-------------|-------------------|------|
| SHAPE-001 | (8192, 4096) | 2D | 对齐 | (8192, 2048) | (8192, 32, 2) | 2D shape，完全对齐 |
| SHAPE-002 | (8192, 4098) | 2D | 非对齐 | (8192, 2049) | (8192, 33, 2) | 2D shape，-1轴非对齐 |
| SHAPE-003 | (1024, 512, 2048) | 3D | 对齐 | (1024, 512, 1024) | (1024, 512, 16, 2) | 3D shape，完全对齐 |
| SHAPE-004 | (1024, 512, 2050) | 3D | 非对齐 | (1024, 512, 1025) | (1024, 512, 17, 2) | 3D shape，-1轴非对齐 |
| SHAPE-005 | (128, 256, 512, 1024) | 4D | 对齐 | (128, 256, 512, 512) | (128, 256, 512, 8, 2) | 4D shape，完全对齐 |
| SHAPE-006 | (128, 256, 512, 1026) | 4D | 非对齐 | (128, 256, 512, 513) | (128, 256, 512, 9, 2) | 4D shape，-1轴非对齐 |
| SHAPE-007 | (32, 64, 128, 256, 1024) | 5D | 对齐 | (32, 64, 128, 256, 512) | (32, 64, 128, 256, 8, 2) | 5D shape，完全对齐 |
| SHAPE-008 | (32, 64, 128, 256, 1026) | 5D | 非对齐 | (32, 64, 128, 256, 513) | (32, 64, 128, 256, 9, 2) | 5D shape，-1轴非对齐 |
| SHAPE-009 | (8, 16, 32, 64, 128, 1024) | 6D | 对齐 | (8, 16, 32, 64, 128, 512) | (8, 16, 32, 64, 128, 8, 2) | 6D shape，完全对齐 |
| SHAPE-010 | (8, 16, 32, 64, 128, 1026) | 6D | 非对齐 | (8, 16, 32, 64, 128, 513) | (8, 16, 32, 64, 128, 9, 2) | 6D shape，-1轴非对齐 |
| SHAPE-011 | (2, 4, 8, 16, 32, 64, 1024) | 7D | 对齐 | (2, 4, 8, 16, 32, 64, 512) | (2, 4, 8, 16, 32, 64, 8, 2) | 7D shape，完全对齐 |
| SHAPE-012 | (2, 4, 8, 16, 32, 64, 1026) | 7D | 非对齐 | (2, 4, 8, 16, 32, 64, 513) | (2, 4, 8, 16, 32, 64, 9, 2) | 7D shape，-1轴非对齐 |
| SHAPE-013 | (65536, 4096) | 2D | 对齐 | (65536, 2048) | (65536, 32, 2) | 2D大shape，完全对齐 |
| SHAPE-014 | (65536, 4098) | 2D | 非对齐 | (65536, 2049) | (65536, 33, 2) | 2D大shape，-1轴非对齐 |
| SHAPE-015 | (256, 1024, 2048) | 3D | 对齐 | (256, 1024, 1024) | (256, 1024, 16, 2) | 3D大shape，完全对齐 |
| SHAPE-016 | (256, 1024, 2050) | 3D | 非对齐 | (256, 1024, 1025) | (256, 1024, 17, 2) | 3D大shape，-1轴非对齐 |
| SHAPE-017 | (64, 128, 256, 2048) | 4D | 对齐 | (64, 128, 256, 1024) | (64, 128, 256, 16, 2) | 4D大shape，完全对齐 |
| SHAPE-018 | (64, 128, 256, 2050) | 4D | 非对齐 | (64, 128, 256, 1025) | (64, 128, 256, 17, 2) | 4D大shape，-1轴非对齐 |
| SHAPE-019 | (16, 32, 64, 128, 2048) | 5D | 对齐 | (16, 32, 64, 128, 1024) | (16, 32, 64, 128, 16, 2) | 5D大shape，完全对齐 |
| SHAPE-020 | (16, 32, 64, 128, 2050) | 5D | 非对齐 | (16, 32, 64, 128, 1025) | (16, 32, 64, 128, 17, 2) | 5D大shape，-1轴非对齐 |
| SHAPE-021 | (4, 8, 16, 32, 64, 2048) | 6D | 对齐 | (4, 8, 16, 32, 64, 1024) | (4, 8, 16, 32, 64, 16, 2) | 6D大shape，完全对齐 |
| SHAPE-022 | (4, 8, 16, 32, 64, 2050) | 6D | 非对齐 | (4, 8, 16, 32, 64, 1025) | (4, 8, 16, 32, 64, 17, 2) | 6D大shape，-1轴非对齐 |
| SHAPE-023 | (1, 2, 4, 8, 16, 32, 2048) | 7D | 对齐 | (1, 2, 4, 8, 16, 32, 1024) | (1, 2, 4, 8, 16, 32, 16, 2) | 7D大shape，完全对齐 |
| SHAPE-024 | (1, 2, 4, 8, 16, 32, 2050) | 7D | 非对齐 | (1, 2, 4, 8, 16, 32, 1025) | (1, 2, 4, 8, 16, 32, 17, 2) | 7D大shape，-1轴非对齐 |

**Shape泛化总计**: 24个场景（覆盖2D-7D维度）

#### 场景4: 网络真实场景（LLM推理）

| 用例ID | x_shape | x_dtype | group_shape | group_dtype | y_shape | y_dtype | mxscale_shape | 说明 |
|--------|---------|---------|-------------|-------------|---------|---------|---------------|------|
| REAL-001 | (61440, 3072) | FLOAT16 | None | bool | (61440, 1536) | FP4_E1M2 | (61440, 48, 2) | 真实场景：无group，FP4输出 |
| REAL-002 | (61440, 3072) | FLOAT16 | (1,) | INT32 | (61440, 1536) | FP4_E1M2 | (61440, 48, 2) | 真实场景：INT32 group，FP4输出 |
| REAL-003 | (61440, 3072) | FLOAT16 | (2,) | INT64 | (61440, 1536) | FP4_E1M2 | (61440, 48, 2) | 真实场景：INT64 group，FP4输出 |
| REAL-004 | (61440, 3072) | FLOAT16 | None | bool | (61440, 1536) | FP4_E2M1 | (61440, 48, 2) | 真实场景：FP4_E2M1输出 |
| REAL-005 | (61440, 3072) | FLOAT16 | None | bool | (61440, 1536) | FP8_E4M3FN | (61440, 48, 2) | 真实场景：FP8 E4M3输出 |
| REAL-006 | (61440, 3072) | FLOAT16 | None | bool | (61440, 1536) | FP8_E5M2 | (61440, 48, 2) | 真实场景：FP8 E5M2输出 |
| REAL-007 | (61440, 3072) | BF16 | None | bool | (61440, 1536) | FP4_E1M2 | (61440, 48, 2) | 真实场景：BF16输入 |
| REAL-008 | (61440, 3072) | BF16 | (4,) | INT32 | (61440, 1536) | FP4_E1M2 | (61440, 48, 2) | 真实场景：BF16+INT32 group |
| REAL-009 | (61440, 3072) | BF16 | (8,) | INT64 | (61440, 1536) | FP4_E1M2 | (61440, 48, 2) | 真实场景：BF16+INT64 group |
| REAL-010 | (61440, 3072) | BF16 | None | bool | (61440, 1536) | FP8_E4M3FN | (61440, 48, 2) | 真实场景：BF16+FP8 |
| REAL-011 | (4096, 4096) | FLOAT16 | None | bool | (4096, 2048) | FP4_E1M2 | (4096, 64, 2) | 真实场景变体：对齐shape |
| REAL-012 | (4096, 4096) | FLOAT16 | (16,) | INT32 | (4096, 2048) | FP4_E1M2 | (4096, 64, 2) | 真实场景变体：有group |
| REAL-013 | (16384, 2048) | FLOAT16 | None | bool | (16384, 1024) | FP4_E1M2 | (16384, 32, 2) | 真实场景变体：长序列 |
| REAL-014 | (16384, 2048) | FLOAT16 | (32,) | INT64 | (16384, 1024) | FP4_E1M2 | (16384, 32, 2) | 真实场景变体：长序列+group |
| REAL-015 | (32768, 2048) | FLOAT16 | None | bool | (32768, 1024) | FP4_E1M2 | (32768, 32, 2) | 真实场景变体：超长序列 |
| REAL-016 | (32768, 2048) | FLOAT16 | (64,) | INT32 | (32768, 1024) | FP4_E1M2 | (32768, 32, 2) | 真实场景变体：超长序列+group |

**网络真实场景总计**: 16个场景

#### 场景5: 边界场景（TilingKey边界、全载/非全载）

| 用例ID | x_shape | 预期场景 | 说明 |
|--------|---------|----------|------|
| BOUND-001 | (4096, 2048) | 全载，中等shape | 中等shape全载场景 |
| BOUND-002 | (4096, 4096) | 全载，中等shape | 中等shape全载场景 |
| BOUND-003 | (4096, 8192) | 全载边界 | UB刚好能容纳一行 |
| BOUND-004 | (4096, 16384) | 非全载 | 超出UB容量，需要多轮循环 |
| BOUND-005 | (8192, 2048) | 全载，中等batch | 中等batch全载场景 |
| BOUND-006 | (8192, 16384) | 非全载，中等batch | 中等batch非全载场景 |
| BOUND-007 | (32768, 4096) | 全载/多核切分 | 触发核间切分，全载场景 |
| BOUND-008 | (32768, 16384) | 非全载/多核切分 | 触发核间切分，非全载场景 |
| BOUND-009 | (65536, 4096) | 全载/多核切分 | 大batch，全载场景 |
| BOUND-010 | (65536, 16384) | 非全载/多核切分 | 大batch，非全载场景 |
| BOUND-011 | (131072, 8192) | 全载/最大核数 | 触发最大核数，全载场景 |
| BOUND-012 | (131072, 32768) | 非全载/最大核数 | 触发最大核数，非全载场景 |

**边界场景总计**: 12个场景

#### 场景6: 纯泛化场景（随机组合）

该场景用于全面覆盖各种参数组合，shape、dtype、属性取值均随机泛化，确保测试的全面性。

**泛化规则**：

| 参数 | 取值范围 | 泛化策略 |
|------|----------|----------|
| 维度 | 2D-7D | 随机选择维度 |
| x_shape最后一维 | 必须能被2整除 | 随机生成满足约束的值 |
| x_dtype | FLOAT16, BFLOAT16 | 随机选择 |
| group存在性 | 存在/不存在 | 随机选择（50%概率存在） |
| group_shape | (1,) - (256,) | 随机生成 |
| group_dtype | INT32, INT64 | 随机选择 |
| y_dtype | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 | 随机选择 |
| activate_left | false, true | 随机选择 |
| swiglu_mode | 0, 1 | 随机选择 |
| group_mode | 0, 1 | 随机选择 |
| round_mode | rint, floor, round | 随机选择（FP8仅支持rint） |
| scale_alg | 0, 1, 2 | 随机选择 |

**对齐约束**：
- FP4输出（dst_type=40, 41）：x最后一维必须能被4整除
- FP8输出（dst_type=36, 35）：x最后一维必须能被2整除

**用例示例**（共50条）：

| 用例ID | x_shape | x_dtype | group | y_dtype | activate_left | swiglu_mode | round_mode | scale_alg |
|--------|---------|---------|-------|---------|---------------|-------------|------------|-----------|
| RAND-001 | (2048, 4096) | FLOAT16 | None | FP4_E2M1 | False | 0 | rint | 0 |
| RAND-002 | (512, 1024, 2048) | BFLOAT16 | (8,) INT32 | FP8_E4M3FN | True | 1 | rint | 1 |
| RAND-003 | (64, 128, 256, 512, 1024) | FLOAT16 | (16,) INT64 | FP4_E1M2 | False | 0 | floor | 2 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... |
| RAND-050 | (4096, 8192) | BFLOAT16 | (128,) INT32 | FP8_E5M2 | True | 1 | rint | 0 |

**纯泛化场景总计**: 50个场景

### CSV测试用例格式定义

```csv
dyn_inputs,stc_inputs,dyn_ori_inputs,stc_ori_inputs,dyn_outputs,dyn_ori_outputs,stc_outputs,stc_ori_outputs,dyn_input_dtypes,stc_input_dtypes,output_dtypes,dyn_input_ranges,dyn_output_ranges,other_compilation_params,input_data_ranges,
```

**字段说明**:
- `activate_dim`: SwiGLU分割维度，当前仅支持-1
- `activate_left`: 是否左激活，取值：false, true
- `swiglu_mode`: SwiGLU模式，取值：0, 1
- `group_mode`: group模式，取值：0(count), 1(cumsum)
- `axis`: 量化轴，当前仅支持-1
- `dst_type`: 目标类型枚举值，FP4_E2M1=40, FP4_E1M2=41, FP8_E4M3FN=36, FP8_E5M2=35
- `round_mode`: 舍入模式，取值：rint, floor, round
- `scale_alg`: 缩放算法，取值：0(OCP), 1(cuBLAS), 2(RNE)

### 测试用例统计

| 场景类别 | 用例数量 | 说明 |
|----------|----------|------|
| 数据类型组合 | 32 | 覆盖所有数据类型组合 |
| 属性组合 | 20 | 覆盖所有属性组合 |
| Shape泛化 | 24 | 覆盖2D-7D维度场景 |
| 网络真实场景 | 16 | LLM推理真实shape |
| 边界场景 | 12 | Tiling边界场景 |
| 纯泛化场景 | 50 | 随机组合全面覆盖 |
| **总计** | **154** | 全覆盖测试用例 |

### 用例生成优先级

1. **P0（必须通过）**: DT-001~008, ATTR-001~002, SHAPE-001~012, REAL-001~002, BOUND-001~002
2. **P1（重要）**: DT-009~032, ATTR-003~020, SHAPE-013~024, REAL-003~010, BOUND-003~008
3. **P2（一般）**: REAL-011~016, BOUND-009~012, RAND-001~050

### 注意事项

1. **当前实现限制**: 仅支持 `activate_dim=-1` 且 `axis=-1` 的场景
2. **FP8舍入限制**: FP8输出类型仅支持 `round_mode=rint`
3. **对齐要求**: FP4输出时，x的最后一维必须能被4整除、FP8输出时，x的最后一维必须能被2整除
4. **group约束**: group存在时，shape范围为(1,)~(256,)，dtype为INT32或INT64；group不存在时，shape改写为None，dtype改写为BOOL
5. **维度约束**: 输入x的-1轴维度必须能被2整除（用于SwiGLU分割）
6. **TilingKey**: 当前仅实现TilingKey=1*00场景，其他场景暂不支持
