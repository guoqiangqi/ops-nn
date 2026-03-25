# aclnnSwigluMxQuant

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/quant/swiglu_mx_quant)

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：实现 SwiGLU 激活函数与动态块量化（MX Quantization）的融合计算。该算子先对输入计算 SwiGLU 激活函数，然后对结果进行基于块的动态量化，输出低精度的 FP4/FP8 张量和对应的缩放因子。

- 计算公式：

  **阶段 1：SwiGLU 激活函数**

  ```
  gate, hidden = split(x, dim=activate_dim)  # 在指定维度上将 x 均分为两部分
  swish = sigmoid(gate) * gate               # Swish 激活
  act = swish * hidden                       # 门控线性单元输出
  ```

  **阶段 2：动态块量化**

  将 SwiGLU 的输出按指定轴的 blockSize（固定为 32）分块，每个块独立计算缩放因子并进行量化：

  ```
  # 对于每个块
  scale[block_idx] = max(abs(block))         # 计算块内最大值作为缩放因子
  y[block_idx] = block / scale[block_idx]    # 量化到目标低精度类型
  ```

  **组合公式**:

  $$
  \begin{aligned}
  \text{gate}, \text{hidden} &= \text{split}(x, \text{dim}=activate\_dim) \\
  \text{swish} &= \sigma(\text{gate}) \odot \text{gate} \\
  \text{act} &= \text{swish} \odot \text{hidden} \\
  \text{scale}_i &= \max_{j \in \text{block}_i}(|\text{act}_j|) \\
  y_i &= \text{Cast}_{\text{dst\_type}}(\text{act}_i / \text{scale}_i)
  \end{aligned}
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnSwigluMxQuantGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnSwigluMxQuant"接口执行计算。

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
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnSwigluMxQuantGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1480px"><colgroup>
  <col style="width: 301px">
  <col style="width: 115px">
  <col style="width: 200px">
  <col style="width: 300px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
      <tr>
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>输入张量</td>
      <td>在 activate_dim 维度上的尺寸必须能被 2 整除，支持 2-7 维张量</td>
      <td>float16, bfloat16</td>
      <td>ND</td>
      <td>(D0, D1, ..., Dn)，其中 n ∈ [0, 6]</td>
      <td>不支持</td>
    </tr>
    <tr>
      <td>groupIndexOptional（aclTensor*）</td>
      <td>可选输入</td>
      <td>预留参数，暂未使用</td>
      <td>可选参数，可为 nullptr</td>
      <td>int32, int64</td>
      <td>ND</td>
      <td>(G,)，G ∈ [1, 256]</td>
      <td>不支持</td>
    </tr>
    <tr>
      <td>activateDim（int64_t）</td>
      <td>属性</td>
      <td>SwiGLU 分割维度</td>
      <td>必须为 -1 或 -2，表示倒数第一或倒数第二维度, 当前仅支持-1</td>
      <td>int64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activateLeft（bool）</td>
      <td>属性</td>
      <td>SwiGLU 激活侧</td>
      <td>预留参数，默认 false</td>
      <td>bool</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>swigluMode（int64_t）</td>
      <td>属性</td>
      <td>SwiGLU 变体模式</td>
      <td>预留参数，默认 0</td>
      <td>int64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clampLimit（double）</td>
      <td>属性</td>
      <td>SwiGLU 变体截断值</td>
      <td>预留参数，默认 7.0</td>
      <td>double</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gluAlpha（double）</td>
      <td>属性</td>
      <td>SwiGLU 变体 alpha 值</td>
      <td>预留参数，默认 1.702</td>
      <td>double</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gluBias（double）</td>
      <td>属性</td>
      <td>SwiGLU 变体 bias 值</td>
      <td>预留参数，默认 1.0</td>
      <td>double</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>groupMode（int64_t）</td>
      <td>属性</td>
      <td>组索引模式</td>
      <td>0=count 模式，1=cumsum 模式</td>
      <td>int64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis（int64_t）</td>
      <td>属性</td>
      <td>量化轴</td>
      <td>必须为 -1 或 -2，当前仅支持 -1</td>
      <td>int64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>属性</td>
      <td>目标量化类型</td>
      <td>40=FP4_E2M1, 41=FP4_E1M2, 36=FP8_E4M3FN, 35=FP8_E5M2</td>
      <td>int64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundModeOptional（char*）</td>
      <td>属性</td>
      <td>舍入模式</td>
      <td>"rint"、"floor"、"round"，FP8 仅支持 "rint"</td>
      <td>char*</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg（int64_t）</td>
      <td>属性</td>
      <td>缩放算法</td>
      <td>0=OCP, 1=cuBLAS, 2=RNE, 输出FP4时只支持0</td>
      <td>int64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxDtypeValue（double）</td>
      <td>属性</td>
      <td>最大 dtype 值</td>
      <td>预留参数，scale_alg=2 且 dst_type=FP4_E1M2 时生效</td>
      <td>double</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut（aclTensor*）</td>
      <td>输出</td>
      <td>量化后的输出张量</td>
      <td>形状与输入相同，但 activate_dim 维度减半</td>
      <td>float4_e2m1, float4_e1m2, float8_e4m3fn, float8_e5m2</td>
      <td>ND</td>
      <td>与输入维度相同</td>
      <td>不支持</td>
    </tr>
    <tr>
      <td>mxscaleOut（aclTensor*）</td>
      <td>输出</td>
      <td>缩放因子张量</td>
      <td>参见 mxscale 形状计算规则</td>
      <td>float8_e8m0</td>
      <td>ND</td>
      <td>比输入多一维，最后一维为 2</td>
      <td>不支持</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回所需 workspace 大小</td>
      <td>-</td>
      <td>uint64_t</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回算子执行器</td>
      <td>-</td>
      <td>aclOpExecutor*</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  返回 aclnnStatus 状态码，具体参见 [aclnn 返回码](../../../docs/zh/context/aclnn返回码.md)。

  ```
  ACLNN_SUCCESS: 0      # 接口调用成功
  ACLNN_ERROR: 1        # 接口调用失败
  ```

## aclnnSwigluMxQuant

- **参数说明：**

  <table>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace（void*）</td>
      <td>输入</td>
      <td>Device 侧内存地址，用作临时 workspace</td>
      <td>void*</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t）</td>
      <td>输入</td>
      <td>workspace 的大小，由 GetWorkspaceSize 接口返回</td>
      <td>uint64_t</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor*）</td>
      <td>输入</td>
      <td>算子执行器，由 GetWorkspaceSize 接口返回</td>
      <td>aclOpExecutor*</td>
    </tr>
    <tr>
      <td>stream（aclrtStream）</td>
      <td>输入</td>
      <td>指定执行任务的 Ascend Stream</td>
      <td>aclrtStream</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  返回 aclnnStatus 状态码。

## mxscale 形状计算规则

假设输入 x 的形状为 `[B, S, 2H]`（其中 2H 是 activate_dim 维度），输出 y 的形状为 `[B, S, H]`。

mxscale 的形状计算规则如下：

```
# 有 group_index 且 axis = -2
mxscale_shape = [B, S, floor(H/64) + G, 2]
# 其中 G 为 group_index 的元素个数

# 否则
mxscale_shape = [B, S, ceil(H/64), 2]

```

**示例**：

假设输入 x 的形状为 `[2, 128, 8192]`，`activate_dim=-1`，`axis=-1`：

```
输入 x:           [2, 128, 8192]
SwiGLU 输出 act:  [2, 128, 4096]
输出 y:           [2, 128, 4096]
输出 mxscale:     [2, 128, 64, 2]
# 64 = ceil(4096 / 64)
```

## 约束说明

### 输入约束

| 约束项 | 约束条件 |
|--------|----------|
| x 输入维度 | 支持 2-7 维张量 |
| group 输入维度 | 支持 1 维张量，shape 最小为 (1,)，最大为 (256,) |
| activateDim 维度尺寸 | 在 activateDim 指定维度上的尺寸必须能被 2 整除 |
| activateDim 值 | 必须为 -1 或 -2, 当前仅支持 -1 |
| axis 值 | 必须为 -1 或 -2，当前仅支持 -1 |
| FP4 输出 | 当 dstType 为 FP4 类型时，最后一维必须能被 4 整除 |
| scaleAlg 值 | 支持 0, 1, 2, 当 dstType 为 FP4 类型时, scaleAlg必须为0 |
| roundModeOptional 值 | rint, round, floor, 输出是FP8时只支持rint |

**注意**：当前实现仅支持 `activate_dim = -1` 且 `axis = -1` 且 scaleAlg = 0 或 1。

### 数据类型约束

| x 输入类型 | 可选 group 输入类型 | 支持的输出类型 |
|----------|---------------------|----------------|
| FLOAT16  | INT32, INT64        | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 |
| BFLOAT16 | INT32, INT64        | FP4_E2M1, FP4_E1M2, FP8_E4M3FN, FP8_E5M2 |

### 舍入模式约束

| 输出类型 | 支持的舍入模式 |
|----------|----------------|
| FP4_E2M1 | rint, floor, round |
| FP4_E1M2 | rint, floor, round |
| FP8_E4M3FN | rint |
| FP8_E5M2 | rint |

## 支持的型号

<term>Ascend 950PR/Ascend 950DT</term>

## 调用示例

### PyTorch 调用示例

```python
import torch
import torch_npu

# 创建输入张量
x = torch.randn(2, 128, 8192, dtype=torch.float16, device="npu")

# 调用算子
y, mxscale = torch_npu.npu_swiglu_mx_quant(
    x,
    activate_dim=-1,
    axis=-1,
    dst_type=40,  # FP4_E2M1
    round_mode="rint",
    scale_alg=0   # OCP
)

print(f"y shape: {y.shape}")          # [2, 128, 4096]
print(f"mxscale shape: {mxscale.shape}")  # [2, 128, 64, 2]
```

### C++ ACLNN 调用示例

```cpp
#include "aclnnop/aclnn_swiglu_mx_quant.h"

// 1. 创建输入输出 Tensor
aclTensor* x = nullptr;      // 输入: [2, 128, 8192], FLOAT16
aclTensor* y = nullptr;      // 输出: [2, 128, 4096], FP4_E2M1
aclTensor* mxscale = nullptr; // 输出: [2, 128, 64, 2], FLOAT8_E8M0

// 2. 设置属性
int64_t activateDim = -1;
bool activateLeft = false;
int64_t swigluMode = 0;
double clampLimit = 7.0;
double gluAlpha = 1.702;
double gluBias = 1.0;
int64_t groupMode = 0;
int64_t axis = -1;
int64_t dstType = 40;  // FP4_E2M1
char* roundMode = const_cast<char*>("rint");
int64_t scaleAlg = 0;  // OCP
double maxDtypeValue = 0.0;

// 3. 获取 workspace 大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

aclnnStatus ret = aclnnSwigluMxQuantGetWorkspaceSize(
    x, nullptr,
    activateDim, activateLeft, swigluMode, clampLimit, gluAlpha, gluBias,
    groupMode, axis, dstType, roundMode, scaleAlg, maxDtypeValue,
    y, mxscale,
    &workspaceSize, &executor);

// 4. 分配 workspace
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// 5. 执行算子
ret = aclnnSwigluMxQuant(workspace, workspaceSize, executor, stream);

// 6. 释放资源
if (workspace != nullptr) {
    aclrtFree(workspace);
}
```

## 错误码

| 错误码 | 描述 |
|--------|------|
| ACLNN_SUCCESS | 接口调用成功 |
| ACLNN_ERROR_PARAM_INVALID | 参数无效 |
| ACLNN_ERROR_SHAPE_INVALID | 形状不满足约束 |
| ACLNN_ERROR_DTYPE_INVALID | 数据类型不支持 |
| ACLNN_ERROR_MEMORY_ALLOCATE | 内存分配失败 |

## 参考信息

- [SwiGLU 激活函数](https://arxiv.org/abs/2002.05202)
- [MX 量化规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-pdf-pdf)
