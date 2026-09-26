# aclnnScatterAddBwd

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 算子功能：ScatterAddBwd 是 ScatterAdd 前向算子的反向算子，用于计算前向源张量 `x` 和逐行缩放因子 `s` 的梯度。算子根据索引 `indices` 从上游梯度 `y_grad` 中按行取出对应数据，分别计算 `x_grad` 和 `s_grad`，常用于 MoE（Mixture of Experts）模型训练中的反向传播。

- 计算公式：

  对于每个源行 $i = 0, 1, \ldots, N-1$：

  $$
  x\_grad[i, :] = y\_grad[indices[i], :] \times s[i]
  $$

  $$
  s\_grad[i] = \sum_{j=0}^{H-1} y\_grad[indices[i], j] \times x[i, j]
  $$

  其中 $N$ 为源行数，$H$ 为隐藏维度，$indices[i]$ 为目标行索引。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnScatterAddBwdGetWorkspaceSize”接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用“aclnnScatterAddBwd”接口执行计算。

```Cpp
aclnnStatus aclnnScatterAddBwdGetWorkspaceSize(
  const aclTensor* yGrad,
  const aclTensor* x,
  const aclTensor* s,
  const aclTensor* indices,
  aclTensor*       xGrad,
  aclTensor*       sGrad,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnScatterAddBwd(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnScatterAddBwdGetWorkspaceSize

- **参数说明：**

  | 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度(shape) |
  | :--- | :---: | :--- | :--- | :---: | :--- |
  | yGrad | 输入 | 上游梯度张量，源行 `i` 对应目标行 `indices[i]`。 | FLOAT16、BFLOAT16 | ND | (D, H) |
  | x | 输入 | 前向中的源张量。 | FLOAT16、BFLOAT16 | ND | (N, H) |
  | s | 输入 | 前向中的逐行缩放因子。 | FLOAT16、BFLOAT16 | ND | (N,) |
  | indices | 输入 | 目标行索引。 | INT32 | ND | (N,) |
  | xGrad | 输出 | `x` 的梯度，形状与 `x` 一致。 | FLOAT16、BFLOAT16 | ND | (N, H) |
  | sGrad | 输出 | `s` 的梯度，形状与 `s` 一致。 | FLOAT16、BFLOAT16 | ND | (N,) |
  | workspaceSize | 输出 | 返回需要在 Device 侧申请的 workspace 大小。 | - | - | - |
  | executor | 输出 | 返回 op 执行器，包含了算子计算流程。 | - | - | - |

- **返回值：**

  aclnnStatus 类型，返回 0 表示成功，其它值表示失败。

## aclnnScatterAddBwd

- **参数说明：**

  | 参数名 | 输入/输出 | 描述 |
  | :--- | :---: | :--- |
  | workspace | 输入 | Device 侧申请的 workspace 内存地址。 |
  | workspaceSize | 输入 | Device 侧申请的 workspace 大小，固定为 0。 |
  | executor | 输入 | op 执行器，包含了算子计算流程。 |
  | stream | 输入 | 执行算子的 aclrtStream。 |

- **返回值：**

  aclnnStatus 类型，返回 0 表示成功，其它值表示失败。

## 约束说明

- `yGrad`、`x`、`s`、`xGrad`、`sGrad` 的数据类型必须一致，仅支持 FLOAT16、BFLOAT16。
- `indices` 的数据类型仅支持 INT32。
- `yGrad`、`x`、`xGrad` 的 `dim[1]`（隐藏维度 H）必须相同。
- `x`、`s`、`indices`、`xGrad`、`sGrad` 的 `dim[0]`（行数 N）必须相同。
- `yGrad` 和 `x` 必须为 2 维张量，`s`、`indices` 必须为 1 维张量。
- 隐藏维度 H 需满足 `align(H) * element_size * 12 <= 180KB`（受 UB 容量限制）。

## 调用示例

以下是单算子调用示例，完整的编译运行方法可参考 [test_aclnn_scatter_add_bwd.cpp](../examples/test_aclnn_scatter_add_bwd.cpp)。

```Cpp
// 1. 创建输入/输出 tensor（示例：yGrad (2,2), x (2,2), s (2,), indices (2,)，BF16）
// 2. 两段式接口调用
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnScatterAddBwdGetWorkspaceSize(yGrad, x, s, indices, xGrad, sGrad, &workspaceSize, &executor);
aclnnScatterAddBwd(workspaceAddr, workspaceSize, executor, stream);
```
