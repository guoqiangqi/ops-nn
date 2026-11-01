# aclnnLeakyReluV3

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |

## 功能说明

- 接口功能：

  leaky_relu_v3 实验域算子的两段式 aclnn 接口。out = max(x,0) + negativeSlope*min(x,0)。

- 计算公式：

  $$
  out = max(x,0) + negativeSlope*min(x,0)
  $$

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnLeakyReluV3GetWorkspaceSize"接口获取入参并根据计算流程计算所需workspace大小，再调用"aclnnLeakyReluV3"接口执行计算。

```Cpp
aclnnStatus aclnnLeakyReluV3GetWorkspaceSize(
  const aclTensor *x,
  double           negativeSlope,
  aclTensor       *out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnLeakyReluV3(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnLeakyReluV3GetWorkspaceSize

- **negativeSlope：** double 类型标量，负半轴斜率（默认 0.01）。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- x 与 out 的 dtype 支持 float16 / float / bfloat16，格式支持 ND。
- out 的 shape 与 x 相同。

## 调用示例

参见 examples/test_aclnn_leaky_relu_v3.cpp。
