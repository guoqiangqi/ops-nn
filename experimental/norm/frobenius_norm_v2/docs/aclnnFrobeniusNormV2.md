# aclnnFrobeniusNormV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |

## 功能说明

- 接口功能：

  frobenius_norm_v2 实验域算子的两段式 aclnn 接口。本实现为 elementwise surrogate：out = sqrt(x^2) = |x|，非真 Frobenius 归约。

- 计算公式：

  $$
  out = sqrt(x^2) elementwise (Frobenius surrogate)
  $$

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnFrobeniusNormV2GetWorkspaceSize"接口获取入参并根据计算流程计算所需workspace大小，再调用"aclnnFrobeniusNormV2"接口执行计算。

```Cpp
aclnnStatus aclnnFrobeniusNormV2GetWorkspaceSize(
  const aclTensor *x,
  aclTensor       *out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnFrobeniusNormV2(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnFrobeniusNormV2GetWorkspaceSize

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- x 与 out 的 dtype 支持 float16 / float / bfloat16，格式支持 ND。
- out 的 shape 与 x 相同。

## 调用示例

参见 examples/test_aclnn_frobenius_norm_v2.cpp。
