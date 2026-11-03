# aclnnHuberLossV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |

## 功能说明

- 接口功能：

  huber_loss_v2 实验域算子的两段式 aclnn 接口。out = 0.5*d^2 if |d|<delta else delta*(|d|-0.5*delta), d=x-y。

- 计算公式：

  $$
  out = 0.5*d^2 if |d|<delta else delta*(|d|-0.5*delta), d=x-y
  $$

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnHuberLossV2GetWorkspaceSize"接口获取入参并根据计算流程计算所需workspace大小，再调用"aclnnHuberLossV2"接口执行计算。

```Cpp
aclnnStatus aclnnHuberLossV2GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *y,
  float            param,
  aclTensor       *out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnHuberLossV2(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnHuberLossV2GetWorkspaceSize
- **y：**
  目标张量，shape/dtype 与 x 相同。

- **param：**
  float 类型标量参数（huber_loss_v2 的计算参数，含义见计算公式）。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- x 与 out 的 dtype 支持 float16 / float / bfloat16，格式支持 ND。
- out 的 shape 与 x 相同。

## 调用示例

参见 examples/test_aclnn_huber_loss_v2.cpp。
