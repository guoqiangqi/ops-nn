# aclnnHingeEmbeddingLossV2

> **Copyright (c) 2026 Huawei Technologies Co., Ltd.**
>
> This program is free software, you can redistribute it and/or modify it under the terms and conditions of
> the CANN Open Software License Agreement Version 2.0 (the "License").
> Please refer to the License for details. You may not use this file except in compliance with the License.
> THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
> INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
> See LICENSE in the root of the software repository for the full text of the License.

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |

## 功能说明

- 接口功能：

  hinge_embedding_loss_v2 实验域算子的两段式 aclnn 接口。out = x if y==1 else max(0, margin - x)。

- 计算公式：

  $$
  out = x if y==1 else max(0, margin - x)
  $$

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnHingeEmbeddingLossV2GetWorkspaceSize"接口获取入参并根据计算流程计算所需workspace大小，再调用"aclnnHingeEmbeddingLossV2"接口执行计算。

```Cpp
aclnnStatus aclnnHingeEmbeddingLossV2GetWorkspaceSize(
  const aclTensor *x,
  aclTensor       *out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnHingeEmbeddingLossV2(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnHingeEmbeddingLossV2GetWorkspaceSize
- **param：**
  float 类型标量参数（hinge_embedding_loss_v2 的计算参数，含义见计算公式）。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- x 与 out 的 dtype 支持 float16 / float / bfloat16，格式支持 ND。
- out 的 shape 与 x 相同。

## 调用示例

参见 examples/test_aclnn_hinge_embedding_loss_v2.cpp。
