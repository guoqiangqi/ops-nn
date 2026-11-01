# CosineEmbedLossV2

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

- 算子功能：

  out = 1 - cos(x1,x2) if y==1 else max(0, cos(x1,x2)-margin)。

## 参数说明

| 参数名 | 输入/输出 | 类型 | 说明 |
|:------|:--------:|:----:|:-----|
| x     | 输入     | tensor | 输入张量，支持 float16 / float / bfloat16，ND 格式 |
| out   | 输出     | tensor | 输出张量，shape/dtype 与 x 相同 |

## 约束说明

- 输入张量必须连续（AutoContiguous）。

## 支持的型号

- Atlas A2 训练系列产品（ascend910b / ascend910_93）

## 调用示例

参见 examples/test_aclnn_cosine_embed_loss_v2.cpp 与 docs/aclnnCosineEmbedLossV2.md。
