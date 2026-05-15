<!--
 Copyright (c) 2026 Huawei Technologies Co., Ltd.
 This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 CANN Open Software License Agreement Version 2.0 (the "License").
 Please refer to the License for details. You may not use this file except in compliance with the License.
 THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 See LICENSE in the root of the software repository for the full text of the License.

 NOTE: Portions of this content were AI-generated and have been
 technically reviewed for functional accuracy and security
-->

# LarsV2Update

> MindSpore `LARSV2Update` / TensorFlow `tf.contrib.opt.LARSOptimizer` 语义的 stage-2 LARS 梯度缩放算子在 Ascend 950 上的自定义实现。配合 `SquareSumAll` 使用：上游算子先把 `||w||^2 / ||g||^2` 归约成两个 1-element 标量，本算子读这些标量、按 LARS 公式生成 trust-ratio coefficient，并对梯度做逐元素重缩放。

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 本次交付仅适配 <term>Ascend 950PR/Ascend 950DT</term>（DAV_3510 / `__NPU_ARCH__ == 3510`）。其他产品后续按规划扩展。

## 功能说明

- **算子功能**：实现 LARS（Layer-wise Adaptive Rate Scaling，You et al. 2017）优化器的第二阶段——给定权重 $w$ 与梯度 $g$ 以及它们的全维平方和 $w_s = \sum w_i^2$、$g_s = \sum g_i^2$，计算 trust-ratio 系数 $\text{coef}$ 并把 weight decay 合入梯度，输出重缩放后的等效梯度 $y$ 用于下游 `ApplyMomentum`。

- **计算公式**：

  $$
  wn = \sqrt{w_s}, \quad gn = \sqrt{g_s}
  $$

  $$
  \text{coef} = \begin{cases}
  1 & \text{if } wn = 0 \text{ or } gn = 0 \\
  \dfrac{\eta \cdot wn}{gn + \beta \cdot wn + \epsilon} & \text{otherwise}
  \end{cases}
  $$

  $$
  y[i] = \text{coef} \cdot (g[i] + \beta \cdot w[i])
  $$

  其中 $\eta=$ `hyperpara`（trust coefficient，典型 1e-3），$\beta=$ `weight_decay`（标量张量），$\epsilon=$ `epsilon`（数值稳定项），`learning_rate` 为标量张量。

- **`use_clip` 路径**：当 `use_clip=true` 时，把 $\text{coef}$ 除以 `learning_rate` 后 clamp 到 $[0, 1]$，对齐 TBE LARSV2Update 的 clip 语义。

- **使用场景**：大 batch 训练（ResNet/BERT 在 batch_size=32K 量级）下的 LARS step；本算子只产出 $y$，不更新 $var$；下游通常衔接 `ApplyMomentum`/`ApplyKerasMomentum`。

- **数值稳定边界**：当 $wn=0$ 或 $gn=0$（如训练第 1 步、全 0 梯度）时旁路 LARS，直接令 $\text{coef}=1$，保证不产生 NaN/Inf。

## 参数说明

| 参数名 | 输入/输出 | 数据类型 | 数据格式 | 维度 rank | 说明 |
|--------|-----------|----------|----------|-----------|------|
| w             | 输入 | FLOAT | ND | 1-8 | 权重张量 |
| g             | 输入 | FLOAT | ND | 1-8 | 梯度张量，shape == w |
| w_square_sum  | 输入 | FLOAT | ND | 1   | 1-element 标量，$\sum w_i^2$ |
| g_square_sum  | 输入 | FLOAT | ND | 1   | 1-element 标量，$\sum g_i^2$ |
| weight_decay  | 输入 | FLOAT | ND | 1   | 1-element 标量，$\beta$ |
| learning_rate | 输入 | FLOAT | ND | 1   | 1-element 标量；仅 `use_clip=true` 路径使用 |
| hyperpara     | Attr (float) | float | - | 标量 | trust coefficient $\eta$，默认 1e-3 |
| epsilon       | Attr (float) | float | - | 标量 | 防 0 分母，默认 1e-5 |
| use_clip      | Attr (bool)  | bool  | - | 标量 | 是否对 coef 做 [0, 1] clamp |
| y             | 输出 | FLOAT | ND | 1-8 | 重缩放后的等效梯度，shape/dtype 与 g 一致 |

## 约束说明

- **dtype**：iteration-1 仅支持 FLOAT (fp32)；其他 dtype 后续迭代按规划扩展。
- **shape 约束**：`w` 与 `g` 的 numel 必须一致，rank ∈ [1, 8]；`w_square_sum` / `g_square_sum` / `weight_decay` / `learning_rate` 必须是 1-element 张量。
- **空 tensor**：当 `g` 元素数为 0 时，接口直接返回成功，不执行任何计算。
- **数值稳定性**：要求 `epsilon > 0`，`weight_decay >= 0`；当 `w_square_sum=0` 或 `g_square_sum=0` 时算子内部把 coef 旁路为 1，避免发散。
- **`use_clip` 路径与 `learning_rate=0`**：clip 路径里 `coef = clamp(coef / learning_rate, 0, 1)`；当 `learning_rate=0` 时算子按 0 处理（避免除零），最终得到 `coef = 0`。

## 调用说明

| 调用方式 | 调用样例 |
|----------|----------|
| aclnn 调用 | [examples/arch35/test_aclnn_lars_v2_update.cpp](./examples/arch35/test_aclnn_lars_v2_update.cpp) |

## 目录结构

```
lars_v2_update/
├── README.md                              # 本文件
├── CMakeLists.txt                         # 顶层 CMake 配置
├── op_host/                               # Host 侧 (InferShape / Tiling / OpDef)
│   ├── lars_v2_update_def.cpp
│   ├── lars_v2_update_infershape.cpp
│   └── lars_v2_update_tiling.cpp
├── op_kernel/                             # Device 侧 Kernel 实现
│   ├── lars_v2_update.cpp
│   ├── lars_v2_update.h
│   ├── lars_v2_update_tiling_data.h
│   └── lars_v2_update_tiling_key.h
├── examples/
│   └── arch35/
│       └── test_aclnn_lars_v2_update.cpp  # aclnn 两段式接口调用示例
└── tests/                                 # UT/ST 占位
```

## 参考文献

- You, Gitman, Ginsburg (2017). "Large Batch Training of Convolutional Networks." arXiv:1708.03888
- MindSpore `LARSV2Update`
- TensorFlow `tf.contrib.opt.LARSOptimizer`
