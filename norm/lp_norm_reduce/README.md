/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

# LpNormReduce

## 产品支持情况

| 产品 | 是否支持 |
|:-----|:-------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |

## 功能说明

- 算子功能：计算 Lp 范数归一化两段式计算链的**归约段（前段）**。对输入 x 在 axes 指定的轴上计算 $y = \sum{\vert x_i \vert}^{p}$，**不开 p 次根、不夹 epsilon**（开根与 epsilon 夹紧由同仓 [LpNormUpdate](../lp_norm_update/README.md) 承担，两段按 `LpNormReduce → LpNormUpdate` 组合使用）。
- 计算公式：

  $$
  y = \sum_{i \in \_ax} \lvert x_i \rvert^{p}
  $$

  有效归约轴集 `_ax`：axes 为空（默认 `{}`）→ 全轴归约；否则先负轴归一（axis < 0 时按 axis + rank(x)）再去重。根据 Int 属性 p 的取值分派 7 个计算分支：

  | p 取值 | 数学表达 | 说明 |
  |:-------|:---------|:-----|
  | 2147483647（INT_MAX，+inf 映射） | $y = \max_{i \in \_ax} \lvert x_i \rvert$ | 绝对值最大 |
  | -2147483648（INT_MIN，-inf 映射） | $y = \min_{i \in \_ax} \lvert x_i \rvert$ | 绝对值最小 |
  | 0 | $y = \sum_{i \in \_ax} \mathbb{1}[\lvert x_i \rvert \neq 0]$ | 非零元素计数（$0^{0}$ 按计数语义记 0） |
  | 1 | $y = \sum_{i \in \_ax} \lvert x_i \rvert$ | 绝对值和 |
  | 2（默认） | $y = \sum_{i \in \_ax} x_i^{2}$ | 平方和 |
  | 3 | $y = \sum_{i \in \_ax} \lvert x_i \rvert^{3}$ | 立方和 |
  | 其他整数（含负 p） | $y = \sum_{i \in \_ax} \lvert x_i \rvert^{p}$ | 幂路径（Power） |

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:-------|:--------------|:-----|:--------|:--------|
| x | 输入 | 表示待归约的输入 tensor，对应公式中 x。支持 0 维标量（storage shape 按 1 维处理）与任意阶（rank ≤ 8）ND 输入，含空维。 | FLOAT16、FLOAT、BFLOAT16 | ND |
| p | 属性 | <ul><li>表示范数阶数，对应公式中 p。</li><li>默认值 2。</li><li>取值为整数；$+\infty$/$-\infty$ 经 INT_MAX(2147483647)/INT_MIN(-2147483648) 映射传入。</li><li>负 p 走 Power 路径（数学正确处理，含 0 元素时结果为 inf，不报错）。</li></ul> | INT | - |
| axes | 属性 | <ul><li>表示归约轴列表。</li><li>默认值 {}，空表示全轴归约。</li><li>负轴按 axis + rank(x) 归一；重复 axes 归一 + 去重后按有效轴集归约。</li></ul> | LIST_INT | - |
| keepdim | 属性 | <ul><li>表示是否保留归约维。</li><li>默认值 false（归约维删除）；true 时归约维保留为 1。</li><li>仅影响输出 shape，不影响数值。</li></ul> | BOOL | - |
| epsilon | 属性 | <ul><li>数值稳定常数，仅为对齐算子 IR 契约保留。</li><li>默认值 1e-12。**reduce 段不参与任何计算**（epsilon 夹紧是 LpNormUpdate 的职责）。</li></ul> | FLOAT | - |
| y | 输出 | 表示归约结果 $\sum{\vert x_i \vert}^{p}$，对应公式中 y。dtype 恒同输入 x；shape 由 axes/keepdim 推导（axes 空全轴归约、负轴归一、keepdim 保留/删除归约维）。 | FLOAT16、FLOAT、BFLOAT16 | ND |

## 约束说明

- 仅支持 GEIR 图模式调用，无 ACLNN 接口（调用形态见下方调用说明）。
- 输出 y 的 dtype 恒等于输入 x（无 x=FP16 → y=FP32 组合）；FP16/BF16 输入内部升 FP32 计算累加后 cast 回原 dtype，±inf 分支（max/min）无累加误差。
- **负 p 精度差 caveat**：负 p（及 \|p\| ≥ 4 的其他整数）走 Power 路径，存在固有精度损失（家族同款实现口径）；精度验收按 dtype 容差（FP16 1e-3 / BF16 5e-3 / FP32 1e-4）执行，超差 case 单独评估。
- **axes 指向 shape=1 维精度差 caveat**：当 axes 指向的归约维长度为 1 时，计算结果可能有精度差（契约已知行为，如实保留）。
- **P0 计数输出精确域**：p=0 时输出为非负整数计数；计数 ≤ 256 时 BF16 输出为精确整数，计数 > 256 时受 BF16 7-bit 尾数表示限制按 RINT 舍入（如 10000 → 9984，输出 dtype 的固有表示属性，非算子缺陷）。
- **空 Tensor × p=±inf 报错**：当 p 为 INT_MAX/INT_MIN 且（任一归约维长度为 0，或 axes 为空且输入总元素数为 0）时，max/min 无单位元，图编译（tiling）期报错（attribute_value_out_of_range）。非归约维空且归约维非空（如 shape=[0,4] × axes=[-1]，含 ±inf）不报错，正常输出空 Tensor。
- 空 Tensor × 求和类分支（p=0/1/2/3 及其他整数）输出 0（sum 单位元）；非归约维为 0 时输出空 Tensor。
- 负 p 且输入含 0 元素时，$\sum\vert x_i \rvert^{p} = $ inf（0 的负幂），不报错。
- 输入含 NaN 时，sum/max/min 归约均传播 NaN；结果超出输出 dtype 表示域时按 IEEE 规则取 ±inf（如 FP16 输入 60000、p=2 → 输出 +inf）。
- 确定性说明：默认确定性实现，同一 tiling 下相同输入输出 bitwise 可复现（累加顺序 stable_in_axis）。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|:--------|:--------|:-----|
| GE 图模式（静态 shape） | [test_geir_lp_norm_reduce](examples/test_geir_lp_norm_reduce.cpp) | 通过[算子 IR](op_graph/lp_norm_reduce_proto.h) 构图方式调用 LpNormReduce 算子。 |
| GE 图模式（动态 shape） | 同上（`dynamic` 模式） | 动态构图（输入 desc 全 -1 + `ge.compile_dynamic_mode=1`），输出 shape/dtype 由算子 InferShape/InferDataType 推导，样例对推导结果显式断言。 |

GEIR 样例编译（先 `source <CANN>/set_env.sh`，算子需已部署到 CANN 环境）：

```bash
cd examples
cmake -B build && cmake --build build -j16
./build/test_geir_lp_norm_reduce static    # 静态构图（axes/keepdim 全部场景）
./build/test_geir_lp_norm_reduce dynamic   # 动态构图（InferShape/InferDataType 看护）
```
