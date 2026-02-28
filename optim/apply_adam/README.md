/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

# ApplyAdam

## 产品支持情况

Ascend 950

## 功能说明

- 算子功能：实现 Adam 优化器算法的原地更新功能，根据 Adam 算法更新 var 参数。

- 计算公式：

  $$
  lr = learning\_rate \times \frac{\sqrt{1 - \beta\_2\_power}}{1 - \beta\_1\_power}
  $$

  $$
  m = m + (1 - \beta\_1) \times (grad - m)
  $$

  $$
  v = v + (1 - \beta\_2) \times (grad \times grad - v)
  $$

  $$
  \text{if } use\_nesterov == \text{True}:
  $$

  $$
  var = var - lr \times \frac{m \times \beta\_1 + (1 - \beta\_1) \times grad}{\epsilon + \sqrt{v}}
  $$

  $$
  \text{else}:
  $$

  $$
  var = var - lr \times \frac{m}{\epsilon + \sqrt{v}}
  $$

## 参数说明

<table>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>var</td>
      <td>输入/输出</td>
      <td>待更新的变量张量（原地更新）</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>m</td>
      <td>输入（隐式更新）</td>
      <td>Adam 优化器的一阶动量参数（隐式原地更新）</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v</td>
      <td>输入（隐式更新）</td>
      <td>Adam 优化器的二阶动量参数（隐式原地更新）</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta1_power</td>
      <td>输入</td>
      <td>β1 的幂次方（β1^t），标量</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta2_power</td>
      <td>输入</td>
      <td>β2 的幂次方（β2^t），标量</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lr</td>
      <td>输入</td>
      <td>学习率（learning_rate），标量</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta1</td>
      <td>输入</td>
      <td>Adam 算法的 β1 参数，标量</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta2</td>
      <td>输入</td>
      <td>Adam 算法的 β2 参数，标量</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>输入</td>
      <td>防止除零的小常数，标量</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>梯度张量</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>属性</td>
      <td>是否使用锁保护更新操作（可选，默认 false）</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>use_nesterov</td>
      <td>属性</td>
      <td>是否使用 Nesterov 动量（可选，默认 false）</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入张量（var, m, v, grad）必须具有相同的 shape 和数据类型
- 标量输入（beta1_power, beta2_power, lr, beta1, beta2, epsilon）的 shape 必须为 1 或为标量
- 所有输入和输出的数据类型必须保持一致，支持 FLOAT16、BFLOAT16、FLOAT32

## 实现要点

### 非D实现特性

ApplyAdam 是非D实现算子，具有以下特征：

1. **原型定义**：
   - 输入：var, m, v, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad（10个输入）
   - 输出：var（1个输出，与输入 var 同名表示原地更新）

2. **隐式更新机制**：
   - m 和 v 参数在原型中仅作为输入定义
   - 在 Kernel 实现（`*_apt.cpp`）中，通过 `sch.Init` 将 m 和 v 同时作为输入和输出传入，实现原地更新
   - DAG 计算图中使用 `Vec::CopyOut` 将 m 和 v 搬出

3. **与 D 实现的区别**：
   - D 实现（ApplyAdamD）：原型输出包含 var, m, v 三个参数
   - 非D 实现（ApplyAdam）：原型输出仅包含 var，m 和 v 隐式更新

### 精度提升

算子内部计算时，将 float16 或 bfloat16 类型的输入提升到 float32 进行计算，计算完成后转换回原始类型输出，确保数值稳定性。

### atvoss 模板实现

使用 atvoss 的 Elementwise 模板实现：
- 使用 `ElementwiseSch` 调度器
- 使用 `EleBaseTilingData` 结构体
- 使用自定义 Op 实现 Adam 算法的核心计算：
  - `CalcMt`：计算一阶动量 m 的更新
  - `CalcVt`：计算二阶动量 v 的更新
  - `CalcVarT`：计算 var 的更新（非 Nesterov 模式）
  - `CalcVarTNesterov`：计算 var 的更新（Nesterov 模式）

## TilingKey 设计

TilingKey 使用tilingkey模板化方法，根据schMode和属性use_nesterov自动生成

## 工作空间

算子不占用额外的用户工作空间，仅使用系统工作空间（通过 `GetLibApiWorkSpaceSize()` 动态获取）。
