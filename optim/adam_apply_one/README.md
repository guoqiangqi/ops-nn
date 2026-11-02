# AdamApplyOne

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：对模型中的一个参数（如权重），完成Adam优化算法的单步计算和更新。

- 计算公式：

$output0 = input0^2 \times mul3\_x + input1 \times mul2\_x$

$output1 = input2 \times mul0\_x + input0 \times mul1\_x$

$output2 = input3 - \frac{output1}{\sqrt{output0} + add2\_y} \times input4$

## 参数说明

<table style="undefined;table-layout: fixed; width: 910px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
    <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
    </tr></thead>
<tbody>
    <tr>
    <td>input0</td>
    <td>输入</td>
    <td>梯度（gradient）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input1</td>
    <td>输入</td>
    <td>二阶矩估计（second moment estimate, v_t）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input2</td>
    <td>输入</td>
    <td>一阶矩估计（first moment estimate, m_t）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input3</td>
    <td>输入</td>
    <td>待更新参数（parameter to be updated）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input4</td>
    <td>输入</td>
    <td>学习率（learning rate）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul0_x</td>
    <td>输入</td>
    <td>beta1，一阶矩衰减系数，取值范围 [0, 1]。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul1_x</td>
    <td>输入</td>
    <td>1 - beta1，取值范围 [0, 1]。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul2_x</td>
    <td>输入</td>
    <td>beta2，二阶矩衰减系数，取值范围 [0, 1]。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul3_x</td>
    <td>输入</td>
    <td>1 - beta2，取值范围 [0, 1]。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>add2_y</td>
    <td>输入</td>
    <td>数值稳定项（epsilon for numerical stability）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output0</td>
    <td>输出</td>
    <td>更新后的二阶矩估计。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output1</td>
    <td>输出</td>
    <td>更新后的一阶矩估计。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output2</td>
    <td>输出</td>
    <td>更新后的参数。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## 约束说明

### 数据类型约束
- 全部输入和输出必须与 input0 保持同一数据类型（FLOAT16、FLOAT32 或 BFLOAT16 之一）。混合数据类型将返回错误码 EZ0021。

### 形状约束
- **广播关系**：全部输入 shape 须可广播到对应输出 shape。不可广播时返回错误码 EZ0018。
- **输出 shape 推导**：
  - output0 的 shape = broadcast(input0.shape, input1.shape)
  - output1 的 shape = broadcast(input0.shape, input2.shape)
  - output2 的 shape = broadcast(input2.shape, input3.shape)
- **秩域**：支持秩（维度数）范围为 0（标量）到 8。
- **维度取值范围**：每个维度的大小范围为 [1, INT32_MAX]。
- **动态 shape**：支持 -1（表示未知维度大小）和 -2（表示未知秩）。

### 空 tensor 与标量
- 支持空 tensor（零元素，如 shape 为 (0, 3)）和 rank-0 标量 tensor。
- 输出 shape 遵循上述广播推导关系。

### 非连续 tensor
- 支持非连续输入 tensor（包括存储偏移、转置、切片、非单位步长等视图）。
- 输出 tensor 独立分配，非原地操作（输出不与输入共享存储）。

### 精度与特殊值
- **精度路径**：
  - BFLOAT16：通过 FP32 中间量计算后回写为 BFLOAT16。
  - FLOAT16：全程 FP16 计算。
  - FLOAT32：全程 FP32 计算。
- **特殊值行为**：
  - NaN/Inf 传播：输入包含 NaN/Inf 时传播到输出。
  - 除数为零：当 sqrt(output0) + add2_y = 0 时产生 Inf。
  - 负数开方：当 output0 < 0 时产生 NaN。

### 值域约束
- **input1**：必须 ≥ 0（二阶矩估计非负）。
- **mul0_x、mul1_x、mul2_x、mul3_x**：取值范围 [0, 1]（beta 系数）。
- 违反值域约束时行为未定义，建议上层框架在调用前校验。

### 无效输入处理
- **不可广播 shape**：返回错误码 EZ0018。
- **混合或不支持的数据类型**：返回错误码 EZ0021。
- **不支持的 format**：返回相应错误码。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| GE图模式 | [test_geir_adam_apply_one](./examples/test_geir_adam_apply_one.cpp)   | 通过[算子IR](./op_graph/adam_apply_one_proto.h)构图方式调用AdamApplyOne算子。该样例仅演示调用方式，不含精度比对。 |
