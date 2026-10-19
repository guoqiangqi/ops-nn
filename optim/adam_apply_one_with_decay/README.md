# AdamApplyOneWithDecay

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

**说明**: 当前算子仅在Ascend 950（arch35架构）上注册和构建，其他产品系列需单独适配。

## 功能说明

- 算子功能：对模型中的一个参数（如权重），完成Adam优化算法的单步计算和更新。

- 计算公式：

$output_0 = input_0^2 \times mul_3\_x + input_1 \times mul_2\_x$

$output_1 = input_2 \times mul_0\_x + input_0 \times mul_1\_x$

$output_2 = input_3 - ((\frac{output_1}{\sqrt(output_0) + add_2\_y}) + input_3 \times mul_4\_x) \times input_4$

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
    <td>二阶矩（second moment）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input2</td>
    <td>输入</td>
    <td>一阶矩（first moment）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input3</td>
    <td>输入</td>
    <td>待更新的参数（如权重）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input4</td>
    <td>输入</td>
    <td>学习率（learning rate），必须大于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul0_x</td>
    <td>输入</td>
    <td>beta1系数，必须大于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul1_x</td>
    <td>输入</td>
    <td>1-beta1系数，取值范围[0,1]。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul2_x</td>
    <td>输入</td>
    <td>beta2系数，必须大于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul3_x</td>
    <td>输入</td>
    <td>1-beta2系数，取值范围[0,1]。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul4_x</td>
    <td>输入</td>
    <td>权重衰减系数（weight decay），必须大于等于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>add2_y</td>
    <td>输入</td>
    <td>用于提升数值稳定性的常数项（epsilon），必须大于0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output0</td>
    <td>输出</td>
    <td>更新后的二阶矩。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output1</td>
    <td>输出</td>
    <td>更新后的一阶矩。</td>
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

### 形状约束
- 所有输入不允许空tensor（shape中任一维度为0）。
- 前四个输入（input0、input1、input2、input3）的形状必须满足NumPy广播规则。
- 所有输出的形状与前四个输入广播后的形状相同。
- 支持的秩（rank）范围：0-8维。
- 动态shape标记：-1会被InferShape合并为实际维度，-2会被传播；tiling阶段会拒绝包含-1或-2的shape。

### 数据类型约束
- 所有输入和输出的数据类型必须一致，支持BFLOAT16、FLOAT16、FLOAT。
- 对于FLOAT16和BFLOAT16类型，内部计算使用FLOAT32精度，最终结果转换回输入类型。

### 取值约束
- input4（学习率）：必须大于0
- mul0_x（beta1）：必须大于0
- mul1_x（1-beta1）：必须在[0, 1]范围内
- mul2_x（beta2）：必须大于0
- mul3_x（1-beta2）：必须在[0, 1]范围内
- mul4_x（权重衰减）：必须大于等于0
- add2_y（数值稳定项）：必须大于0

### 其他约束
- 非连续内存布局支持：算子内部会处理非连续布局。
- 标量超参（input4至add2_y）可以是非0维tensor（如1维1元素），会进行广播。
- NaN/Inf处理：算子不做特殊处理，输出由硬件计算行为决定。

### 异常场景
- 当违反上述约束时，算子会返回错误码。

## 调用说明

| 样例代码 | 说明                                                           |
|------------------------------------------------------------------------|--------------------------------------------------------------|
| [test_geir_adam_apply_one_with_decay](./examples/test_geir_adam_apply_one_with_decay.cpp)   | 通过[算子IR](./op_graph/adam_apply_one_with_decay_proto.h)构图方式调用AdamApplyOneWithDecay算子（GE图模式）。 |
