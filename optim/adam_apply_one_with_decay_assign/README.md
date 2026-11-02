# AdamApplyOneWithDecayAssign

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：对模型中的一个参数（如权重），完成Adam优化算法的单步计算和更新。

- 计算公式：

$output_0 = input_0^2 \times mul_3\_x + input_1 \times mul_2\_x$

$output_1 = input_2 \times mul_0\_x + input_0 \times mul_1\_x$

$output_2 = input_3 - (\frac{output_1}{\sqrt(output_0) + add_2\_y} + input_3 \times mul_4\_x) \times input_4$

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
    <td>待更新参数对应的梯度，公式中的input0。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input1</td>
    <td>输入</td>
    <td>更新前的二阶矩（梯度平方的滑动平均），公式中的input1。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input2</td>
    <td>输入</td>
    <td>更新前的一阶矩（梯度的滑动平均），公式中的input2。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input3</td>
    <td>输入</td>
    <td>待更新的参数（如权重），公式中的input3。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input4</td>
    <td>输入</td>
    <td>学习率，要求为标量或shape size为1，取值需大于0，公式中的input4。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul0_x</td>
    <td>输入</td>
    <td>一阶矩滑动平均系数beta1，要求为标量或shape size为1，取值需大于0，公式中的mul0_x。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul1_x</td>
    <td>输入</td>
    <td>一阶矩中梯度的权重1-beta1，要求为标量或shape size为1，取值范围为[0, 1]，公式中的mul1_x。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul2_x</td>
    <td>输入</td>
    <td>二阶矩滑动平均系数beta2，要求为标量或shape size为1，取值需大于0，公式中的mul2_x。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul3_x</td>
    <td>输入</td>
    <td>二阶矩中梯度平方的权重1-beta2，要求为标量或shape size为1，取值范围为[0, 1]，公式中的mul3_x。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul4_x</td>
    <td>输入</td>
    <td>权重衰减系数，要求为标量或shape size为1，取值需大于或等于0，公式中的mul4_x。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>add2_y</td>
    <td>输入</td>
    <td>提升数值稳定性的平滑项epsilon，要求为标量或shape size为1，取值需大于0，公式中的add2_y。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input1</td>
    <td>输出</td>
    <td>更新后的二阶矩，公式中的output0。算子注册的输出端口名与输入input1同名，表示对input1的原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input2</td>
    <td>输出</td>
    <td>更新后的一阶矩，公式中的output1。算子注册的输出端口名与输入input2同名，表示对input2的原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input3</td>
    <td>输出</td>
    <td>更新后的参数，公式中的output2。算子注册的输出端口名与输入input3同名，表示对input3的原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## 约束说明

- 数据类型一致性：11个输入与3个输出的数据类型必须完全相同，否则在Tiling阶段校验失败（错误码EZ0021）。

- 标量约束：input4、mul0_x、mul1_x、mul2_x、mul3_x、mul4_x、add2_y这7个超参输入必须为标量或shape size为1，否则在Tiling阶段校验失败（错误码EZ0009）。

- shape约束：input0~input3需满足广播兼容，三个输出的shape由输入广播推导（output0由input0与input1推导，output1由input0与input2推导，output2由input2与input3推导），不兼容时InferShape阶段失败（错误码EZ9999）。

- 取值范围：input4大于0，mul0_x大于0，mul1_x取值范围为[0, 1]，mul2_x大于0，mul3_x取值范围为[0, 1]，mul4_x大于或等于0，add2_y大于0。

- 不支持空tensor：输入各维度尺寸必须为正数。传入含0维度的tensor时，算子在Tiling阶段拒绝执行（dimension collapse failed，返回INVALID_TILING）。

- 数据格式：仅支持ND。

- 维度约束：输入最大支持8维。超过8维时由CANN编译入口拦截（错误码E80012），而非算子自身校验。

- 数值行为：FLOAT16、BFLOAT16输入在Kernel内部提升为FLOAT32计算，计算完成后回写为原始数据类型；NaN、Inf按IEEE 754规则传播；当sqrt(output0) + add2_y为0时，按IEEE 754除零语义产生Inf或NaN。设备实测表明，极值域（如input4接近FLOAT32最大值3.4e38、标量取次正规数）场景下，中间结果可能被设备侧flush-to-zero，output2与CPU参考实现存在差异，本算子不承诺次正规数与flush-to-zero语义。

- 错误码（设备实测）：算子Tiling阶段校验失败返回EZ0019、EZ0021、EZ0009、EZ9999；缺少必选输入时由CANN编译入口返回E80001，维度超限返回E80012。

- 大用例隔离：单个tensor超过1 GiB的用例需隔离执行，在ST用例CSV中通过is_enabled、priority、remark字段标注。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| GE图模式 | [test_geir_adam_apply_one_with_decay_assign](./examples/test_geir_adam_apply_one_with_decay_assign.cpp)   | 通过[算子IR](./op_graph/adam_apply_one_with_decay_assign_proto.h)构图方式调用AdamApplyOneWithDecayAssign算子。 |
