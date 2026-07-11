# LambApplyOptimizerAssign

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Kirin X90 处理器系列产品</term> | × |
|  <term>Kirin 9030 处理器系列产品</term> | × |

## 功能说明

- 算子功能：对模型中的一个参数完成LAMB优化器的Adam矩更新与偏差校正后的update计算（含可选权重衰减），并原地更新一阶矩inputm与二阶矩inputv。

- 计算公式：

  $next\_v = inputv \times mul2\_x + grad^2 \times mul3\_x$

  $next\_m = inputm \times mul0\_x + grad \times mul1\_x$

  $output0 = \frac{next\_m / (1 - mul0\_x^{steps})}{\sqrt{next\_v / (1 - mul2\_x^{steps})} + add2\_y} + input3 \times weight\_decay\_rate \times do\_use\_weight$

## 参数说明

<table><thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th><th>数据类型</th><th>数据格式</th></tr>
</thead><tbody>
    <tr><td>grad</td><td>输入</td><td>公式中的grad（梯度），主张量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>inputv</td><td>输入</td><td>公式中的inputv（二阶矩），主张量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>inputm</td><td>输入</td><td>公式中的inputm（一阶矩），主张量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>input3</td><td>输入</td><td>公式中的input3（参与权重衰减的参数），主张量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>mul0_x</td><td>输入</td><td>公式中的mul0_x（beta1），标量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>mul1_x</td><td>输入</td><td>公式中的mul1_x（1-beta1），标量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>mul2_x</td><td>输入</td><td>公式中的mul2_x（beta2），标量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>mul3_x</td><td>输入</td><td>公式中的mul3_x（1-beta2），标量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>add2_y</td><td>输入</td><td>公式中的add2_y（epsilon），标量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>steps</td><td>输入</td><td>公式中的steps（步数），标量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>do_use_weight</td><td>输入</td><td>公式中的do_use_weight（是否使用权重衰减），标量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>weight_decay_rate</td><td>输入</td><td>公式中的weight_decay_rate（权重衰减率），标量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>output0</td><td>输出</td><td>公式中的output0（update）。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>inputv</td><td>输出</td><td>更新后的inputv（二阶矩，原地更新）。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>inputm</td><td>输出</td><td>更新后的inputm（一阶矩，原地更新）。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
</tbody></table>

## 约束说明

- 是否支持空tensor：支持空进空出。
- 数据类型约束：所有输入与输出的数据类型必须一致，且同为FLOAT16或同为FLOAT；标量类输入为单元素系数（元素个数为1），其数据类型同样遵循上述一致性约束。
- shape关系：grad与inputv、grad与inputm两两shape需满足broadcast，output0与输出inputv取grad与inputv的broadcast结果，输出inputm取grad与inputm的broadcast结果。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| 图模式调用 | [test_geir_lamb_apply_optimizer_assign](./examples/test_geir_lamb_apply_optimizer_assign.cpp) | 通过算子IR构图方式调用LambApplyOptimizerAssign算子。 |
