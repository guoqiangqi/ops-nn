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

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的grad（梯度），主张量，shape需与inputv、inputm分别满足broadcast关系。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>inputv</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的inputv（二阶矩），主张量，shape需与grad满足broadcast关系，其broadcast结果决定output0与输出inputv的shape。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>inputm</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的inputm（一阶矩），主张量，shape需与grad满足broadcast关系，其broadcast结果决定输出inputm的shape。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input3</td>
      <td>输入</td>
      <td>支持空Tensor。公式中的input3（参与权重衰减的参数），主张量。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul0_x</td>
      <td>输入</td>
      <td>不支持空Tensor。公式中的mul0_x（beta1），标量，向主张量广播。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul1_x</td>
      <td>输入</td>
      <td>不支持空Tensor。公式中的mul1_x（1-beta1），标量，向主张量广播。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul2_x</td>
      <td>输入</td>
      <td>不支持空Tensor。公式中的mul2_x（beta2），标量，向主张量广播。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mul3_x</td>
      <td>输入</td>
      <td>不支持空Tensor。公式中的mul3_x（1-beta2），标量，向主张量广播。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>add2_y</td>
      <td>输入</td>
      <td>不支持空Tensor。公式中的add2_y（epsilon），标量，向主张量广播。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>steps</td>
      <td>输入</td>
      <td>不支持空Tensor。公式中的steps（步数），标量，向主张量广播。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>do_use_weight</td>
      <td>输入</td>
      <td>不支持空Tensor。公式中的do_use_weight（是否使用权重衰减），标量，向主张量广播。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight_decay_rate</td>
      <td>输入</td>
      <td>不支持空Tensor。公式中的weight_decay_rate（权重衰减率），标量，向主张量广播。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output0</td>
      <td>输出</td>
      <td>支持空Tensor。公式中的output0（update），shape取grad与inputv的broadcast结果。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>inputv</td>
      <td>输出</td>
      <td>支持空Tensor。更新后的inputv（二阶矩，原地更新），shape取grad与inputv的broadcast结果。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>inputm</td>
      <td>输出</td>
      <td>支持空Tensor。更新后的inputm（一阶矩，原地更新），shape取grad与inputm的broadcast结果。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 所有输入的数据类型必须一致，同为FLOAT16或同为FLOAT。
- 标量类输入通过scalar2tensor_one处理，不校验元素个数，计算时向主张量广播。
- 主张量grad与inputv、grad与inputm需两两满足broadcast关系：output0与输出inputv取grad与inputv的broadcast结果，输出inputm取grad与inputm的broadcast结果。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| 图模式调用 | [test_geir_lamb_apply_optimizer_assign](./examples/test_geir_lamb_apply_optimizer_assign.cpp) | 通过算子IR构图方式调用LambApplyOptimizerAssign算子。 |
