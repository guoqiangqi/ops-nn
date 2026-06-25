# ApplyAdagradV2d

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：根据Adagrad V2算法更新变量"var"和累积器"accum"。

- 计算公式：

  $$
  accum\_new = accum + grad^2
  $$

  $$
  var\_new = var - lr \times \frac{grad}{\sqrt{accum\_new} + \epsilon}
  $$

  - 若update_slots = False：

    $$
    accum\_new = accum
    $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
<col style="width: 100px">
<col style="width: 150px">
<col style="width: 280px">
<col style="width: 330px">
<col style="width: 120px">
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
    <td>var</td>
    <td>输入</td>
    <td>待更新的参数张量，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>accum</td>
    <td>输入</td>
    <td>梯度平方累积和，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>grad</td>
    <td>输入</td>
    <td>梯度张量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率标量Tensor，典型值0.01。</td>
    <td>FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>epsilon</td>
    <td>输入</td>
    <td>用于数值稳定性的小常数标量Tensor，典型值1e-10。</td>
    <td>FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>update_slots</td>
    <td>属性</td>
    <td>是否更新accum，默认为True。</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>out_var</td>
    <td>输出</td>
    <td>更新后的参数张量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>out_accum</td>
    <td>输出</td>
    <td>更新后的梯度平方累积和。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## 约束说明

- 输入张量var、accum、grad必须具有相同的形状和数据类型。
- 支持空Tensor。
- 支持的维度范围为0-8维。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_apply_adagrad_v2d](./examples/arch35/test_aclnn_apply_adagrad_v2d.cpp) | 通过[aclnnApplyAdagradV2D](./docs/aclnnApplyAdagradV2D.md)接口方式调用ApplyAdagradV2d算子。 |
