# FakeQuantWithMinMaxArgs

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | x |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | x |
| <term>Atlas 200I/500 A2 推理产品</term> | x |
| <term>Atlas 推理系列产品</term> | x |
| <term>Atlas 训练系列产品</term> | x |

## 功能说明

- 接口功能：对输入浮点张量执行伪量化（fake quantization）操作。将输入值先量化到指定位宽的整数范围，再反量化回浮点数，模拟量化/反量化引入的精度损失。输出仍为float32类型，shape与输入一致。本算子对应TensorFlow的`tf.quantization.fake_quant_with_min_max_args`。

- 计算公式：

  计算流程分为两阶段：

  **阶段一：Nudge参数准备（基于属性min、max、num_bits、narrow_range计算常量）**

  $$
  \text{quant\_min} = \begin{cases} 1 & \text{narrow\_range=true} \\ 0 & \text{narrow\_range=false} \end{cases}
  $$

  $$
  \text{quant\_max} = 2^{\text{num\_bits}} - 1
  $$

  $$
  \text{scale} = \frac{\text{max} - \text{min}}{\text{quant\_max} - \text{quant\_min}}
  $$

  $$
  \text{zero\_point\_from\_min} = \text{quant\_min} - \frac{\text{min}}{\text{scale}}
  $$

  nudged_zero_point的计算：若zero_point_from_min < quant_min，则nudged_zero_point = quant_min；若zero_point_from_min > quant_max，则nudged_zero_point = quant_max；否则nudged_zero_point = round(zero_point_from_min)。

  $$
  \text{nudged\_min} = (\text{quant\_min} - \text{nudged\_zero\_point}) \times \text{scale}
  $$

  $$
  \text{nudged\_max} = (\text{quant\_max} - \text{nudged\_zero\_point}) \times \text{scale}
  $$

  **阶段二：逐元素计算**

  $$
  y = \lfloor (\text{clamp}(x,\ \text{nudged\_min},\ \text{nudged\_max}) - \text{nudged\_min}) \times \frac{1}{\text{scale}} + 0.5 \rfloor \times \text{scale} + \text{nudged\_min}
  $$

## 参数说明

<table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待伪量化的输入张量。</td>
      <td><ul><li>支持空Tensor（0个元素时输出为相同shape的空Tensor）。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>min</td>
      <td>输入</td>
      <td>量化范围最小值。</td>
      <td><ul><li>要求min < max。</li><li>建议min <= 0（TensorFlow原始语义要求量化范围包含0）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>max</td>
      <td>输入</td>
      <td>量化范围最大值。</td>
      <td><ul><li>要求max > min。</li><li>建议max >= 0（TensorFlow原始语义要求量化范围包含0）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numBits</td>
      <td>输入</td>
      <td>量化位数。</td>
      <td><ul><li>取值范围为[2, 16]。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>narrowRange</td>
      <td>输入</td>
      <td>是否使用窄量化范围。</td>
      <td><ul><li>false时quant_min=0，true时quant_min=1。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>伪量化后的输出张量。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须与x一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
  </tbody></table>

## 约束说明

- aclnnFakeQuantWithMinMaxArgs默认确定性实现。
- 输入x和输出y的数据类型仅支持FLOAT（float32）。
- 属性numBits取值范围为[2, 16]。
- 属性min必须小于max。
- TensorFlow原始语义建议min <= 0且max >= 0，即量化范围包含零值。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|--------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_fake_quant_with_min_max_args](./examples/test_aclnn_fake_quant_with_min_max_args.cpp) | 通过aclnnFakeQuantWithMinMaxArgs接口方式调用FakeQuantWithMinMaxArgs算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| - | - | FakeQuantWithMinMaxArgs | - | FakeQuantWithMinMaxArgs算子适配开源仓 |