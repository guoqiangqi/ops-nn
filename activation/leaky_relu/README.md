# LeakyRelu

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：支持
<!-- end id6 -->

## 功能说明

- 接口功能：激活函数，用于解决Relu函数在输入小于0时输出为0的问题，避免神经元无法更新参数。
- 计算公式：

  $$
  out = max(0,self) + negativeSlope * min(0,self)
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 813px"><colgroup>
  <col style="width: 103px">
  <col style="width: 144px">
  <col style="width: 194px">
  <col style="width: 256px">
  <col style="width: 116px">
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
      <td>self</td>
      <td>输入</td>
      <td>待进行LeakyRelu激活函数的入参，公式中的self。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>negativeSlope</td>
      <td>输入</td>
      <td>表示self < 0时的斜率，公式中的negativeSlope。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
      <tr>
      <td>out</td>
      <td>输出</td>
      <td>待进行LeakyRelu激活函数的出参。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="910" id7 -->
  - <term>Atlas 训练系列产品</term>：数据类型支持FLOAT、FLOAT16。
  <!-- end id7 -->
  
## 约束说明

- negativeSlope使用整型类型作为属性输入，而输入self是FLOAT类型，那么如果negativeSlope大于2^24或小于-2^24可能存在精度损失。同理，如果输入self是FLOAT16类型，那么negativeSlope大于2^11或小于-2^11可能存在精度损失。

## 调用说明

| 调用方式   | 样例代码                                                                         | 说明                                                                                 |
| ---------------- |------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| aclnn接口  | [test_aclnn_leaky_relu.cpp](examples/test_aclnn_leaky_relu.cpp) | 通过[aclnnLeakyRelu&aclnnInplaceLeakyRelu](docs/aclnnLeakyRelu&aclnnInplaceLeakyRelu.md)接口方式调用LeakyRelu算子。 |
| aclnn接口  | [test_aclnn_inplace_leaky_relu.cpp](examples/test_aclnn_inplace_leaky_relu.cpp) | 通过[aclnnLeakyRelu&aclnnInplaceLeakyRelu](docs/aclnnLeakyRelu&aclnnInplaceLeakyRelu.md)接口方式调用LeakyRelu算子。 |
