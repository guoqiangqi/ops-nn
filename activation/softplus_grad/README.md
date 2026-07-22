# SoftplusGrad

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
- <term>Atlas 推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：支持
<!-- end id6 -->

## 功能说明

接口功能：Softplus激活函数的反向传播，对齐TensorFlow `raw_ops.SoftplusGrad`。

计算公式：

$$
backprops = gradients \times sigmoid(features) = \frac{gradients}{1 + exp(-features)}
$$

支持 NumPy 风格广播：gradients 和 features 可以有不同的 shape，输出 shape 为广播后的结果。

## 参数说明

  <table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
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
      <td>gradients</td>
      <td>输入</td>
      <td>表示梯度。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>features</td>
      <td>输入</td>
      <td>表示输入张量。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
     <tr>
      <td>backprops</td>
      <td>输出</td>
      <td>表示反向传播结果。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
  </table>

## 约束说明

- gradients、features、backprops的数据类型必须相同。
- gradients和features支持NumPy风格广播。
- 支持0-8维输入。

## 调用说明

| 调用方式   | 样例代码 | 说明 |
| ---------------- | -------- | ---- |
| 图模式  | [test_geir_softplus_grad.cpp](examples/arch35/test_geir_softplus_grad.cpp) | 通过GE IR构建图方式调用SoftplusGrad算子。 |
