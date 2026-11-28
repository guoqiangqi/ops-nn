# SoftmaxCrossEntropyWithLogits

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 接口功能：计算softmax和cross entropy的交叉熵损失，并给出对输入logits的反向梯度。
- 计算公式：

  $$
  \text{loss} = - \sum_i y_i \cdot \log(\text{softmax}(x_i))
  $$

$$
\text{backprop} = \text{softmax}(x_i) - y_i
$$

其中，$x_i$对应输入的features，$y_i$对应输入的labels。

## 参数说明

<table style="table-layout: fixed; width: 910px"><colgroup>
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
    <td>features</td>
    <td>输入</td>
    <td>表示模型的输出logits，公式中x_i。aclnn API下shape为2维[N, C]；GE图模式（Graph Engine，图引擎）支持2D与4D。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>labels</td>
    <td>输入</td>
    <td>表示输入的labels，公式中y_i。数据类型与features一致。aclnn API下shape必须与features完全相同；GE图模式下shape与features相同，或在对应维上一方为1时按广播处理。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>loss</td>
    <td>输出</td>
    <td>表示softmax和cross entropy的交叉熵损失，公式中loss。aclnn API及GE图模式2D输入时为1维[N]；GE图模式4D输入时为4维[d0, 1, d2, d3]（类别维d1被归约并置1）。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>backprop</td>
    <td>输出</td>
    <td>表示输入logits的反向梯度，公式中backprop。aclnn API下shape与features相同；GE图模式为features与labels广播后的shape。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- aclnn API：features与labels的维度固定为2（[N, C]）且两者shape必须完全相同，不满足时返回161002错误码。
- GE图模式：支持2D与4D输入，features与labels在对应维上shape相同或其中一方为1时按广播处理；形状推导仅接受features与labels的维度组合(2, 2)、(2, 1)、(1, 2)、(4, 4)，其余组合（含rank大于4、不满足广播规则）形状推导失败。
- 执行侧支持范围：4D输入的GE图模式形状推导当前无执行侧实现映射；算子IR中声明的DT_DOUBLE同样无执行侧映射，实际可执行的数据类型为FLOAT、FLOAT16、BFLOAT16。
- 空输入：features为空Tensor（元素个数为0）时，不执行SoftmaxCrossEntropyWithLogits计算并返回成功。其中shape为[N, 0]且N大于0时，loss的N个元素均置为0，backprop为空Tensor；N为0时loss与backprop均为空Tensor。
- 动态shape：GE图模式下2D输入允许使用-1标记未知维度，未知维度不参与广播校验，推导结果中对应维同样为-1；4D输入不支持动态shape。
- 数据格式：仅支持ND。

## 调用说明

| 调用方式   | 调用样例            | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_softmax_cross_entropy_with_logits](examples/test_aclnn_softmax_cross_entropy_with_logits.cpp) | 通过[aclnnSoftmaxCrossEntropyWithLogits](docs/aclnnSoftmaxCrossEntropyWithLogits.md)接口方式调用SoftmaxCrossEntropyWithLogits算子。|
| GE图模式 | - | 通过[算子IR](op_graph/softmax_cross_entropy_with_logits_proto.h)构图方式调用SoftmaxCrossEntropyWithLogits算子。|
