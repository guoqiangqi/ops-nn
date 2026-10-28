# SoftmaxCrossEntropyWithLogits

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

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
    <td>表示模型的输出logits，公式中x_i。shape为2维[N, C]，支持dim=0/dim=1为1的广播。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>labels</td>
    <td>输入</td>
    <td>表示输入的labels，公式中y_i。数据类型与features一致；shape与features相同，或为dim=0/dim=1是1的广播shape（[1, C]、[N, 1]）。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>loss</td>
    <td>输出</td>
    <td>表示softmax和cross entropy的交叉熵损失，公式中loss。shape为1维[N]。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>backprop</td>
    <td>输出</td>
    <td>表示输入logits的反向梯度，公式中backprop。shape为features与labels广播后的2维shape。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

- <term>Atlas 训练系列产品</term>、<term>Atlas 推理系列产品</term>：数据类型支持FLOAT、FLOAT16。

## 约束说明

- aclnn直调通路：features与labels的维度固定为2（[N, C]），维度不为2时返回161002错误码；loss为1维[N]，backprop为2维（features与labels广播后的shape）；labels的数据类型须与features保持一致。
- 图模式（GE）：支持2D/4D输入，labels与features满足dim=0/dim=1（4D时含dim=2/dim=3）的广播规则；InferShape仅接受features/labels维度组合(2,2)、(2,1)、(1,2)、(4,4)，其余组合（含rank大于4、不满足广播规则）形状推导失败。
- 4D输入的图模式形状推导当前无执行侧（binary与ST用例）映射；proto声明的DT_DOUBLE同样无执行侧映射，有效执行数据类型为FLOAT、FLOAT16、BFLOAT16。
- 空输入（numel为0）：aclnn直调通路直接返回成功且不启动Kernel，loss输出内容保持未初始化；kernel/GEIR路径对空输入按设计拒绝（tiling失败），该场景行为未定义为稳定契约。
- 动态shape：算子开启动态编译、动态shape与动态rank编译开关。GE图输入为2D时允许-1（未知维度）标记，未知维度的推导行为受当前实现限制，不构成稳定契约；-2为二进制描述文件（binary.json）中的未知rank内部编码，非用户接口语义。
- 数据格式仅支持ND。

## 调用说明

| 调用方式   | 调用样例            | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_softmax_cross_entropy_with_logits](examples/test_aclnn_softmax_cross_entropy_with_logits.cpp) | 通过[aclnnSoftmaxCrossEntropyWithLogits](docs/aclnnSoftmaxCrossEntropyWithLogits.md)接口方式调用SoftmaxCrossEntropyWithLogits算子。 |
| GE图模式 | - | 通过[算子IR](op_graph/softmax_cross_entropy_with_logits_proto.h)构图方式调用SoftmaxCrossEntropyWithLogits算子。 |
