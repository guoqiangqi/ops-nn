# InplaceApplyKerasMomentum

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：执行Keras Momentum优化器的单步参数更新。根据动量系数momentum、学习率lr和梯度grad更新动量累积量accum，并按标准模式或Nesterov模式原地更新权重参数var（inplace语义）。双输出版本：var和accum均显式输出并inplace写回。对标TensorFlow中`tf.raw_ops.ResourceApplyKerasMomentum`接口的计算语义。

- **计算公式**：

  $$
  \begin{aligned}
  accum_{new} &= momentum \cdot accum - lr \cdot grad
  \end{aligned}
  $$

  - 标准模式（use_nesterov = False）：

  $$
  var_{new} = var + accum_{new}
  $$

  - Nesterov模式（use_nesterov = True）：

  $$
  var_{new} = var + momentum \cdot accum_{new} - lr \cdot grad
  $$

  其中`momentum`为动量系数，`lr`为学习率，`grad`为当前梯度，`accum`为动量累积量，`var`为待更新的权重参数。状态写回（inplace语义）：`accum ← accum_new`，`var ← var_new`。

## 参数说明

<table style="table-layout: fixed; width: 1500px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 300px">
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
    <td>var</td>
    <td>输入</td>
    <td>待更新的权重参数，对应公式中的var。来自Variable。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>输入</td>
    <td>动量累积量，对应公式中的accum。shape/dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，对应公式中的lr。scalar Tensor，dtype为FLOAT。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad</td>
    <td>输入</td>
    <td>当前梯度Tensor，对应公式中的grad。shape/dtype必须与var一致。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>momentum</td>
    <td>输入</td>
    <td>动量系数，对应公式中的momentum。scalar Tensor，dtype为FLOAT。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>是否加锁。NPU单流执行忽略，保留属性兼容TF。默认False。</td>
    <td>Bool</td>
    <td>-</td>
  </tr>
  <tr>
    <td>use_nesterov</td>
    <td>属性</td>
    <td>是否使用Nesterov动量。True时切换var更新公式为Nesterov模式。默认False。</td>
    <td>Bool</td>
    <td>-</td>
  </tr>
  <tr>
    <td>var</td>
    <td>输出</td>
    <td>更新后的var Tensor，与输入var共享Device内存（inplace）。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>输出</td>
    <td>更新后的accum Tensor，与输入accum共享Device内存（inplace）。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明
- var、accum、grad必须具有相同的数据类型和形状。
- lr、momentum必须为scalar Tensor，数据类型为FLOAT。
- 输出var、accum与输入var同shape（inplace语义）。
- 不支持广播（broadcast）。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 图模式 | [test_geir_inplace_apply_keras_momentum](./examples/arch35/test_geir_inplace_apply_keras_momentum.cpp) | 通过 [算子IR](./op_graph/inplace_apply_keras_momentum_proto.h) 构图方式调用 InplaceApplyKerasMomentum 算子。 |
