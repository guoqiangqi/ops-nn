# ApplyKerasMomentum

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：执行Keras Momentum优化器的单步参数更新。根据动量系数momentum、学习率lr和梯度grad更新动量累积量accum，并按标准模式或Nesterov模式原地更新权重参数var（inplace 语义）。对标TensorFlow中`tf.raw_ops.ResourceApplyKerasMomentum`接口的计算语义。

- **计算公式**：

  $$
  \begin{aligned}
  accum_{new} &= momentum \cdot accum - lr \cdot grad
  \end{aligned}
  $$

  - 标准模式（use_nesterov = 0）：

  $$
  var_{new} = var + accum_{new}
  $$

  - Nesterov模式（use_nesterov = 1）：

  $$
  var_{new} = var + momentum \cdot accum_{new} - lr \cdot grad
  $$

  其中`momentum`为动量系数，`lr`为学习率，`grad`为当前梯度，`accum`为动量累积量，`var`为待更新的权重参数。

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
    <td>待更新的权重参数，对应公式中的var。Kernel内inplace更新，GE IR输出var_out与输入var共享Device内存。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>输入 (inplace 更新)</td>
    <td>动量累积量，对应公式中的accum。shape/dtype必须与var一致；Kernel内显式写回输入GM地址。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，对应公式中的lr。shape={1}的1元素scalar Tensor，dtype为FLOAT。</td>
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
    <td>动量系数，对应公式中的momentum。shape={1}的1元素scalar Tensor，dtype为FLOAT。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>var</td>
    <td>输出</td>
    <td>更新后的var Tensor，与输入var共享Device内存（inplace）。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>是否对更新操作加锁保护。Bool类型属性，默认值为false。</td>
    <td>Bool</td>
    <td>—</td>
  </tr>
  <tr>
    <td>use_nesterov</td>
    <td>属性</td>
    <td>是否使用Nesterov动量，对应公式中的use_nesterov。Bool类型属性，默认值为false（false=标准模式，true=Nesterov模式）。</td>
    <td>Bool</td>
    <td>—</td>
  </tr>
</tbody></table>

> **注**：accum 为 in-place 更新（与 TensorFlow ResourceApplyKerasMomentum 一致），不作为显式输出返回，计算结果直接写回输入地址。

## 约束说明
- var、accum、grad必须具有相同的数据类型和形状；var、accum、grad的rank支持0~8维（rank超过8维为非法输入）。
- lr、momentum为标量Tensor（shape={1}），数据类型为FLOAT。
- 支持动态Shape（-1表示未知维度）与动态Rank（-2表示未知rank）；动态场景下var、accum、grad的shape需保持一致。
- use_locking、use_nesterov为Bool类型属性，默认值为false。
- 输入合法性：var、accum、grad、lr、momentum均必须为有限值（不含NaN/±Inf）；含非有限值的输入属于非法输入，其输出结果未定义。
- 参数范围：lr、momentum、grad等参数的取值应保证中间计算结果（如 momentum*accum、lr*grad、var+accum'）落在目标数据类型的可表示范围内（FLOAT16约±65504、BFLOAT16/FLOAT32约±3.4e38）；超出可表示范围（溢出为Inf/NaN）的输入其输出结果未定义，建议调用方先行约束或做数值缩放。
- 数值稳定性：当 lr、grad、momentum 量级较大，或 var 与 accum 的更新量符号相消导致输出接近0时，结果对浮点舍入敏感，参考实现与被测实现的相对误差可能放大；此类输入建议按业务需求评估精度容忍度。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 图模式 | [test_geir_apply_keras_momentum](./examples/arch35/test_geir_apply_keras_momentum.cpp) | 通过 [算子IR](./op_graph/apply_keras_momentum_proto.h) 构图方式调用 ApplyKerasMomentum 算子。 |
| aclnn调用 | [test_aclnn_apply_keras_momentum](./examples/arch35/test_aclnn_apply_keras_momentum.cpp) | 通过 [aclnnApplyKerasMomentum](./docs/aclnnApplyKerasMomentum.md) 接口方式调用 ApplyKerasMomentum 算子。 |
