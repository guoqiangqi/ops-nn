# InplaceApplyAdagrad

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

- **算子功能**：执行 Adagrad（V1）优化器的单步参数更新。通过累积历史梯度的平方和来自适应调整每个参数的学习率。Inplace 语义，var 和 accum 输出与输入共享 Device 内存。对标被退役的 `ApplyAdagradD` 接口的计算语义（Adagrad V1，无 epsilon 项）。

- **计算公式**：

  $$
  \begin{aligned}
  accum\_new &= accum + grad^2 \\
  var\_new   &= var - lr \times \frac{grad}{\sqrt{accum\_new}}
  \end{aligned}
  $$

  其中`lr`为学习率；`accum`更新受update_slots参数控制：当update_slots=false时，accum_new = accum（不更新累积和）。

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
    <td>输入 / 输出 (inplace)</td>
    <td>待更新的参数张量，应来自Variable。对应公式中的var。Kernel内inplace更新，输出与输入var共享Device内存。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>输入 / 输出 (inplace)</td>
    <td>梯度平方累积和，应来自Variable。对应公式中的accum。shape/dtype 必须与var一致；Kernel内inplace更新，输出与输入accum共享Device内存。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，对应公式中的lr。shape为[]或{1}的标量 Tensor，dtype必须与var一致。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad</td>
    <td>输入</td>
    <td>当前梯度Tensor，对应公式中的grad。shape/dtype 必须与var一致。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>update_slots</td>
    <td>属性</td>
    <td>是否更新accum。默认true。当设为false时，accum保持不变。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>是否在更新时加锁。默认false。当前实现不支持设置为true，传入true时Tiling阶段报错。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>var (output)</td>
    <td>输出</td>
    <td>更新后的var Tensor，与输入var共享Device内存（inplace）。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum (output)</td>
    <td>输出</td>
    <td>更新后的accum Tensor，与输入accum共享Device内存（inplace）。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- 输入张量var、accum、grad必须具有相同的形状和数据类型
- 支持空Tensor
- 支持的维度范围为0-8维
- `update_slots`和`use_locking`为可选属性，默认值分别为`true`和`false`；仅支持`use_locking=false`。
- `lr`的shape须为`[]`或`[1]`。
- 本算子为 Adagrad V1 语义，分母无 epsilon 项；若需要 epsilon 数值稳定性保护，请使用 InplaceApplyAdagradV2。

## 调用说明

| 调用方式 | 调用样例                                                                     | 说明                                                               |
|--------------|--------------------------------------------------------------------------|------------------------------------------------------------------|
| 图模式 | [test_geir_inplace_apply_adagrad](./examples/arch35/test_geir_inplace_apply_adagrad.cpp) | 通过 [算子IR](./op_graph/inplace_apply_adagrad_proto.h) 构图方式调用 InplaceApplyAdagrad 算子。 |
