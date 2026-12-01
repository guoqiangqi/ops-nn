# InplaceApplyAdam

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

- **算子功能**：执行 Adam 优化器的单步参数更新。利用一阶动量 m 和二阶动量 v 的指数滑动平均，并做偏差修正（beta1_power/beta2_power 由调用方传入），自适应调整每个参数的学习率。Inplace 语义，var/m/v 输出与输入共享 Device 内存。对标被退役的 `ApplyAdamD` 接口的计算语义。

- **计算公式**：

  $$
  \begin{aligned}
  m_t   &= beta_1 \times m + (1 - beta_1) \times grad \\
  v_t   &= beta_2 \times v + (1 - beta_2) \times grad^2 \\
  lr_t  &= lr \times \frac{\sqrt{1 - beta_2^{power}}}{1 - beta_1^{power}} \\
  var\_new &= var - \frac{lr_t \times m_t}{\sqrt{v_t} + epsilon}
  \end{aligned}
  $$

  当 `use_nesterov=true` 时，采用 Nesterov 动量变体：

  $$
  \begin{aligned}
  mt\_ahead &= beta_1 \times m_t + (1 - beta_1) \times grad \\
  var\_new  &= var - \frac{lr_t \times mt\_ahead}{\sqrt{v_t} + epsilon}
  \end{aligned}
  $$

  其中 $beta_1$、$beta_2$、$epsilon$、$lr$、$beta_1^{power}$、$beta_2^{power}$ 均为标量 Tensor 输入。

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
    <td>m</td>
    <td>输入 / 输出 (inplace)</td>
    <td>一阶动量估计，应来自Variable。对应公式中的m。shape/dtype 必须与var一致；Kernel内inplace更新，输出与输入m共享Device内存。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v</td>
    <td>输入 / 输出 (inplace)</td>
    <td>二阶动量估计，应来自Variable。对应公式中的v。shape/dtype 必须与var一致；Kernel内inplace更新，输出与输入v共享Device内存。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta1_power</td>
    <td>输入</td>
    <td>beta1的累积幂（$beta_1^{t}$），对应公式中的$beta_1^{power}$。shape为[]或{1}的标量 Tensor，dtype必须与var一致。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta2_power</td>
    <td>输入</td>
    <td>beta2的累积幂（$beta_2^{t}$），对应公式中的$beta_2^{power}$。shape为[]或{1}的标量 Tensor，dtype必须与var一致。</td>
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
    <td>beta1</td>
    <td>输入</td>
    <td>一阶动量衰减系数，对应公式中的$beta_1$。shape为[]或{1}的标量 Tensor，dtype必须与var一致。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta2</td>
    <td>输入</td>
    <td>二阶动量衰减系数，对应公式中的$beta_2$。shape为[]或{1}的标量 Tensor，dtype必须与var一致。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>epsilon</td>
    <td>输入</td>
    <td>数值稳定性保护项，对应公式中的$epsilon$。shape为[]或{1}的标量 Tensor，dtype必须与var一致。</td>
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
    <td>use_locking</td>
    <td>属性</td>
    <td>是否在更新时加锁。默认false。当前实现不支持设置为true，传入true时Tiling阶段报错。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>use_nesterov</td>
    <td>属性</td>
    <td>是否使用Nesterov动量变体。默认false。</td>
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
    <td>m (output)</td>
    <td>输出</td>
    <td>更新后的m Tensor（一阶动量），与输入m共享Device内存（inplace）。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v (output)</td>
    <td>输出</td>
    <td>更新后的v Tensor（二阶动量），与输入v共享Device内存（inplace）。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- 输入张量var、m、v、grad必须具有相同的形状和数据类型
- 支持空Tensor
- 支持的维度范围为0-8维
- `use_locking`和`use_nesterov`为可选属性，默认值均为`false`；仅支持`use_locking=false`。
- 标量Tensor输入（beta1_power/beta2_power/lr/beta1/beta2/epsilon）的shape须为`[]`或`[1]`，且dtype必须与var一致。
- 内部计算以FP32精度进行（FP16/BF16输入经Cast后计算，输出经round-to-nearest-even转回）。

## 调用说明

| 调用方式 | 调用样例                                                                     | 说明                                                               |
|--------------|--------------------------------------------------------------------------|------------------------------------------------------------------|
| 图模式 | [test_geir_inplace_apply_adam](./examples/arch35/test_geir_inplace_apply_adam.cpp) | 通过 [算子IR](./op_graph/inplace_apply_adam_proto.h) 构图方式调用 InplaceApplyAdam 算子。 |
