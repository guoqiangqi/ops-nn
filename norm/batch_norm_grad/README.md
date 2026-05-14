# BatchNormGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     √    |
|  <term>Atlas 推理系列产品</term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：BatchNorm的反向传播，用于计算BatchNorm操作的梯度。

- 计算公式：

  记 $\hat{x} = \frac{x - reserve\_space\_1}{\sqrt{reserve\_space\_2 + epsilon}}$，$rstd = \frac{1}{\sqrt{reserve\_space\_2 + epsilon}}$，$N$ 为每个通道的样本总数（对于NCHW格式，$N = batch\_size \times H \times W$；对于NHWC格式，$N = batch\_size \times H \times W$）。$\sum$ 表示对每个通道内的所有 $N$ 个样本求和。

  **训练模式（is_training = true）：**

  输入 reserve_space_1 保存前向计算的均值 $E(x)$，reserve_space_2 保存前向计算的逆方差 $rstd = \frac{1}{\sqrt{Var(x) + \epsilon}}$。

  三个输出梯度的计算公式：

  $$
  offset\_backprop = \sum y\_backprop
  $$

  $$
  scale\_backprop = \sum \left(y\_backprop \cdot \hat{x}\right)
  $$

  $$
  x\_backprop = scale \cdot rstd \cdot \left(y\_backprop - \frac{1}{N} \cdot \left(\hat{x} \cdot scale\_backprop + offset\_backprop\right)\right)
  $$

  **推理模式（is_training = false）：**

  输入 reserve_space_1 保存运行均值 $E_{running}$，reserve_space_2 保存运行方差 $Var_{running}$（需结合属性 $epsilon$ 计算 $rstd = \frac{1}{\sqrt{Var_{running} + epsilon}}$）。推理模式下均值和方差为固定常量，梯度不通过它们反传。由属性 output_mask 控制各梯度输出的使能（默认 output_mask = [true, false, false]，即仅输出 x_backprop）。

  $$
  x\_backprop = y\_backprop \cdot scale \cdot rstd = y\_backprop \cdot \frac{scale}{\sqrt{reserve\_space\_2 + epsilon}}
  $$

  $$
  scale\_backprop = \sum \left(y\_backprop \cdot \frac{x - reserve\_space\_1}{\sqrt{reserve\_space\_2 + epsilon}}\right)
  $$

  $$
  offset\_backprop = \sum y\_backprop
  $$


## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>y_backprop</td>
      <td>输入</td>
      <td><ul><li>反向传播的梯度输入，对应公式中的`y_backprop`。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW、NHWC、NCDHW、NDHWC</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td><ul><li>BatchNorm前向计算的输入张量，对应公式中的`x`。</li><li>数据类型、shape、数据格式均需要与y_backprop保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW、NHWC、NCDHW、NDHWC</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输入</td>
      <td><ul><li>BatchNorm前向计算的权重参数γ，对应公式中的`scale`。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_1</td>
      <td>输入</td>
      <td><ul><li>BatchNorm前向计算的输出，对应公式中的`reserve_space_1`。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_2</td>
      <td>输入</td>
      <td><ul><li>BatchNorm前向计算的输出，对应公式中的`reserve_space_2`。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_3</td>
      <td>可选输入</td>
      <td><ul><li>BatchNorm前向计算的输出，不参与本算子的实际计算，仅出于与TensorFlow兼容的目的而保留。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>添加到方差中的小值以避免除以零，对应公式中的`epsilon`。</li><li>默认值为1e-4f。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>可选属性</td>
      <td><ul><li>指定输入x的数据格式，支持"NHWC"、"NCHW"、"NDHWC"、"NCDHW"。</li><li>默认值为"NHWC"。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_training</td>
      <td>可选属性</td>
      <td><ul><li>标记是否训练场景，true表示训练场景，false表示推理场景。</li><li>默认值为true。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_mask</td>
      <td>可选属性</td>
      <td><ul><li>仅在推理模式下有效，用于决定输出x_backprop、scale_backprop和offset_backprop是否包含实际结果。</li><li>默认值为[true, false, false]。</li></ul></td>
      <td>ListBool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>x_backprop</td>
      <td>输出</td>
      <td><ul><li>输入x的梯度，对应公式中的`x_backprop`。</li><li>数据类型、数据格式、shape与输入x保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW、NHWC、NCDHW、NDHWC</td>
    </tr>
    <tr>
      <td>scale_backprop</td>
      <td>输出</td>
      <td><ul><li>scale的梯度，对应公式中的`scale_backprop`。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset_backprop</td>
      <td>输出</td>
      <td><ul><li>offset的梯度，对应公式中的`offset_backprop`。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_4</td>
      <td>输出</td>
      <td><ul><li>预留空间输出，数据无实际意义。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_5</td>
      <td>输出</td>
      <td><ul><li>预留空间输出，数据无实际意义。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | - | 通过[算子IR](./op_graph/batch_norm_grad_proto.h)构图方式调用BatchNormGrad算子。 |
