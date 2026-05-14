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

  BatchNorm的前向计算公式为：
  $$
  y = \frac{(x - E(x))}{\sqrt{Var(x) + ε}} * γ + β
  $$

  BatchNormGrad反向传播计算梯度：
  $$
  \frac{\partial L}{\partial x} = \frac{γ}{\sqrt{Var(x) + ε}} * \left(\frac{\partial L}{\partial y} - \frac{\frac{\partial L}{\partial β}}{N} - \frac{(x - E(x))}{\sqrt{Var(x) + ε}} * \frac{\frac{\partial L}{\partial γ}}{N}\right)
  $$

  其中：
  - $\frac{\partial L}{\partial y}$为输入梯度y_backprop
  - $\frac{\partial L}{\partial γ}$为输出梯度scale_backprop（对所有样本的梯度累加）
  - $\frac{\partial L}{\partial β}$为输出梯度offset_backprop（对所有样本的梯度累加）
  - $N$为样本总数（对于NCHW格式，N = batch_size * height * width）
  - $E(x)$为均值，$Var(x)$为方差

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
      <td>
      <ul><li>反向传播的梯度输入，对应公式中的$\frac{\partial L}{\partial y}$。</li><li>shape维度至少是2D，与输入x的shape保持一致。</li></ul>
      </td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>
      <ul><li>BatchNorm前向计算的输入张量。</li><li>shape维度至少是2D，与y_backprop的shape保持一致。</li></ul>
      </td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输入</td>
      <td>
      <ul><li>BatchNorm前向计算的权重参数γ。</li><li>一个1D张量，shape与输入x的维度C相同，如果输入x是ND格式，shape与输入x的第2维度相同。</li></ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_1</td>
      <td>输入</td>
      <td><ul><li>BatchNorm前向计算的输出。训练模式：保存的均值E(x)；推理模式：运行的均值。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_2</td>
      <td>输入</td>
      <td><ul><li>BatchNorm前向计算的输出。训练模式：保存的inv_var：(1/sqrt(epsilon + variance))；推理模式：运行的方差。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_3</td>
      <td>可选输入</td>
      <td><ul><li>一个只包含一个元素的一维张量，仅出于与TensorFlow兼容的目的而存在，数据无意义。</li><li>shape为[1]。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>添加到方差中的小值以避免除以零，对应公式中的ε。</li><li>默认值为1e-4f。</li></ul></td>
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
      <td><ul><li>输入x的梯度，对应公式中的$\frac{\partial L}{\partial x}$。</li><li>数据类型、数据格式、shape与输入x保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>scale_backprop</td>
      <td>输出</td>
      <td><ul><li>scale的梯度，对应公式中的$\frac{\partial L}{\partial γ}$。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset_backprop</td>
      <td>输出</td>
      <td><ul><li>offset的梯度，对应公式中的$\frac{\partial L}{\partial β}$。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_4</td>
      <td>输出</td>
      <td><ul><li>预留空间输出，数据无实际意义。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_5</td>
      <td>输出</td>
      <td><ul><li>预留空间输出，数据无实际意义。</li><li>一个1D张量，shape与入参scale保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 本算子的前一层必须是BatchNorm算子。
- 输入reserve_space_1和reserve_space_2必须来自BatchNorm算子的输出。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_batch_norm_grad](./examples/test_geir_batch_norm_grad.cpp)   | 通过[算子IR](./op_graph/batch_norm_grad_proto.h)构图方式调用BatchNormGrad算子。 |
