# BatchNormGradV3

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：[BatchNormV3](../batch_norm_v3/README.md)的反向传播，用于计算输入张量的梯度，以便在反向传播过程中更新模型参数。

- 计算公式：

  - 当training为true时：
  
    $$
    dx = \frac{weight}{ n{\sqrt{saveVar + eps}} }(n * dy - \sum^m_{i=0}{dy} - \frac{x-saveMean}{ {\sqrt{saveVar + eps}} }\sum^m_{i=0}({dy} *\frac{x-saveMean}{ {\sqrt{saveVar + eps}} } ))
    $$

    $$
    dweight = \sum^m_{i=0}[{dy} * (x - saveMean)] * \frac{1}{ {\sqrt{saveVar + eps}} } 
    $$

    $$
    dbias = \sum^m_{i=0}{dy} 
    $$

  - 当training为false时：

    $$
    dx = dy * \frac{1}{ {\sqrt{runningVar + eps}} } * weight
    $$

    $$
    dweight = \sum^m_{i=0}[{dy} * (x - runningMean)] * \frac{1}{ {\sqrt{runningVar + eps}} } 
    $$

    $$
    dbias = \sum^m_{i=0}{dy} 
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
      <td>dy</td>
      <td>输入</td>
      <td><ul><li>梯度输入，对应公式中的`dy`。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW、NHWC、NDHWC、NCDHW</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td><ul><li>正向的输入Tensor，对应公式中的`x`。</li><li>数据类型、shape、数据格式均需要与dy保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW、NHWC、NDHWC、NCDHW</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>输入</td>
      <td><ul><li>权重参数，对应公式中的`weight`。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>running_mean</td>
      <td>输入</td>
      <td><ul><li>训练期间计算的平均值，对应公式中的`runningMean`。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>running_var</td>
      <td>输入</td>
      <td><ul><li>训练期间计算的方差，对应公式中的`runningVar`。</li><li>一个1D张量，shape长度与x中C轴的长度相等，数据类型需要与running_mean保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>save_mean</td>
      <td>输入</td>
      <td><ul><li>保存的均值，对应公式中的`saveMean`。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>save_rstd</td>
      <td>输入</td>
      <td><ul><li>保存的标准差的倒数，对应公式中(saveVar + eps)开平方的倒数。</li><li>一个1D张量，shape长度与x中C轴的长度相等。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>is_training</td>
      <td>可选属性</td>
      <td><ul><li>标记是否训练场景。true表示训练场景，false表示推理场景。</li><li>默认为true。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>添加到方差中的值，以避免出现除以零的情况，对应公式中的`eps`。</li><li>默认为1e-5。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dx</td>
      <td>输出</td>
      <td><ul><li>输入Tensor的梯度，对应公式中的`dx`。</li><li>数据类型、shape、数据格式均需要与dy保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW、NHWC、NDHWC、NCDHW</td>
    </tr>
    <tr>
      <td>dweight</td>
      <td>输出</td>
      <td><ul><li>缩放参数的梯度，对应公式中的`dweight`。</li><li>一个1D张量，shape长度与x中C轴的长度相等，数据类型需要与weight保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dbias</td>
      <td>输出</td>
      <td><ul><li>偏置参数的梯度，对应公式中的`dbias`。</li><li>一个1D张量，shape长度与x中C轴的长度相等，数据类型需要与weight保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn调用 | [test_aclnn_batch_norm_backward](./examples/test_aclnn_batch_norm_backward.cpp)   | 通过[aclnnBatchNormBackward](docs/aclnnBatchNormBackward.md)接口方式调用BatchNormGradV3算子。 |
| aclnn调用 | [test_aclnn_fast_batch_norm_backward](./examples/test_aclnn_fast_batch_norm_backward.cpp)   | 通过[aclnnFastBatchNormBackward](docs/aclnnFastBatchNormBackward.md)接口方式调用BatchNormGradV3算子。 |
| 图模式调用 | - | 通过[算子IR](./op_graph/batch_norm_grad_v3_proto.h)构图方式调用BatchNormGradV3算子。 |
