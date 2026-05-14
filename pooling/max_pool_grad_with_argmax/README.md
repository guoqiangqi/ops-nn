# MaxPoolGradWithArgmax

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>                   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>   |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>                   |     ×    |
|  <term>Atlas 推理系列产品</term>                           |     ×    |
|  <term>Atlas 训练系列产品</term>                           |     ×    |

## 功能说明

- 算子功能：正向最大池化MaxPoolWithArgmax的反向梯度计算。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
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
      <td>x</td>
      <td>输入</td>
      <td>输入x</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>NHWC</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>梯度Tensor</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>NHWC</td>
    </tr>
    <tr>
      <td>argmax</td>
      <td>输入</td>
      <td>正向最大池化输出的索引</td>
      <td>INT32、INT64</td>
      <td>NHWC</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>输入属性</td>
      <td>池化窗口大小</td>
      <td>Int</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>输入属性</td>
      <td>窗口移动步长</td>
      <td>Int</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>pads</td>
      <td>输入属性</td>
      <td>每一条边补充的层数</td>
      <td>Int</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出梯度</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>NHWC</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

仅支持图模式调用，不支持aclnn直接调用。

## 补充说明

该算子为MaxPoolWithArgmax的历史版本，推荐使用[MaxPoolGradWithArgmaxV3](../max_pool_grad_with_argmax_v3/README.md)。