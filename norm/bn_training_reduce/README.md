# BNTrainingReduce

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

- 算子功能：对输入x做批量归一化训练的Reduce阶段，沿C轴以外的轴（N、H、W或N、D、H、W）求和与平方和，输出`sum`和`square_sum`，供BNTrainingUpdate阶段使用。

- 计算公式（以4D输入NCHW为例，对N、H、W轴归约，保留C轴）：

  $$
  sum_i = \sum_{n=0}^{N-1} \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,i,h,w)}
  $$

  $$
  squareSum_i = \sum_{n=0}^{N-1} \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,i,h,w)}^2
  $$

  其中，i为C轴索引，sum和square_sum的shape与输入x的C轴维度相同。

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
      <td>x</td>
      <td>输入</td>
      <td><ul><li>进行批量归一化Reduce计算的输入张量，对应公式中的`x`。</li><li>shape支持4D（NCHW/NHWC）和5D（NCDHW）。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW</td>
    </tr>
    <tr>
      <td>sum</td>
      <td>输出</td>
      <td><ul><li>对x沿非C轴求和的结果，对应公式中的`sum`。</li><li>1D张量，shape与输入x的C轴维度相同。</li></ul></td>
      <td>FLOAT32</td>
      <td>NCHW/NHWC/NCDHW</td>
    </tr>
    <tr>
      <td>square_sum</td>
      <td>输出</td>
      <td><ul><li>对x沿非C轴求平方和的结果，对应公式中的`squareSum`。</li><li>1D张量，shape与输入x的C轴维度相同。</li></ul></td>
      <td>FLOAT32</td>
      <td>NCHW/NHWC/NCDHW</td>
    </tr>
  </tbody></table>

## 约束说明

- 仅支持训练场景。
- 输入x的数据格式仅支持NCHW、NHWC、NCDHW。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_batch_norm_reduce](examples/test_aclnn_batch_norm_reduce.cpp) | 通过[aclnnBatchNormReduce](docs/aclnnBatchNormReduce.md)接口方式调用BNTrainingReduce算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/bn_training_reduce_proto.h)构图方式调用BNTrainingReduce算子。         |
