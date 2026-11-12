# BNTrainingReduce

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：保留输入的C轴并归约其余所有轴，输出每个通道的元素和与平方和。<term>Ascend 950PR&950DT系列产品</term>支持
  NCHW 2~4维、NHWC 4维和NCDHW 5维。
- 计算公式：

  $$
  sum_c = \sum_{n,h,w}x_{n,c,h,w}
  $$

  $$
  square\_sum_c = \sum_{n,h,w}x_{n,c,h,w}^{2}
  $$

上述公式以4维NCHW为例；其他支持的Rank和数据格式均保留C轴并归约其余所有轴，NCDHW场景还包括D轴。

## 参数说明

下表描述<term>Ascend 950PR&950DT系列产品</term>的图模式接口。ACLNN接口的格式与维数约束见下方通路表。

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 520px">
<col style="width: 300px">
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
    <td>x</td>
    <td>输入</td>
    <td>待统计的训练激活。</td>
    <td>FLOAT16、BFLOAT16、FLOAT</td>
    <td>NCHW、NHWC、NCDHW</td>
  </tr>
  <tr>
    <td>sum</td>
    <td>输出</td>
    <td>沿C轴以外的所有轴归约得到的每通道元素和，逻辑shape为[C]。</td>
    <td>FLOAT</td>
    <td>与x相同</td>
  </tr>
  <tr>
    <td>square_sum</td>
    <td>输出</td>
    <td>沿C轴以外的所有轴归约得到的每通道平方和，逻辑shape为[C]。</td>
    <td>FLOAT</td>
    <td>与x相同</td>
  </tr>
</tbody></table>

## 约束说明

<term>Ascend 950PR&950DT系列产品</term>按调用通路支持以下范围：

| 调用通路 | x的数据格式与维数 | C轴索引（从0开始） | sum和square_sum |
| :--- | :--- | :--- | :--- |
| 图模式 | NCHW，2~4维 | 1 | FLOAT、一维[C]，图描述符格式与x相同 |
| 图模式 | NHWC，4维 | 3 | 同上 |
| 图模式 | NCDHW，5维 | 1 | 同上 |
| aclnnBatchNormReduce | NCHW，4维 | 1 | FLOAT、一维[C]、ND格式 |

- <term>Ascend 950PR&950DT系列产品</term>：
  - 图模式不支持NDHWC、NDC1HWC0；图模式的格式范围不扩展ACLNN接口的入参范围。
  - 图模式支持动态Shape（-1未知维）和动态Rank（-2未知秩）。
- sum和square_sum的逻辑shape均为一维[C]，长度等于x的C维，数据类型固定为FLOAT。
- FLOAT16和BFLOAT16输入按FLOAT精度执行平方与累加。
- 算子无属性，支持空Tensor；C=0时输出为空Tensor，C>0且归约集合为空时输出为shape [C]的全零Tensor。
- ACLNN支持非连续输入和输出；结果写入调用方提供的一维输出视图，保持其shape、stride和storage offset。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="./examples/test_aclnn_batch_norm_reduce.cpp">test_aclnn_batch_norm_reduce</a></td>
    <td>通过<a href="./docs/aclnnBatchNormReduce.md">aclnnBatchNormReduce</a>两段式接口调用，产品支持范围和参数约束以该API文档为准。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_bn_training_reduce.cpp">test_geir_bn_training_reduce</a></td>
    <td>通过<a href="./op_graph/bn_training_reduce_proto.h">BNTrainingReduce算子IR</a>构图并调用。</td>
  </tr>
</tbody></table>
