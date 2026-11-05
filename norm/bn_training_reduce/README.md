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

下表的数据格式描述 GE/Kernel 通路。[aclnnBatchNormReduce](./docs/aclnnBatchNormReduce.md)
仅接受 NCHW 4维输入，两个输出为 ND 一维 `[C]`。NHWC、NCDHW 以及 NCHW 2/3维
属于 GE/Kernel 能力，不能作为 ACLNN 的合法输入。

## 参数说明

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
    <td>沿N、H、W轴归约得到的每通道元素和。</td>
    <td>FLOAT</td>
    <td>与x相同</td>
  </tr>
  <tr>
    <td>square_sum</td>
    <td>输出</td>
    <td>沿N、H、W轴归约得到的每通道平方和。</td>
    <td>FLOAT</td>
    <td>与x相同</td>
  </tr>
</tbody></table>

## 约束说明

- <term>Ascend 950PR&950DT系列产品</term>：
  - 支持NCHW 2~4维、NHWC 4维和NCDHW 5维，不支持NDC1HWC0；输出格式与x相同。
  - 图模式支持动态Shape（-1未知维）和动态Rank（-2未知秩）。
- sum和square_sum的逻辑shape均为一维[C]，长度等于x的C维，数据类型固定为FLOAT。
- FLOAT16和BFLOAT16输入按FLOAT精度执行平方与累加。
- 算子无属性，支持空Tensor；C>0 且任一归约轴为0时，两个输出均为长度C的精确全零向量；C=0时，两个输出均为 shape [0] 的空向量。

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
    <td>通过aclnnBatchNormReduce两段式接口调用BNTrainingReduce算子。</td>
  </tr>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_bn_training_reduce.cpp">test_geir_bn_training_reduce</a></td>
    <td>通过算子IR构图并调用BNTrainingReduce算子。</td>
  </tr>
</tbody></table>

样例的构建、运行及 GEIR 用例清单见[样例说明](./examples/README.md)。
PyTorch Eager 使用 `torch_npu.batch_norm_reduce(input, eps)`；`eps` 不参与原始和与平方和计算。
独立 CPU 参考在 `tests/assets/bn_training_reduce_golden.py` 中注册。
TorchAIR 转换器尚未实现；TensorFlow 插件为离线图映射，不代表提供在线 TensorFlow API。
