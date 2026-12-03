# SigmoidCrossEntropyWithLogits

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <term>Atlas A3训练系列产品/Atlas A3推理系列产品</term>    |    √     |
| <term>Atlas A2训练系列产品/Atlas A2推理系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

> 说明：
> - Ascend 950PR/950DT 及 Ascend 960 系列产品由本仓 Ascend C 实现提供（对应 def.cpp 注册的 ascend950/ascend350/ascend960dt）；Atlas A3/A2、Atlas推理/训练系列产品由 canndev TBE 实现承接；Atlas 200I/500 A2 无对应二进制配置，不支持。

## 功能说明

- 算子功能：计算输入logits与标签target之间的Sigmoid Cross Entropy损失。

- 计算公式：

  $$
  \text{loss} = \max(\text{predict}, 0) - \text{predict} \times \text{target} + \log(1 + \exp(-|\text{predict}|))
  $$

  其中：

  - predict为输入的logits
  - target为标签值
  - loss为计算得到的损失值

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
      <td>predict</td>
      <td>输入</td>
      <td>预测值logits。</td>
      <td>fp16、bf16、fp32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>target</td>
      <td>输入</td>
      <td>标签值。</td>
      <td>fp16、bf16、fp32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>loss</td>
      <td>输出</td>
      <td>损失值。shape和输入predict一致。</td>
      <td>fp16、bf16、fp32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 数据类型与格式：predict、target、loss 的数据类型必须一致，仅支持 fp16、bf16、fp32；数据格式仅支持 ND。
- 形状与维数：predict、target、loss 三者的形状必须一致。
- 动态 Shape 与动态 Rank：算子注册支持动态 Shape 与动态 Rank（DynamicShapeSupportFlag 与 DynamicRankSupportFlag 均为 true）；输入为未知 Rank（-2）时，loss 同样推导为未知 Rank，具体化后仍须满足上述形状一致约束。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| ---------------- | --------------------------- | --------------------------------------------------- |
| GE图模式 | - | 通过[算子IR](op_graph/sigmoid_cross_entropy_with_logits_proto.h)构图方式调用SigmoidCrossEntropyWithLogits算子。 |
