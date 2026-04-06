# ReverseSequence

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                          |    √  |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×    |
| <term>Atlas 训练系列产品</term>                              |    ×   |
|  <term>Kirin X90 处理器系列产品</term> | √ |
|  <term>Kirin 9030 处理器系列产品</term> | √ |

## 功能说明

算子功能：ReverseSequence 算子用于反转可变长度序列。该算子沿指定维度对输入张量进行反转操作，根据序列长度控制每个序列的反转范围。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <<col style="width: 100px">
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
      <td>输入张量。</td>
      <td>COMPLEX64、COMPLEX128、DOUBLE、FLOAT32、FLOAT16、INT16、INT32、INT64、INT8、UINT16、UINT32、UINT8、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seq_lengths</td>
      <td>输入</td>
      <td>序列长度，1D 张量，类型为 int32 或 int64。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>反转后的输出张量，形状与输入 x 相同。</td>
      <td>COMPLEX64、COMPLEX128、DOUBLE、FLOAT32、FLOAT16、INT16、INT32、INT64、INT8、UINT16、UINT32、UINT8、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seq_dim</td>
      <td>属性</td>
      <td>执行反转的维度。必须设置。</td>
      <td>Int</td>
      <td>-</td>
    </tr>
    <tr>
      <td>batch_dim</td>
      <td>属性</td>
      <td>批次维度，可选。默认为 "0"。</td>
      <td>Int</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- seq_dim != batch_dim
- seq_dim < rank, batch_dim < rank，其中 rank 是输入 x 的维度数
- x.shape[batch_dim] = seq_lengths.shape(0)
- seq_lengths 的值范围为 [0, x.shape[seq_dim]]

## 调用说明

| 调用方式方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_reverse_sequence](./examples/test_geir_reverse_sequence.cpp)   | 通过[算子IR](./op_graph/reverse_sequence_proto.h)构图方式调用ReverseSequence算子。 |
