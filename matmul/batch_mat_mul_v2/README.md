# BatchMatMulV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                         |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    √     |
| <term>Atlas 训练系列产品</term>                              |    √     |

## 功能说明

算子功能：执行批量矩阵乘法操作，支持两个输入张量x1和x2的批量矩阵乘法，可选的偏置相加操作。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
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
      <td>x1</td>
      <td>输入</td>
      <td>第一个输入张量，形状为[...B, M, K]或[...B, K, M]（根据adj_x1属性）。</td>
      <td>FLOAT、FLOAT16、INT32、INT8、INT4、BF16、HIFLOAT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>第二个输入张量，形状为[...B, K, N]或[...B, N, K]（根据adj_x2属性）。</td>
      <td>FLOAT、FLOAT16、INT32、INT8、INT4、BF16、HIFLOAT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>输入（可选）</td>
      <td>偏置张量，形状为[N]或[M, N]，用于在矩阵乘法结果上相加。</td>
      <td>FLOAT、FLOAT16、INT32、BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset_w</td>
      <td>输入（可选）</td>
      <td>偏移权重张量，当前版本必须为空张量。</td>
      <td>INT8、INT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，形状为[...B, M, N]。</td>
      <td>FLOAT、FLOAT16、INT32、BF16、HIFLOAT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>adj_x1</td>
      <td>属性</td>
      <td>是否对x1进行转置，默认为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>adj_x2</td>
      <td>属性</td>
      <td>是否对x2进行转置，默认为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>offset_x</td>
      <td>属性</td>
      <td>偏移量，当前版本必须为0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- x1和x2的数据类型必须相同
- x1、x2和输出的数据类型必须相同
- x1和x2的维度必须至少为2
- x1的最后两个维度和x2的最后两个维度必须满足矩阵乘法条件
- 如果提供bias，其数据类型必须与输出数据类型相同

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_batch_mat_mul_v2](./examples/test_geir_batch_mat_mul_v2.cpp)   | 通过[算子IR](./op_graph/batch_mat_mul_v2_proto.h)构图方式调用batch_mat_mul_v2算子。 |