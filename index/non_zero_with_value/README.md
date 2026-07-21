# NonZeroWithValue

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                              |    √     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

> 说明：<term>Ascend 950</term>由本arch35交付；<term>Atlas A2</term>/<term>Atlas A3</term>/<term>Atlas 推理系列产品</term>由既有TIK实现负责。

## 功能说明

算子功能：找出2D输入`x`的非零元素，静态max-size一次返回三个输出：非零元素的值`value`、非零元素坐标`index`（坐标主序[2, numel]，前半段行号/后半段列号）、非零元素个数`count`。有效长度统一由`count`给出。

非零判定遵循IEEE语义：nan/±inf计非零，-0.0视为零；遍历行主序，结果确定性稳定。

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
      <td>待计算的目标张量，严格2D，Device侧的aclTensor。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>输出</td>
      <td>非零元素的值，静态max-size，shape=[row*col]。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>index</td>
      <td>输出</td>
      <td>非零元素坐标，坐标主序展平，shape=[2*row*col]。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>count</td>
      <td>输出</td>
      <td>非零元素个数，shape=[1]。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>transpose</td>
      <td>属性</td>
      <td>标识index排布，仅支持true（坐标主序）；false不支持。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>属性</td>
      <td>控制index输出dtype，仅支持int32（默认DT_INT32=3）。</td>
      <td>TYPE</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 仅支持<term>Ascend 950</term>（arch35）、float32、严格2D、`transpose=true`、`dtype=int32`。
- 输出为静态max-size，有效长度由`count`给出。
- 确定性计算：确定性实现。

## 调用说明

| 调用方式 | 说明 |
|----------|------|
| GE图模式 | 通过GE/IR构图调用NonZeroWithValue（`REG_OP(NonZeroWithValue)`，见 `op_graph/non_zero_with_value_proto.h`）。 |
