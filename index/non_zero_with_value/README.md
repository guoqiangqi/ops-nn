# NonZeroWithValue

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    ×     |
| <term>Atlas 推理系列产品</term>                              |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

> 说明：本算子仅在 arch35（<term>Ascend 950</term>）交付。<term>Atlas A2</term> 等既有产品由既有 TIK 实现负责。

## 功能说明

算子功能：找出 2D 输入 `x` 的非零元素，静态 max-size 一次返回三个输出：非零元素的值 `value`、非零元素坐标 `index`（坐标主序 [2, numel]，前半段行号 / 后半段列号）、非零元素个数 `count`。有效长度统一由 `count` 给出。

非零判定遵循 IEEE 语义：nan / ±inf 计非零，-0.0 视为零；遍历行主序，结果确定性稳定。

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
      <td>待计算的目标张量，严格 2D，Device 侧的 aclTensor。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>输出</td>
      <td>非零元素的值，静态 max-size，shape=[row*col]。</td>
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
      <td>标识 index 排布，仅支持 true（坐标主序）；false 不支持。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>属性</td>
      <td>控制 index 输出 dtype，仅支持 int32（默认 DT_INT32=3）。</td>
      <td>TYPE</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 仅支持 <term>Ascend 950</term>（arch35）、float32、严格 2D、`transpose=true`、`dtype=int32`。
- 输出为静态 max-size，有效长度由 `count` 给出。
- 确定性计算：确定性实现。

## 调用说明

| 调用方式 | 说明 |
|----------|------|
| GE 图模式 | 通过 GE/IR 构图调用 NonZeroWithValue（`REG_OP(NonZeroWithValue)`，见 `op_graph/non_zero_with_value_proto.h`）。 |
| TensorFlow | 通过 `framework/non_zero_with_value_tf_plugin.cpp` 映射调用。 |
