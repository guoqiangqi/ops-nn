# ScatterNdSub

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------|------------|----------|
| CANN-BOT SIMT | scatter_nd_sub | 2026/06/16 | 新增scatter_nd_sub算子 |

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |     √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>    |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                               |    ×     |
| <term>Atlas 训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：ScatterNdSub 根据 indices 指定的索引位置，将 updates 中的值从 var 中逐元素减去，并将结果写回 var（in-place）。

- 计算公式：

$$
\text{output}[\text{indices}[i]] = \text{var}[\text{indices}[i]] - \text{updates}[i]
$$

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
      <td>var</td>
      <td>输入</td>
      <td>待操作的参数张量。</td>
      <td>FLOAT16、FLOAT、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>索引张量，指定需要减去 updates 的位置。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>输入</td>
      <td>要减去的值，shape 与 indices 的前缀维度匹配。</td>
      <td>FLOAT16、FLOAT、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>更新后的参数张量，与输入 var 同 shape 同 dtype。</td>
      <td>FLOAT16、FLOAT、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>属性</td>
      <td>是否使用锁保护变量更新（NPU 上未实现锁机制），默认 false。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- var 的 rank 必须大于等于 indices 的最后一维。
- updates 的 shape 必须与 indices.shape[:-1] + var.shape[indices.shape[-1]:] 一致。
- indices 值不支持越界。
