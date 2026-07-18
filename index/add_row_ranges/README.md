# AddRowRanges

## 贡献说明

| 贡献者      | 贡献算子 | 贡献时间   | 贡献内容     |
|----------|------|--------|----------|
| CANN-BOT SIMT | add_row_ranges | 2026/07/09 | 新增add_row_ranges算子 |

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

- 算子功能：对输入 2D 张量（矩阵）的指定行范围进行加权累加。给定 K 个行范围 `[start[i], end[i])` 和对应的标量权重 `weight[i]`，将每个权重加到对应行范围内的所有元素上，未被任何范围覆盖的行保持原值。当多个范围覆盖同一行时，该行累加所有覆盖它的范围对应的权重（加权累加语义）。

- 计算公式：

$$
y = x.clone(); \quad \forall i \in [0, K): \ y[start[i]:end[i], :] \mathrel{+}= weight[i]
$$

即对于每个范围 i，对满足 `start[i] <= row < end[i]` 的所有元素：`y[row, col] = y[row, col] + weight[i]`。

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
      <td>输入 2D 张量（矩阵），shape 为 (M, N)，M 为行数，N 为列数。</td>
      <td>FLOAT16、FLOAT、BF16、INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>start</td>
      <td>输入</td>
      <td>行范围起始索引，1D 张量，shape 为 (K,)，K 个范围。元素值满足 0 &lt;= start[i]。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>end</td>
      <td>输入</td>
      <td>行范围结束索引（不包含），1D 张量，shape 为 (K,)。元素值满足 start[i] &lt;= end[i] &lt;= M。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>输入</td>
      <td>每个范围对应的标量权重，1D 张量，shape 为 (K,)，与 x 同 dtype。</td>
      <td>FLOAT16、FLOAT、BF16、INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，与 x 同 shape 同 dtype。</td>
      <td>FLOAT16、FLOAT、BF16、INT32、INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- x 必须为 2D 张量 (M, N)。
- start、end、weight 必须为 1D 张量且同 shape (K,)。
- start、end 必须同 dtype（INT32 或 INT64）。
- x、weight、y 必须同 dtype。
- 索引约束：0 &lt;= start[i] &lt;= end[i] &lt;= M，否则报错。
- 空范围 start[i] == end[i] 时跳过该范围。
- K=0 时输出 y = x。
- 支持空张量（M=0 或 N=0）。
- 多个范围覆盖同一行时累加语义。
- NaN/Inf 按 IEEE 754 规则传播。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_add_row_ranges.cpp">test_geir_add_row_ranges</a></td>
    <td>参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>
