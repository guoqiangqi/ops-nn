# AddRowRanges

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

- 算子功能：对输入2D张量（矩阵）的指定行范围进行加权累加。给定K个行范围`[start[i], end[i])`和对应的标量权重`weight[i]`，将每个权重加到对应行范围内的所有元素上，未被任何范围覆盖的行保持原值。当多个范围覆盖同一行时，该行累加所有覆盖它的范围对应的权重（加权累加语义）。

- 计算公式：

$$
y = x.clone(); \quad \forall i \in [0, K): \ y[start[i]:end[i], :] \mathrel{+}= weight[i]
$$

即对于每个范围i，对满足`start[i] <= row < end[i]`的所有元素：`y[row, col] = y[row, col] + weight[i]`。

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
      <td>输入2D张量（矩阵），shape为(M, N)，M为行数，N为列数。</td>
      <td>FLOAT16、FLOAT、BF16、INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>start</td>
      <td>输入</td>
      <td>行范围起始索引，1D张量，shape为(K,)，K个范围。元素值满足0 &lt;= start[i]。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>end</td>
      <td>输入</td>
      <td>行范围结束索引（不包含），1D张量，shape为(K,)。元素值满足start[i] &lt;= end[i] &lt;= M。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>输入</td>
      <td>每个范围对应的标量权重，1D张量，shape为(K,)，与x同dtype。</td>
      <td>FLOAT16、FLOAT、BF16、INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，与x同shape同dtype。</td>
      <td>FLOAT16、FLOAT、BF16、INT32、INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- x必须为2D张量(M, N)。
- start、end、weight必须为1D张量且同shape(K,)。
- start、end必须同dtype（INT32或INT64）。
- x、weight、y必须同dtype。
- 索引约束：0 &lt;= start[i] &lt;= end[i] &lt;= M，否则报错。
- 空范围start[i] == end[i]时跳过该范围。
- K=0时输出y = x。
- 支持空张量（M=0或N=0）。
- 多个范围覆盖同一行时累加语义。
- NaN/Inf按IEEE 754规则传播。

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
