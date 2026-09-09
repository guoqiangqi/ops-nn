# ThnnFusedGruCell

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：对 GRU（Gated Recurrent Unit）的单个时间步执行门控融合计算，输入两路门控预激活（输入侧与隐层侧）、上一步隐状态及可选的两路 bias，一次计算产出新隐状态 hy 与反向计算复用的中间量 storage，适用于循环神经网络逐步推理或训练中的高频单步计算。
- 计算公式：门控预激活沿最后一维按门序 [r, z, n] 三等分为 gi_r、gi_z、gi_n 与 gh_r、gh_z、gh_n；两路 bias 同步三等分为 b1_r、b1_z、b1_n 与 b2_r、b2_z、b2_n，并沿 batch 维广播；hx 为上一步隐状态，B 为 batch 维大小，H 为隐藏维大小。

  $$
  rg = \frac{1}{1 + e^{-(gi_r + gh_r + b1_r + b2_r)}}
  $$

  $$
  zg = \frac{1}{1 + e^{-(gi_z + gh_z + b1_z + b2_z)}}
  $$

  $$
  ng = \tanh(gi_n + b1_n + rg \times (gh_n + b2_n))
  $$

  $$
  hy = ng + zg \times (hx - ng)
  $$

  $$
  storage = [rg \mid zg \mid ng \mid hx \mid (gh_n + b2_n)]
  $$

- 公式变量：hy 为新隐状态；storage 为反向复用中间量，五段 [rg、zg、ng、hx、gh_n+b2_n] 沿最后一维拼接，每段 H 列；input_bias 与 hidden_bias 缺省时等价于全零 bias。
- 精度说明：FLOAT16、BFLOAT16 输入在 float32 中间精度下完成 sigmoid、tanh 与乘加计算，计算结果舍回原数据类型；输出数据类型与输入一致。

## 参数说明

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
<tr>
<th>参数名</th>
<th>输入/输出/属性</th>
<th>描述</th>
<th>数据类型</th>
<th>数据格式</th>
</tr>
</thead>
<tbody>
<tr>
<td>input_gates</td>
<td>输入</td>
<td>输入侧门控预激活，对应公式中的 gi_r、gi_z、gi_n，shape 为 (B, 3H)。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>hidden_gates</td>
<td>输入</td>
<td>隐层侧门控预激活，对应公式中的 gh_r、gh_z、gh_n，shape 为 (B, 3H)。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>hx</td>
<td>输入</td>
<td>上一步隐状态，对应公式中的 hx，shape 为 (B, H)。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>input_bias</td>
<td>可选输入</td>
<td>输入侧 bias，对应公式中的 b1_r、b1_z、b1_n，shape 为 (3H,)；缺省时等价于全零 bias。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>hidden_bias</td>
<td>可选输入</td>
<td>隐层侧 bias，对应公式中的 b2_r、b2_z、b2_n，shape 为 (3H,)；缺省时等价于全零 bias。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>hy</td>
<td>输出</td>
<td>新隐状态，对应公式中的 hy，shape 为 (B, H)。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>storage</td>
<td>输出</td>
<td>反向复用中间量，对应公式中的 storage，shape 为 (B, 5H)。</td>
<td>BFLOAT16、FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
</tbody>
</table>

## 约束说明

- 输入与输出的数据类型必须一致，仅支持 BFLOAT16、FLOAT16、FLOAT；不支持跨数据类型组合，也不支持 DOUBLE、INT64 等其它数据类型。
- input_gates 与 hidden_gates 的 shape 必须相同且为 (B, 3H)，hx 的 shape 为 (B, H)，需满足 input_gates.shape[1] == 3 × hx.shape[1]；input_bias 与 hidden_bias 在位时元素个数必须为 3H 且两者相同。
- 输入与输出的数据格式仅支持 ND。
- B=0 或 H=0（numel 为 0 的空 Tensor）为合法输入，直接返回空输出。
- aclnn 接口中可选 bias 以空指针表达缺省，等价于全零 bias；输入与输出均支持非连续 Tensor（输入由接口层自动连续化，输出由接口层按声明的布局逐元素写回）。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn API | - | 通过 [aclnnThnnFusedGruCell](docs/aclnnThnnFusedGruCell.md) 接口调用，包含 aclnnThnnFusedGruCellGetWorkspaceSize 与 aclnnThnnFusedGruCell 两个接口的两段式调用。 |
| GE图模式 | - | 通过 [算子IR定义](op_graph/thnn_fused_gru_cell_proto.h) 构图调用。 |
