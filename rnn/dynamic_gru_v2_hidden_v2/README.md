# DynamicGRUV2HiddenV2

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：实现 DynamicGRUV2 的**隐层半段**计算。调用方已预先算好「输入侧门控」`x_weight_input = x·W_ih + b_ih`（每个时间步一份），
  本算子沿时间维串行递推，只计算隐层贡献 `W_hn·h_{t-1} + b_hn`、三个门控与新的隐状态。
  相对内置 legacy 版本，本算子为开源 AscendC 实现，并补齐 **FLOAT32**（隐层权重/偏置/初值/输出全程 FP32）；
  同时保留 FLOAT16 隐层通路（`weight_hidden` 为 FLOAT16 时，bias/init/输出同为 FLOAT16）。
- 计算公式：`x_weight_input` 的最后一维按 `gate_order` 三等分为三门。`gate_order="zrh"` 时依次为 `[z, r, n]`，
  `gate_order="rzh"` 时依次为 `[r, z, n]`；`weight_hidden` 与 `bias_hidden` 使用同一门序。设 `h` 为上一步隐状态：

  $$
  zg = \frac{1}{1 + e^{-(xw_z + W_{hn,z} h + b_z)}}
  $$

  $$
  rg = \frac{1}{1 + e^{-(xw_r + W_{hn,r} h + b_r)}}
  $$

  $$
  hn = W_{hn,n} h + b_n
  $$

  $$
  ng = \tanh(xw_n + rg \times hn)
  $$

  $$
  h_t = ng + zg \times (h - ng)
  $$

- 公式变量：`hn` 为「隐层新门」（含 bias），对应输出 `hidden_new`；`xw_*` 取自 `x_weight_input` 的对应门段。
- 精度说明：FLOAT16 输入在 FLOAT32 中间精度下计算后舍回 FLOAT16；FLOAT32 输入全程 FP32 计算。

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
<td>x_weight_input</td>
<td>输入</td>
<td>输入侧门控预激活，shape为(T, B, 3H)，对应公式中的xw_z、xw_r、xw_n。</td>
<td>FLOAT32</td>
<td>ND</td>
</tr>
<tr>
<td>weight_hidden</td>
<td>输入</td>
<td>隐层权重矩阵（K×N 布局），shape为(H, 3H)，对应公式中的W_hn,z、W_hn,r、W_hn,n。</td>
<td>FLOAT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>bias_hidden</td>
<td>可选输入</td>
<td>隐层偏置，shape为(3H,)，对应公式中的b_z、b_r、b_n；缺省时等价于全零。</td>
<td>FLOAT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>seq_length</td>
<td>可选输入</td>
<td>变长序列：INT32 长度表 shape (B,)，第 b 条序列在 t ≥ len[b] 时冻结；或 FLOAT16 逐元素掩码 shape (T,B,H)。</td>
<td>INT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>init_h</td>
<td>可选输入</td>
<td>初始隐状态，shape为(1, B, H)或(B, H)；缺省时等价于全零。</td>
<td>FLOAT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>y</td>
<td>输出</td>
<td>每个时间步的隐状态，shape为(T, B, H)。</td>
<td>FLOAT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>output_h</td>
<td>输出</td>
<td>每个时间步的隐状态（与y相同），shape为(T, B, H)。</td>
<td>FLOAT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>update</td>
<td>输出</td>
<td>更新门激活值，shape为(T, B, H)；is_training为false时不写入。</td>
<td>FLOAT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>reset</td>
<td>输出</td>
<td>重置门激活值，shape为(T, B, H)；is_training为false时不写入。</td>
<td>FLOAT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>new</td>
<td>输出</td>
<td>候选隐状态，shape为(T, B, H)；is_training为false时不写入。</td>
<td>FLOAT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>hidden_new</td>
<td>输出</td>
<td>隐层新门（含bias），shape为(T, B, H)；is_training为false时不写入。</td>
<td>FLOAT32、FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>direction</td>
<td>属性</td>
<td>方向。"UNIDIRECTIONAL"（默认，正序）或"REDIRECTIONAL"（逆序，写回原时间槽）。双向场景由调用方拆成两次调用。</td>
<td>STRING</td>
<td>-</td>
</tr>
<tr>
<td>cell_depth</td>
<td>属性</td>
<td>必须为1。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>keep_prob</td>
<td>属性</td>
<td>必须为1.0。</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>cell_clip</td>
<td>属性</td>
<td>必须为-1.0。</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>num_proj</td>
<td>属性</td>
<td>必须为0。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>time_major</td>
<td>属性</td>
<td>必须为true（输入/输出均以时间维为第0维）。</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>activation</td>
<td>属性</td>
<td>仅支持"tanh"。</td>
<td>STRING</td>
<td>-</td>
</tr>
<tr>
<td>gate_order</td>
<td>属性</td>
<td>门序。"zrh"（默认）或"rzh"。</td>
<td>STRING</td>
<td>-</td>
</tr>
<tr>
<td>reset_after</td>
<td>属性</td>
<td>必须为true（重置门在矩阵乘之后作用）。</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>is_training</td>
<td>属性</td>
<td>训练模式，默认true。为false时四个门控输出不写入。</td>
<td>BOOL</td>
<td>-</td>
</tr>
</tbody>
</table>

## 约束说明

- `x_weight_input` 的最后一维必须为 `3*H`，`weight_hidden` 必须为 `[H, 3H]`。
- `x_weight_input` 恒为 `FLOAT32`；`weight_hidden` 为 `FLOAT32` 时 bias/init/输出同为 `FLOAT32`，为 `FLOAT16` 时同为 `FLOAT16`。
- `seq_length` 支持 `INT32` 长度表与 `FLOAT16` 逐元素掩码（mask，shape 与输出一致），且与计算 dtype 相互独立。
- op def 共声明 4 种实例组合：FLOAT32/FLOAT16 计算 × INT32 长度表/FLOAT16 掩码。
- `T`、`B`、`H` 必须为正；`direction=BIDIRECTIONAL` 不支持，需拆成 `UNIDIRECTIONAL` + `REDIRECTIONAL` 两次调用。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn接口 | [test_aclnn_dynamic_gru_v2_hidden_v2](examples/test_aclnn_dynamic_gru_v2_hidden_v2.cpp) | 通过[aclnnDynamicGRUV2HiddenV2](docs/aclnnDynamicGRUV2HiddenV2.md)接口方式调用。 |

## 已知限制

- 不支持 BFLOAT16。
- `direction=BIDIRECTIONAL` 不支持，需拆成 `UNIDIRECTIONAL` + `REDIRECTIONAL` 两次调用。
- `time_major` 固定为 true；`cell_depth`、`keep_prob`、`cell_clip`、`num_proj`、`activation`、`reset_after` 仅接受固定合法值。
