# DynamicGRUV2HiddenV2

## Product Support

| Product | Supported |
| --- | :---: |
| <term>Ascend 950PR&950DT series</term> | × |
| <term>Atlas A3 series</term> | √ |
| <term>Atlas A2 series</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference series</term> | × |
| <term>Atlas training series</term> | × |

## Description

- Operator purpose: computes the **hidden half** of DynamicGRUV2. The caller has already pre-computed the input-side
  gates `x_weight_input = x·W_ih + b_ih` (one slice per time step). This operator recurses along the time dimension and
  only computes the hidden contribution `W_hn·h_{t-1} + b_hn`, the three gates, and the new hidden state.
  Unlike the closed-source legacy operator, this is an open AscendC implementation that adds **FLOAT32** support
  (hidden weight / bias / initial state / outputs are all FP32), while keeping the FLOAT16 hidden path
  (when `weight_hidden` is FLOAT16, bias / initial state / outputs are FLOAT16 as well).
- Formulae: the last dimension of `x_weight_input` is split into three gates according to `gate_order`.
  For `gate_order="zrh"` the order is `[z, r, n]`; for `gate_order="rzh"` it is `[r, z, n]`.
  `weight_hidden` and `bias_hidden` use the same order. Let `h` be the previous hidden state:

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

- Variables: `hn` is the hidden new gate (bias included) and is written to `hidden_new`; `xw_*` are the gate slices of
  `x_weight_input`.
- Precision: FLOAT16 inputs are computed in FLOAT32 intermediate precision and rounded back to FLOAT16;
  FLOAT32 inputs run the whole pipeline in FP32.

## Parameters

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
<th>Name</th>
<th>Input/Output/Attr</th>
<th>Description</th>
<th>Data Type</th>
<th>Format</th>
</tr>
</thead>
<tbody>
<tr>
<td>x_weight_input</td>
<td>Input</td>
<td>Input-side gate pre-activations, shape (T, B, 3H); corresponds to xw_z, xw_r, xw_n.</td>
<td>FLOAT32</td>
<td>ND</td>
</tr>
<tr>
<td>weight_hidden</td>
<td>Input</td>
<td>Hidden weight matrix in K×N layout, shape (H, 3H); corresponds to W_hn,z, W_hn,r, W_hn,n.</td>
<td>FLOAT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>bias_hidden</td>
<td>Optional input</td>
<td>Hidden bias, shape (3H,); absent means all zeros.</td>
<td>FLOAT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>seq_length</td>
<td>Optional input</td>
<td>Variable sequences: an INT32 length table of shape (B,), where sequence b is frozen for t ≥ len[b]; or a FLOAT16 element-wise mask of shape (T, B, H).</td>
<td>INT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>init_h</td>
<td>Optional input</td>
<td>Initial hidden state, shape (1, B, H) or (B, H); absent means all zeros.</td>
<td>FLOAT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>y</td>
<td>Output</td>
<td>Hidden state of every time step, shape (T, B, H).</td>
<td>FLOAT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>output_h</td>
<td>Output</td>
<td>Identical to y, shape (T, B, H).</td>
<td>FLOAT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>update</td>
<td>Output</td>
<td>Update gate activations, shape (T, B, H); not written when is_training is false.</td>
<td>FLOAT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>reset</td>
<td>Output</td>
<td>Reset gate activations, shape (T, B, H); not written when is_training is false.</td>
<td>FLOAT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>new</td>
<td>Output</td>
<td>Candidate hidden state, shape (T, B, H); not written when is_training is false.</td>
<td>FLOAT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>hidden_new</td>
<td>Output</td>
<td>Hidden new gate (bias included), shape (T, B, H); not written when is_training is false.</td>
<td>FLOAT32, FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>direction</td>
<td>Attribute</td>
<td>"UNIDIRECTIONAL" (default, forward) or "REDIRECTIONAL" (reverse, writes back to the original time slot).
Bidirectional must be split into two calls by the caller.</td>
<td>STRING</td>
<td>-</td>
</tr>
<tr>
<td>cell_depth</td>
<td>Attribute</td>
<td>Must be 1.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>keep_prob</td>
<td>Attribute</td>
<td>Must be 1.0.</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>cell_clip</td>
<td>Attribute</td>
<td>Must be -1.0.</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>num_proj</td>
<td>Attribute</td>
<td>Must be 0.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>time_major</td>
<td>Attribute</td>
<td>Must be true (time is the first dimension of inputs/outputs).</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>activation</td>
<td>Attribute</td>
<td>Only "tanh".</td>
<td>STRING</td>
<td>-</td>
</tr>
<tr>
<td>gate_order</td>
<td>Attribute</td>
<td>Gate order, "zrh" (default) or "rzh".</td>
<td>STRING</td>
<td>-</td>
</tr>
<tr>
<td>reset_after</td>
<td>Attribute</td>
<td>Must be true (the reset gate is applied after the matmul).</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>is_training</td>
<td>Attribute</td>
<td>Training mode, default true. When false, the four gate outputs are not written.</td>
<td>BOOL</td>
<td>-</td>
</tr>
</tbody>
</table>

## Constraints

- The last dimension of `x_weight_input` must be `3*H`, and `weight_hidden` must be `[H, 3H]`.
- `x_weight_input` is always `FLOAT32`. When `weight_hidden` is `FLOAT32`, bias / init_h / outputs are
  `FLOAT32`; when it is `FLOAT16`, they are `FLOAT16`. `seq_length` accepts either an `INT32` length table or a
  `FLOAT16` element-wise mask whose shape matches the outputs. The seq_length form is independent of the
  compute dtype; the op def declares 4 combinations: FLOAT32/FLOAT16 compute × INT32 table/FLOAT16 mask.
- `T`, `B` and `H` must be positive. `direction=BIDIRECTIONAL` is not supported; call `UNIDIRECTIONAL` and
  `REDIRECTIONAL` separately.

## Usage

| API | Sample | Notes |
| --- | --- | --- |
| aclnn | [test_aclnn_dynamic_gru_v2_hidden_v2](examples/test_aclnn_dynamic_gru_v2_hidden_v2.cpp) | Invokes [aclnnDynamicGRUV2HiddenV2](docs/aclnnDynamicGRUV2HiddenV2.md). |

## Known Limitations

- BFLOAT16 is not supported.
- `direction=BIDIRECTIONAL` is not supported; split it into `UNIDIRECTIONAL` + `REDIRECTIONAL` calls.
- `time_major` is fixed to true; `cell_depth`, `keep_prob`, `cell_clip`, `num_proj`, `activation` and `reset_after`
  only accept their fixed legal values.
