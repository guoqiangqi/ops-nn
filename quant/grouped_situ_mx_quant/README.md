# GroupedSituMxQuant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>     |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：将**稀疏 SiTU 门控激活**（gate/up 拆分，`expert_tokens` 决定有效行数）与
  **MXFP8（e4m3fn，group_size=32）尾轴动态量化**融合为一个算子。输入 x 的最后一维为
  gate/up 两半拼接（2\*EPR），激活结果不落 GM，直接在寄存器/UB 中量化。
  仅 `sum(expert_tokens)`（钳位到总行数）之前的**有效行**被计算与写出，Host 侧不读取
  `expert_tokens` 值、无 D2H 同步。

- 计算公式（对第 r < validRows 行，gate = x[r, 0:EPR] 前半，up = x[r, EPR:2EPR] 后半）：

  1. 稀疏 SiTU 激活（fp32 寄存器内计算）：

     $$
     g' = \beta \times \tanh(gate / \beta) \times sigmoid(gate)
     $$

     $$
     u' = \alpha \times \tanh(up / \alpha)
     $$

     $$
     act = g' \times u'
     $$

     当 high_precision=false（默认）时，g'、u' 先按输入 dtype 做 round-to-input
     回写（与两小算子链 `npu_situ_and_mul_sparse` 落盘精度位一致）；为 true 时保留
     fp32 精度直至最终量化。

  2. MXFP8 量化（OCP 三遍式，对 act 的每 32 元素组 g）：

     $$
     shared\_exp_g = floor(log2(max_j(|act_{r,32g+j}|))) - emax \quad (emax = 8)
     $$

     $$
     mxscale_{r,g} = 2^{shared\_exp_g} \ (E8M0，Inf/NaN 组为 2^{128}，即字节 0xFF)
     $$

     $$
     y_{r,32g+j} = cast\_to\_fp8\_e4m3fn\_sat(act_{r,32g+j} / mxscale_{r,g})
     $$

- mxscale 布局：相邻两组 (2i, 2i+1) 的 E8M0 字节交错打包为
  `mxscale[..., i, 0] = scale_{2i}`、`mxscale[..., i, 1] = scale_{2i+1}`
  （即 shape `[..., ceil(ceil(EPR/32)/2), 2]` 的原始字节视图）。

## 参数说明

<table style="undefined;table-layout: fixed; width: 951px"><colgroup>
  <col style="width: 121px">
  <col style="width: 144px">
  <col style="width: 313px">
  <col style="width: 257px">
  <col style="width: 116px">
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
      <td>输入待处理的数据，公式中的x。最后一维为2*EPR（gate与up两半拼接，前半gate、后半up），仅前sum(expert_tokens)行（钳位到总行数）为有效行。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expert_tokens</td>
      <td>输入</td>
      <td>各expert的有效行数，公式中的expert_tokens。shape为[E]，决定有效行数（前sum(expert_tokens)行，钳位到总行数）。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>属性</td>
      <td>SiTU激活的beta参数，公式中的β。必须大于0。默认1.0。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>属性</td>
      <td>SiTU激活的alpha参数，公式中的α。必须大于0。默认1.0。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>high_precision</td>
      <td>属性</td>
      <td>表示是否保留fp32精度直至最终量化。false（默认）时，g'、u'先按输入dtype做round-to-input回写；true时保留fp32精度直至最终量化。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>量化后的输出，公式中的y。shape为x.shape除最后一维减半，即[..., EPR]。</td>
      <td>FLOAT8_E4M3FN</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mxscale</td>
      <td>输出</td>
      <td>MX量化的scale（E8M0格式），公式中的mxscale。相邻两组的E8M0字节交错打包，shape为[..., ceil(EPR/32)向上取偶, 2]。</td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- x 支持 1-8 维，最后一维为 2\*EPR（gate/up 拼接）；要求 **EPR 为 256 的倍数且不超过
  3072**（即 x 最后一维为 512 的倍数且 ≤ 6144）；不支持空 Tensor（aclnn 外层校验拒绝，
  错误码 161002；图模式路径经 tiling 兜底，空 tensor 为无行计算）。
- expert_tokens 为 INT64，shape [E]，仅使用其长度做 kernel 内标量累加。
- beta、alpha 必须 > 0。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_grouped_situ_mx_quant](./examples/arch35/test_aclnn_grouped_situ_mx_quant.cpp) | 通过[aclnnGroupedSituMxQuant](./docs/aclnnGroupedSituMxQuant.md)接口方式调用GroupedSituMxQuant算子。    |
| 图模式调用 | - | 通过[算子IR](./op_graph/grouped_situ_mx_quant_proto.h)构图方式调用GroupedSituMxQuant算子。 |
| torch直调 | [grouped_situ_mx_quant](./torch_extension/grouped_situ_mx_quant.py) | 通过torch.ops.cann_ops_nn.grouped_situ_mx_quant接口方式调用GroupedSituMxQuant算子。 |
