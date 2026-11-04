# DynamicDualLevelMxQuant

## Product Support

| Product                                                      | Supported |
| :----------------------------------------------------------- | :-------: |
| <term>Ascend 950PR&950DT series products</term>               |     √     |
| <term>Atlas A3 series products</term>                        |     ×     |
| <term>Atlas A2 series products</term>                        |     ×     |
| <term>Atlas 200I/500 A2 inference products</term>            |     ×     |
| <term>Atlas inference series products</term>                 |     ×     |
| <term>Atlas training series products</term>                  |     ×     |

## Function Description

- Operator function: MX quantization with the destination data type of the FLOAT4 class. Only the trailing axis is quantized and all preceding axes are flattened. The input is divided into multiple data blocks by the given level0_block_size, and level-0 quantization is performed on each data block to output the quantization scale level0_scale. Then the level-0 quantization result is used as the new input and divided into multiple data blocks by the given level1_block_size, and level-1 quantization is performed on each data block to output the quantization scale level1_scale. The data type is converted according to round_mode to obtain the quantization result y.
  - Optional function: fuses the smooth scale operation. Before the input x is quantized, x=x\*smooth_scale (broadcast element-wise multiplication) is performed.

- Formulas:
  - The input x is grouped on the trailing axis by $k_0$ = level0_block_size values, and a group of $k_0$ values $\{\{x_i\}_{i=1}^{k_0}\}$ is dynamically quantized to $\{level0\_scale, \{temp_i\}_{i=1}^{k_0}\}$, $k_0$ = level0_block_size. Then temp is grouped on the trailing axis by $k_1$ = level1_block_size values, and a group of $k_1$ values $\{\{temp_i\}_{i=1}^{k_1}\}$ is dynamically quantized to $\{level1\_scale, \{y_i\}_{i=1}^{k_1}\}$, $k_1$ = level1_block_size.

  $$
  input\_max_i = max_i(abs(x_i))
  $$

  $$
  level0\_scale_i = input\_max_i / (FP4\_E2M1\_MAX)
  $$

  $$
  temp_i = cast\_to\_x\_type(x_i / level0\_scale_i), \space i\space from\space 1\space to\space level0\_block\_size
  $$

  - The calculation algorithm of level1_scale_i is specified by scale_alg:
    - When scale_alg is 0 (OCP Microscaling Formats (Mx) Specification):
      $$
      shared\_exp_i = floor(log_2(max_i(|temp_i|))) - emax
      $$
      $$
      level1\_scale_i = 2^{shared\_exp_i}
      $$
    - When scale_alg is 1 (CuBLAS ceil rounding algorithm):
      $$
      S_{fp32} = \frac{max_i(|temp_i|)}{Amax(DType)}
      $$
      where $Amax(DType)$ is the maximum value 6 of FLOAT4_E2M1. The unbiased exponent of $S_{fp32}$ is rounded up (the exponent is incremented by 1 when $S_{fp32}$ is a normal number with a non-zero mantissa, or a subnormal number with a mantissa greater than 0.5), and $level1\_scale_i = 2^{E_{int}}$.
    - When scale_alg is 2 (Dynamic Dtype Range algorithm):
      $$
      S_{fp32} = \frac{max_i(|temp_i|)}{Amax(DType)}
      $$
      where $Amax(DType)$ is the value of dst_type_max. When dst_type_max is 0, the maximum value 6 of FLOAT4_E2M1 is used. When dst_type_max is 0, 6, or 7, the exponent is rounded up by the BF16 high-mantissa-bit carry method; for other values, the exponent is incremented by 1 only when $S_{fp32}$ is a normal number with a non-zero mantissa. $level1\_scale_i = 2^{E_{int}}$.

  $$
  y_i = cast\_to\_FP4\_E2M1(temp_i/level1\_scale_i, round\_mode), \space i\space from\space 1\space to\space level1\_block\_size
  $$

  - The quantized $y_i$ values are placed at the positions of the corresponding $x_i$ values to form the output y. The level0_scale values of the groups on the trailing axis form the output level0_scale, and the level1_scale values of the groups on the trailing axis form the output level1_scale.

  - max_i represents the maximum value in the i-th group.

  - emax: the exponent of the maximum normal number of the corresponding data type.

      |   DataType    | emax |
      | :-----------: | :--: |
      |  FLOAT4_E2M1  |  2   |

## Parameters

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td><ul><li>Input tensor of the operator, corresponding to <em>x</em><sub>i</sub> in the formulas;</li><li>The shape supports 1 to 7 dimensions, and the last dimension must be an even number.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>smooth_scale</td>
      <td>Input (optional)</td>
      <td><ul><li>Input used for the smooth scale operation;</li><li>When the smooth scale operation is not fused, smooth_scale should be passed as nullptr;</li><li>When smooth_scale is not nullptr, its dtype must be consistent with x, and its shape is 1-dimensional with a length equal to the last dimension of x.</li></ul></td>
      <td>FLOAT16, BFLOAT16 (consistent with input x)</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>Attribute (optional)</td>
      <td><ul><li>Data conversion mode, corresponding to round_mode in the formulas;</li><li>Supports {"rint", "round", "floor"};</li><li>The default value is "rint".</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>level0_block_size</td>
      <td>Attribute (optional)</td>
      <td><ul><li>Block size of the first-level quantization, corresponding to level0_block_size in the formulas;</li><li>The input range is {512}.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>level1_block_size</td>
      <td>Attribute (optional)</td>
      <td><ul><li>Block size of the second-level quantization, corresponding to level1_block_size in the formulas;</li><li>The input range is {32}.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>Attribute (optional)</td>
      <td><ul><li>Calculation method of level1_scale;</li><li>Supports values 0, 1, and 2, which indicate the OCP Microscaling Formats (Mx) Specification, the CuBLAS ceil rounding algorithm, and the Dynamic Dtype Range algorithm, respectively;</li><li>The default value is 0.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dst_type_max</td>
      <td>Attribute (optional)</td>
      <td><ul><li>Maximum value of the destination data type, corresponding to Amax(DType) in the formulas;</li><li>Effective only when scale_alg is 2. Supports values 0.0 and 6.0-12.0. When the value is 0.0, the maximum value 6 of FLOAT4_E2M1 is used;</li><li>The default value is 0.0.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td><ul><li>Quantization result of input x, corresponding to <em>y</em><sub>i</sub> in the formulas;</li><li>The shape is consistent with input x.</li></ul></td>
      <td>FLOAT4_E2M1</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>level0_scale</td>
      <td>Output</td>
      <td><ul><li>Scale of the first-level quantization, corresponding to level0_scale in the formulas;</li><li>The value on the trailing axis is the value of the trailing axis of x divided by level0_block_size and rounded up.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>level1_scale</td>
      <td>Output</td>
      <td><ul><li>Scale of the second-level quantization, corresponding to level1_scale in the formulas;</li><li>The shape size is the dim of x plus 1;</li><li>The shape values on the last two axes are ((ceil(x.shape[-1] / level1_block_size) + 2 - 1) / 2, 2), with even padding and a pad fill value of 0.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## Constraints

- The shape constraints of x, level0_scale, and level1_scale are described as follows:
    - rank(level1_scale) = rank(x) + 1.
    - level0_scale.shape[-1] = ceil(x.shape[-1] / level0_block_size).
    - level1_scale.shape[-2] = (ceil(x.shape[-1] / level1_block_size) + 2 - 1) / 2.
    - level1_scale.shape[-1] = 2.
    - Other dimensions are consistent with input x.
- scale_alg constraints:
    - scale_alg supports values 0, 1, and 2.
    - dst_type_max is effective only when scale_alg is 2. When scale_alg is not 2, dst_type_max must be 0.0.
    - dst_type_max supports 0.0 or 6.0-12.0.

## Invocation

| Invocation Method | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_dynamic_dual_level_mx_quant](examples/arch35/test_aclnn_dynamic_dual_level_mx_quant.cpp) | Invoke the DynamicDualLevelMxQuant operator through the [aclnnDynamicDualLevelMxQuant](docs/aclnnDynamicDualLevelMxQuant.md) interface. |
| Graph mode | -  | Invoke the DynamicDualLevelMxQuant operator by constructing a graph with the [operator IR](op_graph/dynamic_dual_level_mx_quant_proto.h).         |
