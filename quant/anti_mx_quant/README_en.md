# AntiMxQuant

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    ×     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Operator function: Dequantizes the FLOAT4/FLOAT8 tensor obtained by quantization through `DynamicMxQuant` into the FLOAT16/BFLOAT16/FLOAT32 format.

- Dequantization formula:

  $$
  X_{dq} = X_q \times scale
  $$

  - Here, $scale$ is provided by the input mxscale. $X_q$ is the quantized FLOAT4/FLOAT8 tensor, and $X_{dq}$ is the dequantized FLOAT16/BFLOAT16/FLOAT32 tensor.
  - When mxscale is FLOAT8_E8M0 (OCP MX, block size 32), $scale = 2^{sf - bias}$, where $sf$ is the scale byte and $bias=127$.
  - When mxscale is FLOAT8_E4M3FN (NVFP4, block size 16), $scale$ is the floating-point value encoded by the E4M3FN byte. This format is only supported with FLOAT4_E2M1 input.

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Data to be dequantized. It is the FLOAT4/FLOAT8 tensor obtained through DynamicMxQuant quantization.</td>
      <td>FLOAT4_E2M1, FLOAT4_E1M2, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mxscale</td>
      <td>Input</td>
      <td>Quantization scale obtained through DynamicMxQuant computation.</td>
      <td>FLOAT8_E8M0, FLOAT8_E4M3FN (FLOAT4_E2M1 input only)</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>Attribute</td>
      <td>Specifies the dequantization axis. Only the tail axis (-1 or rank(x)-1) is supported.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>Attribute</td>
      <td>Specifies the type of the output y after dequantization.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Corresponding result of the input x after dequantization. Its shape is consistent with x.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- The shape constraints of x and mxscale are described as follows:
  - If the data type of the input x is float4_e2m1 or float4_e1m2, x.shape[-1] must be an even number.
  - Only the tail axis is supported for axis: axis = -1 or the equivalent axis = rank(x) - 1. If any other axis is passed, Host-side tiling returns a failure.
  - mxscale.shape[rank(x) - 1] = (ceil(x.shape[-1] / 32) + 2 - 1) / 2.
  - mxscale.shape[-1] = 2.
  - rank(mxscale) = rank(x) + 1.
  - The other dimensions are consistent with the input x.
  - axis only supports the tail axis (-1 or rank(x)-1); other values are rejected by tiling.
  - Dynamic dimensions (-1/-2) are not part of the supported contract: -2 only denotes UnknownRank, and -1 is forwarded and validated by tiling. Static shapes are required.
  - Empty tensor: x, y, and mxscale must be empty together; the kernel returns immediately for empty input without CopyIn/Compute/CopyOut.

### Input combinations (x and mxscale)

| Case | x dtype | mxscale dtype | blocksize |
| ---- | ------- | ------------- | --------- |
| MXFP8 E4M3 | FLOAT8_E4M3FN | FLOAT8_E8M0 | 32 / 64 |
| MXFP8 E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | 32 / 64 |
| MXFP4 E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | 32 |
| MXFP4 E1M2 | FLOAT4_E1M2 | FLOAT8_E8M0 | 32 |
| NVFP4 | FLOAT4_E2M1 | FLOAT8_E4M3FN | 16 |

FLOAT8_E4M3FN scale is only valid with FLOAT4_E2M1 x; other combinations return 161002.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_anti_mx_quant](./examples/arch35/test_aclnn_anti_mx_quant.cpp) | Calls the AntiMxQuant operator through the [aclnnAntiMxQuant](./docs/aclnnAntiMxQuant_en.md) interface. |
| aclnn V2 invocation | [test_aclnn_anti_mx_quant_v2](./examples/arch35/test_aclnn_anti_mx_quant_v2.cpp) | Calls [aclnnAntiMxQuantV2](./docs/aclnnAntiMxQuantV2_en.md) with an explicit blocksize (FP8 32/64, NVFP4 16). |
| torch API | [test_torch_anti_mx_quant](./examples/arch35/test_torch_anti_mx_quant.py) | Calls the AntiMxQuant operator through [anti_mx_quant](./docs/torchapi_anti_mx_quant_en.md) (`cann_ops_nn.anti_mx_quant`). |
