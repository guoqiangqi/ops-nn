# ActsULQ

English | [简体中文](./README.md)


## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                       |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term>     |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    √     |
| <term>Atlas inference products</term>                              |    ×     |
| <term>Atlas training products</term>                              |    √     |

## Function

- Operator function: ActsULQ (Activations Universal Linear Quantization) implements uniform linear quantization simulation (Fake Quantization) for quantization-aware training (QAT) scenarios. The operator simulates the forward pass of the INT8 quantization process and outputs the quantized approximate values and quantization loss information, so that the model learns to adapt to quantization errors during training.

- Formula:

  **1. Compute the quantization range**

  $$
  ori\_clip\_min = \begin{cases} 0 & \text{if } fixedMin \\ \min(clampMin, 0) & \text{otherwise} \end{cases}
  $$

  $$
  ori\_clip\_max = \max(clampMax, 255 \times 1.192092896 \times 10^{-7})
  $$

  **2. Compute scale and offset**

  $$
  scale = \frac{ori\_clip\_max - ori\_clip\_min}{255}
  $$

  $$
  offset = round\left(\frac{ori\_clip\_min}{scale}\right)
  $$

  **3. Compute the clip boundaries of fake quant**

  $$
  clip\_min = scale \times offset
  $$

  $$
  clip\_max = scale \times (offset + 255)
  $$

  **4. Clamp x**

  $$
  clamped\_x = \min(\max(x, clip\_min), clip\_max)
  $$

  **5. Generate the mask**

  $$
  clampMinMask = \begin{cases} 1.0 & \text{if } x \geq clip\_min \\ 0.0 & \text{otherwise} \end{cases}
  $$

  $$
  clampMaxMask = \begin{cases} 1.0 & \text{if } x \leq clip\_max \\ 0.0 & \text{otherwise} \end{cases}
  $$

  **6. Quantize**

  $$
  raw\_x = \frac{clamped\_x}{scale}
  $$

  $$
  round\_x = round(raw\_x)
  $$

  **7. Compute clamped_loss**

  $$
  clamped\_loss = \frac{round\_x - raw\_x}{255}
  $$

  **8. Compute loss_m**

  $$
  raw\_m = \frac{ori\_clip\_min}{scale}
  $$

  $$
  round\_m = round(raw\_m)
  $$

  $$
  loss\_m = \frac{round\_m - raw\_m}{255}
  $$

  **9. Select the loss according to the mask**

  $$
  xClampedLoss = \begin{cases} clamped\_loss & \text{if } clampMinMask = 1.0 \\ loss\_m & \text{otherwise} \end{cases}
  $$

  $$
  xClampedLoss = \begin{cases} xClampedLoss & \text{if } clampMaxMask = 1.0 \\ loss\_m & \text{otherwise} \end{cases}
  $$

  **10. Compute y**

  $$
  y = round\_x \times scale
  $$

## Parameters

| Parameter name | Input/Output/Attribute | Description | Data type | Data format |
|--------|---------------|------|----------|----------|
| x | Input | Denotes the input data tensor, corresponding to x in the formula; empty tensors are supported; the shape supports 0 to 8 dimensions; non-contiguous input tensors are automatically converted to contiguous tensors by the framework before computation. | FLOAT, FLOAT16 | ND |
| clamp_min | Input | Denotes the quantization lower-bound tensor, corresponding to clampMin in the formula; the data type must be consistent with x; the number of elements must be 1 (scalar); non-contiguous input tensors are automatically converted to contiguous tensors by the framework before computation. | FLOAT, FLOAT16 | ND |
| clamp_max | Input | Denotes the quantization upper-bound tensor, corresponding to clampMax in the formula; the data type must be consistent with x; the number of elements must be 1 (scalar); non-contiguous input tensors are automatically converted to contiguous tensors by the framework before computation. | FLOAT, FLOAT16 | ND |
| y | Output | Quantized output tensor, corresponding to y in the formula; empty tensors are supported; the data type must be consistent with x; the shape is consistent with x; non-contiguous output tensors are automatically converted to contiguous tensors by the framework before computation. | FLOAT, FLOAT16 | ND |
| clamp_min_mask | Output | Lower-bound mask tensor, with the value 1.0 (x >= clip_min) or 0.0; the shape must be consistent with y; the data type is the data type of x or BOOL (BOOL values are 1 (true) or 0 (false)); non-contiguous output tensors are automatically converted to contiguous tensors by the framework before computation. | FLOAT, FLOAT16, BOOL | ND |
| clamp_max_mask | Output | Upper-bound mask tensor, with the value 1.0 (x <= clip_max) or 0.0; the shape must be consistent with y; the data type is the data type of x or BOOL (BOOL values are 1 (true) or 0 (false)); non-contiguous output tensors are automatically converted to contiguous tensors by the framework before computation. | FLOAT, FLOAT16, BOOL | ND |
| x_clamped_loss | Output | Quantization loss tensor, corresponding to xClampedLoss in the formula; the shape must be consistent with y; non-contiguous output tensors are automatically converted to contiguous tensors by the framework before computation. | FLOAT, FLOAT16 | ND |
| fixed_min | Optional attribute | Whether to fix the lower bound to 0; when true, ori_clip_min=0, and when false, ori_clip_min=min(clampMin, 0); the default value is false. | BOOL | - |
| num_bits | Optional attribute | Quantization bit width; currently only 8 is supported; the default value is 8. | INT | - |

## Constraints

- The data types of x, clamp_min, and clamp_max must be consistent; only FLOAT and FLOAT16 are supported.
- The number of elements of clamp_min and clamp_max must be 1 (scalar; single-element shapes of any rank, such as (), (1,), and (1,1), are valid); the shape of x supports 0 to 8 dimensions.
- The data types of y and x_clamped_loss must be the same as that of x; the data type of clamp_min_mask and clamp_max_mask is the data type of x or BOOL, and the two masks share the same data type.
- x supports dynamic shape (-1) and dynamic rank (-2) inputs; the shapes of clamp_min and clamp_max may carry dynamic shape markers (-1/-2), which are accepted at graph construction and must satisfy the element-count-of-1 requirement after concretization.
- Inputs support ±Inf/NaN, which propagate element-wise per IEEE 754 semantics, without saturation clamping.
- The round operations in the formula (offset, round_x, and round_m) all use round-half-to-even rounding; that is, an exact half value (such as 0.5 or 1.5) is rounded to the nearest even number.
- FLOAT16 inputs are internally promoted to FLOAT32 for computation, and the result is rounded back to FLOAT16 in a single round-half-to-even step.

## Rejection Conditions and Error Codes

Invalid inputs are rejected at the graph compilation stage (shape/dtype inference or tiling validation), and graph execution does not start:

| Rejection condition | Rejection stage | Error code |
|---------------------|-----------------|------------|
| A required input or output is missing | Graph compilation parameter check | E80001 |
| The number of dimensions of x is greater than 8 | Graph compilation shape check/tiling validation | E80012/OPTILING_FAILURE |
| The number of elements of clamp_min/clamp_max is not 1 (after concretization) | Shape inference/tiling validation | OPTILING_FAILURE |
| The data types of x, clamp_min, and clamp_max are inconsistent | Dtype inference/tiling validation | OPTILING_FAILURE |
| num_bits is not 8 | Tiling validation | OPTILING_FAILURE |
| Any output shape is inconsistent with that of x | Tiling validation | OPTILING_FAILURE |

- E80001/E80012 are framework compilation-chain error codes, and OPTILING_FAILURE is the runtime manifestation of a tiling validation rejection.
- Each rejection branch outputs a diagnostic log prefixed with the operator name (including the invalid parameter and its actual value). This operator does not define named error codes, and the error semantics are subject to log messages.

## Invocation Description

| Invocation method | Sample code | Description |
|----------|----------|------|
| Graph mode | [test_geir_acts_ulq](./examples/test_geir_acts_ulq.cpp) | Calls the ActsULQ operator by building a graph through [operator IR](./op_graph/acts_ulq_proto.h). |
