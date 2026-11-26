# MatmulToWeightQuantBatchMatmulFusion

## Fusion Patterns

This fusion pass combines AscendAntiQuantV2 and MatMul/BatchMatMul with optional Transpose, Add, and AscendQuant/AscendQuantV2 nodes into an A16W4 per-group WeightQuantBatchMatmulV2 operator. The x input is FLOAT16, the weight is INT4, and the fused output is FLOAT16 or INT8.

The following figure shows the subgraph before fusion. Nodes in parentheses are optional.

```text
                         antiquant_scale and antiquant_offset
                                      |
int4_weight --- AscendAntiQuantV2 --- (Transpose/TransposeD)
                                      |
fp16_x --- (Transpose/TransposeD) --- MatMul/BatchMatMul
                                      |
                                   (Add + const_bias)
                                      |
                         (AscendQuant/AscendQuantV2)
                                      |
                               fp16/int8 output
```

After fusion:

```text
fp16_x, int4_weight, antiquant_scale, antiquant_offset,
quant_scale, bias
        |
WeightQuantBatchMatmulV2
        |
 fp16/int8 output
```

The fusion pass performs the following transformations:

- Combines per-group dequantization in AscendAntiQuantV2 with matrix multiplication. The antiquant_scale and optional antiquant_offset are converted to FLOAT16 constants at compile time.
- Converts Transpose/TransposeD before x into `transpose_x=true` on the fused node. Weight transposition is eliminated by rearranging constant data, and `transpose_weight` of the fused node is always `false`.
- Packs constant weights in ND, NCHW, or NHWC format into non-transposed FRACTAL_NZ constants at compile time. Transposed FRACTAL_NZ constant weights are also rearranged into non-transposed FRACTAL_NZ constants. Non-transposed FRACTAL_NZ weights are reused directly and may be dynamic runtime inputs.
- Passes an existing MatMul/BatchMatMul bias input directly to the fused node. If no such bias exists, a following Add with an `(N,)` constant input can be folded into a FLOAT16 bias constant.
- Folds a following AscendQuant/AscendQuantV2 node when all conditions are met. The output becomes INT8, and the quantization scale and integer offset are encoded into a UINT64 `quant_scale` constant. No separate `quant_offset` input is retained.
- An Add or output quantization node that does not meet the folding conditions does not prevent the preceding AscendAntiQuantV2 and matrix multiplication from being fused. The unfolded nodes remain in the original graph, and the fused node produces FLOAT16 output. If Add is not folded, a quantization node after it is not folded across the Add either.

The main parameters of the fused node are mapped as follows.

| Fused node parameter | Source or value |
| --- | --- |
| x | The x input of the original MatMul/BatchMatMul. If a fusible Transpose/TransposeD exists, the input before that node is used. |
| weight | A non-transposed INT4 FRACTAL_NZ weight with original shape `(K, N)` and storage shape `(⌈N/16⌉, ⌈K/16⌉, 16, 16)`. |
| antiquant_scale | A FLOAT16 constant converted from the scale of the original AscendAntiQuantV2, with shape `(K/group_size, N)`. |
| antiquant_offset | A FLOAT16 constant converted from the optional offset of the original AscendAntiQuantV2, with the same shape as antiquant_scale. |
| quant_scale | An optional UINT64 constant with 1 or N elements, encoding the output quantization scale and offset. |
| bias | The original matrix multiplication bias input, or a FLOAT16 bias converted from the Add constant, with shape `(N,)`. |
| transpose_x | Inherited from `transpose_x1`/`adj_x1` of the matrix multiplication, or set to `true` for Transpose/TransposeD before x. |
| transpose_weight | Always `false`. |
| antiquant_group_size | `K / antiquant_scale.shape[0]`. |
| dtype | INT8 when output quantization is folded; otherwise `-1`, indicating the same output data type as x. |

## Constraints

### Basic Constraints

- Supported matrix multiplication operators are MatMul, MatMulV2, MatMulV3, BatchMatMul, BatchMatMulV2, and BatchMatMulV3.
- The target platform must support `mmad s8s4` and use an MC62 SoC or architecture type 5102. Otherwise, fusion is not triggered.
- The output of AscendAntiQuantV2 must have only one data consumer. A fusible Transpose/TransposeD must have only one data consumer and no control outputs.
- For AscendAntiQuantV2, `sqrt_mode` must be `false` and `dst_type` must be FLOAT16. Its output and the weight input descriptor of the matrix multiplication must also be FLOAT16.
- The x input supports only FLOAT16 and the ND or NCHW format. Its original shape must have 2 to 6 dimensions, and every dimension must be greater than 0.
- The output of the matrix multiplication or folded Add before output quantization must be FLOAT16, and the last dimension of its original shape must be N.

### Weight and Transposition Constraints

- The weight must be INT4 with a two-dimensional original shape whose dimensions are greater than 0. The original shape is `(K, N)` without transposition and `(N, K)` with transposition. K and N must match the corresponding dimensions of x and the output.
- A weight in ND, NCHW, or NHWC format must be a Const node whose storage shape is the same as its original shape.
- A non-transposed FRACTAL_NZ weight may be a Const node or a runtime input. Its storage shape must be `(⌈N/16⌉, ⌈K/16⌉, 16, 16)`.
- A transposed weight must be a Const node; dynamic transposed weights are not supported. The storage shape of a transposed FRACTAL_NZ constant weight must be `(⌈K/16⌉, ⌈N/16⌉, 16, 16)`.
- The `perm` value of an explicit Transpose/TransposeD must be `[1, 0]`. For Transpose, perm must be an INT32 or INT64 constant input. For TransposeD, perm is read from the attribute.
- Transposition of the same input cannot be represented by both a matrix multiplication attribute and an explicit Transpose/TransposeD. When an explicit transpose node exists, the corresponding `transpose_x1`/`adj_x1` or `transpose_x2`/`adj_x2` attribute must be `false`.

### Dequantization Parameter Constraints

- antiquant_scale must be a readable FLOAT16 or FLOAT32 Const node with original shape `(group_num, N)`, where `group_num > 0` and K is divisible by `group_num`.
- `group_size = K / group_num` must be at least 32, less than K, and a multiple of 32.
- antiquant_offset is optional. If present, it must be a readable FLOAT16 or FLOAT32 Const node with the same shape as antiquant_scale.
- antiquant_scale and antiquant_offset are converted into new constants at compile time according to the FLOAT16 conversion rules.

### Bias and Add Constraints

- An existing matrix multiplication bias must be FLOAT16 with shape `(N,)`. It is passed directly to the fused node, and a following Add is not folded.
- Add folding is attempted only when the matrix multiplication has no existing bias, has Add as its only data consumer, and the other Add input is a Const node. The matrix multiplication output may be connected to either data input of Add.
- The Add constant bias must be FLOAT16 or FLOAT32 with shape `(N,)`, and the Add output must be FLOAT16. After folding, the bias is converted to a FLOAT16 constant.

### Output Quantization Constraints

- Output quantization folding is attempted only when the output of MatMul/BatchMatMul or the folded Add has exactly one data consumer, which is AscendQuant or AscendQuantV2.
- The quantization output must be INT8 with the same original shape as the output before quantization. `sqrt_mode` must be `false`, and `round_mode` must be absent, empty, or `round` (case-insensitive).
- For AscendQuant, `scale` and `offset` must be readable attributes. Only per-tensor quantization is supported.
- For AscendQuantV2, scale must be a Const input and offset is an optional Const input. Their data types must be FLOAT32 or UINT64. Each parameter must contain either 1 or N elements. The last shape dimension must be 1 or N, and all preceding dimensions must be 1.
- For per-channel AscendQuantV2 quantization, `axis` must be `-1` or the last output dimension. The axis is not checked for per-tensor quantization.
- The quantization scale must be finite and positive. The offset must be an integer in `[-128, 127]` and defaults to 0. Per-tensor and per-channel parameters can be combined, and a single-element parameter is expanded to N elements.
- If these conditions are not met, only the original quantization node is retained. The preceding fusion still proceeds, and the fused node has no `quant_scale` input and produces FLOAT16 output.

## Supported Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
