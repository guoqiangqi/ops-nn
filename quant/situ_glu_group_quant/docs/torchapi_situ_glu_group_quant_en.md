# situ_glu_group_quant

## Product Support

<!-- npu="950" id1 -->

- <term>Ascend 950PR&950DT series products</term>: Supported

<!-- end id1 -->

<!-- npu="A3" id2 -->

- <term>Atlas A3 series products</term>: Not supported

<!-- end id2 -->

<!-- npu="910b" id3 -->

- <term>Atlas A2 series products</term>: Not supported

<!-- end id3 -->

<!-- npu="310b" id4 -->

- <term>Atlas 200I/500 A2 inference products</term>: Not supported

<!-- end id4 -->

<!-- npu="310p" id5 -->

- <term>Atlas inference series products</term>: Not supported

<!-- end id5 -->

<!-- npu="910" id6 -->

- <term>Atlas training series products</term>: Not supported

<!-- end id6 -->

## Function Description

- Interface function: fuses the sparse SiTU gated activation with MXFP8 (e4m3fn, blocksize=32) tail-axis dynamic quantization for MoE grouped scenarios. The last dimension of `x` concatenates the gate/up halves (2\*EPR); the outputs are the quantized result `y` (float8_e4m3fn) and the scale factor `y_scale` (float8_e8m0). The activation result stays on-chip; within valid rows the output is bit-identical to chaining the two small operators `npu_situ_and_mul_sparse -> npu_dynamic_mx_quant(dst=e4m3fn)`.
- Formulas: see the Function Description of [aclnnSituGluGroupQuant](./aclnnSituGluGroupQuant_en.md) (activation in the fp32 domain with a single exit rounding; per-group-of-32 OCP MX quantization; optional per-row weight scaling).

## Function Prototype

```python
cann_ops_nn.ops.quant.situ_glu_group_quant.situ_glu_group_quant(
    x,
    weight=None,
    group_index=None,
    *,
    beta=1.0,
    linear_beta=0.0,
    activate_left=False,
    axis=-1,
    quant_mode=0,
    dst_type=36,
    dst_type_max=0.0,
    round_mode='rint',
    group_list_type=0
) -> Tuple[Tensor, Tensor]
```

Note: the base wheel is named `cann_ops_nn` and the vendor wheel `cann_ops_nn_custom`; the interface path is identical. Install the corresponding torch extension wheel and source the custom OPP package environment before invoking.

## Parameter Description

| Parameter | Type | Required/Optional | Description | Data Type | Dim(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | Required | Data to be activated and quantized; the last dimension concatenates the gate/up halves (2*EPR) and must be a positive even number. | float16, bfloat16 | 1-25 dims; EPR = lastDim/2 within [128, 3072] and a multiple of 32 |
| `weight` | Tensor | Optional | Per-token (row) scale factor indexed by the global row number; the element count must equal the flattened total row count of `x`; when absent, no scaling is applied. | float32 | 1 dim |
| `group_index` | Tensor | Optional | Number of token rows assigned to each expert; absent = whole-tensor mode, present = grouped semantics (validRows = min(sum, totalRows); padding rows are not written out). Must be used with `group_list_type=1`. | int64 | 1 dim |
| `beta` | float | Optional | SiTU activation parameter of the gate branch; must be greater than 0. Default: `1.0`. | - | - |
| `linear_beta` | float | Optional | Soft-clamp threshold of the up branch: `<=0` disables it (up passthrough), `>0` enables it (up clamped to ±linear_beta). Default: `0.0` (disabled). | - | - |
| `activate_left` | bool | Optional | gate/up direction selection: `True` means gate is the first half and up the second half; `False` means gate is the second half and up the first half. Default: `False`. | - | - |
| `axis` | int | Optional | Quantization axis; currently only `-1` is supported. Default: `-1`. | - | - |
| `quant_mode` | int | Optional | Quantization mode; currently only `0` (MX quantization) is supported. Default: `0`. | - | - |
| `dst_type` | int | Optional | Target quantized data type; currently only `36` (FLOAT8_E4M3FN) is supported. Default: `36`. | - | - |
| `dst_type_max` | float | Optional | Numeric upper bound of the target data type; must be >= 0; currently not used in computation. Default: `0.0`. | - | - |
| `round_mode` | str | Optional | Rounding mode; currently only `'rint'` is supported. Default: `'rint'`. | - | - |
| `group_list_type` | int | Optional | Semantic mode of `group_index`; currently must be explicitly set to `1` (count mode); `0` is a reserved mode (rejected). | - | - |

## Return Value

| Parameter | Type | Description | Data Type | Dim(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | Quantized result. | float8_e4m3fn | `x.shape[:-1] + [EPR]` |
| `y_scale` | Tensor | MX quantization scale factor; one scale per group of 32 elements. | float8_e8m0 | `x.shape[:-1] + [ceil(ceil(EPR/32)/2), 2]` |

## Constraints

- This interface can be used in training and inference scenarios.
- This interface supports the single-op mode and the TorchAir graph mode (see the converter in `torch_extension/graph_convert_situ_glu_group_quant.py`).
- The last dimension of `x` must be a positive even number; EPR must be within [128, 3072] and a multiple of 32 (enforced by validation).
- The element count of `weight` must equal the flattened total row count of `x` (enforced by validation).
- `beta` must be greater than 0; `linear_beta` accepts any value (<=0 disables the soft-clamp, >0 enables it); `axis`/`quant_mode`/`dst_type`/`round_mode`/`group_list_type` currently support only the legal default values; invalid values are rejected.
- Under grouped semantics, padding rows are not written out; their content is allocator residue and must not be read by callers.

## Determinism

- Deterministic computation is supported by default.

## Example

- Single-op mode invocation:

  ```python
  import torch
  import torch_npu
  from cann_ops_nn.ops.quant.situ_glu_group_quant import situ_glu_group_quant

  M, EPR = 128, 512
  x = torch.randn(M, 2 * EPR, dtype=torch.bfloat16).npu()
  group_index = torch.full((28,), M // 28, dtype=torch.int64).npu()

  # Grouped quantization (28 experts, MoE scenario)
  y, y_scale = situ_glu_group_quant(x, group_index=group_index, group_list_type=1)
  print(y.shape, y_scale.shape)  # torch.Size([128, 512]) torch.Size([128, 8, 2])

  # Whole-tensor mode with per-token weight scaling
  w = torch.rand(M, dtype=torch.float32).npu() + 0.5
  y, y_scale = situ_glu_group_quant(x, weight=w, beta=1.0, linear_beta=2.0, activate_left=False)
  ```
