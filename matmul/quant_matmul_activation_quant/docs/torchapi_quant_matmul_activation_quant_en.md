# quant_matmul_activation_quant

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Fuse MX (Microscaling) quantized matrix multiplication, activation, and dynamic MX quantization to return the quantized result and its scales. Supported activations are GELU (Gaussian Error Linear Unit, tanh/erf forms), SiLU (Sigmoid Linear Unit), and SwiGLU (Swish Gated Linear Unit). x2 supports ND and FRACTAL_NZ. The returned tensors are `y` and `y_scale`.

- Computation: Perform MX matrix multiplication and add the bias, apply the activation, and then dynamically quantize the result in MX mode.

Batch indices are omitted below. $X_1$ and $X_2$ denote the matrices after applying the transpose settings, with shapes $(M,K)$ and $(K,N)$, respectively.

### MX Quantized Matrix Multiplication

Split the K axis into groups according to `group_sizes`, multiply each partial matrix product by its input scales, and accumulate the results before adding the bias:

$$
C_{m,n}=\sum_{j=0}^{L-1}\left[
\left(\sum_{t=0}^{g_j-1}X_{1,m,jg_K+t}\,X_{2,jg_K+t,n}\right)
S_{1,m,j}\,S_{2,j,n}\right]+b_n
$$

Here, $g_M$, $g_N$, and $g_K$ are the group sizes along M, N, and K. Only $(1,1,32)$ is supported; $L=\lceil K/g_K\rceil$ and $g_j=\min(g_K,K-jg_K)$. $S_1$ and $S_2$ are the scales for group $j$ in `x1_scale` and `x2_scale`. Their storage shapes are listed under Parameters and Constraints. Accumulation uses FP32. The bias is added before activation; $b_n=0$ when no bias is supplied.

### Activation

Apply the specified activation to $C$ to obtain $A$:

- `activation_type="gelu_tanh"`: The tanh approximation of GELU.

  $$
  A=\frac{C}{2}\left[1+\tanh\left(\sqrt{\frac{2}{\pi}}\left(C+0.044715C^3\right)\right)\right]
  $$

- `activation_type="gelu_erf"`: The erf form of GELU.

  $$
  A=\frac{C}{2}\left[1+\operatorname{erf}\left(\frac{C}{\sqrt{2}}\right)\right]
  $$

- `activation_type="silu"`: Elementwise SiLU.

  $$
  A=\operatorname{SiLU}(C)=\frac{C}{1+e^{-C}}
  $$

- `activation_type="swiglu"`: Split the last dimension of $C$ into equal left and right halves, $G$ and $U$. Apply SiLU to $G$ and multiply it elementwise by $U$.

  $$
  C=[G\mid U],\qquad A=\operatorname{SiLU}(G)\odot U=\frac{G}{1+e^{-G}}\odot U
  $$

All activations are computed in FP32. Let $H$ be the output width after activation: $H=N$ for GELU and SiLU, and $H=N/2$ for SwiGLU.

### Dynamic MX Quantization

Round the activation result to BF16 using round-to-nearest-even (RNE), then form groups of 32 elements along the last dimension. Zero-pad the final group when needed to calculate its scale; padding elements are not written to the output.

$$
V_i=\operatorname{BF16}_{RNE}(A_i),\qquad a=\max_i|V_i|,\qquad s=2^e
$$

Each group shares a scale $s$. Convert the normalized values to output type $D$ using `round_mode`:

$$
Q_i=\begin{cases}
\operatorname{FP32}(V_i/s), & D\text{ is FP8}\\
\operatorname{BF16}_{RNE}(V_i/s), & D\text{ is FP4}
\end{cases},\qquad (y)_i=\operatorname{Cast}_{D,\,\mathrm{round\_mode}}(Q_i)
$$

`y_scale` stores scales as FLOAT8_E8M0. The scale for group $j$ is written to `y_scale[..., m, j // 2, j % 2]`; its shape is `(..., M, ceil(H/64), 2)`.

For the scale algorithms and special-value handling, see [Dynamic MX Quantization](aclnnQuantMatmulActivationQuant_en.md#dynamic-mx-quantization).

## Function Prototype

Call `cann_ops_nn.quant_matmul_activation_quant`:

```python
cann_ops_nn.quant_matmul_activation_quant(
    x1,
    x2,
    x2_scale,
    *,
    x1_scale=None,
    bias=None,
    output_dtype=None,
    x1_dtype=None,
    x2_dtype=None,
    x1scale_dtype=None,
    x2scale_dtype=None,
    group_sizes=None,
    activation_type="gelu_tanh",
    quant_mode="mx",
    round_mode="rint",
    scale_alg=0,
    dst_type_max=0.0
)
```

## Parameters

All tensors must be nonempty and reside on the same NPU device. Shapes in the table are logical shapes; see [Layout and Storage](#layout-and-storage) for packed FP4 shapes. `batch1` and `batch2` denote the zero to four leading input batch dimensions; `batch` denotes the result of right-aligned broadcasting. Omit these parts when there are no batch dimensions.

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| x1 | Tensor | Required | Left matrix, corresponding to $X_1$. Uses ND. | torch.float8_e4m3fn, torch.float8_e5m2; torch.uint8 for packed FP4 | 2–6 dimensions, `(batch1,M,K)` |
| x2 | Tensor | Required | Right matrix, corresponding to $X_2$. Uses ND or FRACTAL_NZ. NZ does not support torch.float8_e5m2. | torch.float8_e4m3fn, torch.float8_e5m2; torch.uint8 for packed FP4 | 2–6 dimensions, `(batch2,K,N)` |
| x2_scale | Tensor | Required | Group scales for x2, corresponding to $S_2$. Uses ND. | torch.float8_e8m0fnu | 3–7 dimensions, `(batch2,ceil(K/64),N,2)` |
| x1_scale | Tensor | Optional | Group scales for x1, corresponding to $S_1$. Uses ND. Defaults to None, but must be supplied in MX mode. | torch.float8_e8m0fnu | 3–7 dimensions, `(batch1,M,ceil(K/64),2)` |
| bias | Tensor | Optional | Bias added before activation, corresponding to $b$. Uses ND. Defaults to None (no bias). The 3D form is supported only for a 3D output, with B equal to the broadcast batch size. | torch.float32 | `(N,)` or `(B,1,N)` |
| output_dtype | int | Optional | Logical output type enum: 291, 292, or 296. Must match the logical type of x1. Defaults to None, which selects the logical type of x1. | - | - |
| x1_dtype | int | Optional | Logical type enum for x1: 291, 292, or 296. Defaults to None (inferred from the tensor dtype). FP4 requires an explicit value of 296. | - | - |
| x2_dtype | int | Optional | Logical type enum for x2: 291, 292, or 296 for ND; 292 or 296 for NZ. Defaults to None (inferred from the tensor dtype). FP4 requires an explicit value of 296. | - | - |
| x1scale_dtype | int | Optional | Logical type enum for x1_scale. Only 293 is supported. Defaults to None (inferred from the tensor dtype). | - | - |
| x2scale_dtype | int | Optional | Logical type enum for x2_scale. Only 293 is supported. Defaults to None (inferred from the tensor dtype). | - | - |
| group_sizes | List[int] | Optional | Input quantization group sizes. Defaults to None. None, an empty list, `[0,0,0]`, and `[1,1,32]` all select `[1,1,32]`. | - | - |
| activation_type | str | Optional | Supports "gelu_tanh", "gelu_erf", "silu", and "swiglu". Defaults to "gelu_tanh". | - | - |
| quant_mode | str | Optional | Only "mx" is supported. Defaults to "mx". | - | - |
| round_mode | str | Optional | Defaults to "rint" (round-to-nearest-even). FP4 also supports "floor" (toward negative infinity) and "round" (nearest, with ties away from zero). | - | - |
| scale_alg | int | Optional | 0 uses the OCP shared exponent; 1 uses the FP8 maximum finite value; 2 uses the range specified by dst_type_max. FP8 supports 0/1; FP4 supports 0/2. Defaults to 0; None also selects 0. | - | - |
| dst_type_max | float | Optional | Target range upper bound for algorithm 2. Defaults to 0.0 (equivalent to 6.0); finite values in [6.0,12.0] are also supported. Ignored by the other algorithms. | - | - |

Type enums are listed below. Explicit input type parameters can be omitted for native FP8 and E8M0 tensor dtypes. An explicit input type reinterprets existing data; it does not perform a numeric conversion.

| Logical Data Type | Enum | Tensor Storage Type |
| --- | --- | --- |
| FLOAT8_E5M2 | 291 | torch.float8_e5m2 |
| FLOAT8_E4M3FN | 292 | torch.float8_e4m3fn |
| FLOAT8_E8M0 | 293 | torch.float8_e8m0fnu |
| FLOAT4_E2M1 | 296 | torch.uint8, with two FP4 elements per byte |

## Return Values

Returns `(y, y_scale)` on the same NPU device as x1. H is the logical width after activation: N for GELU/SiLU or N/2 for SwiGLU.

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Dimensions (Shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | Required | Dynamically quantized result. Its logical type matches x1. | torch.float8_e4m3fn, torch.float8_e5m2; torch.uint8 for packed FP4 | FP8: `(batch,M,H)`; FP4: `(batch,M,H/2)` |
| y_scale | Tensor | Required | One scale per 32 output elements; two consecutive scales occupy the trailing dimension of size 2. | torch.float8_e8m0fnu | `(batch,M,ceil(H/64),2)` |

## Constraints

- This API performs quantized forward computation and supports single-operator invocation. The extension does not currently provide backward gradients or a TorchAir graph conversion adapter for this operator.

### Data Types and Shapes

- x1 and x2 have 2 to 6 logical dimensions. Empty tensors are not supported. K must match, and batch dimensions use right-aligned broadcasting. Each input scale's batch dimensions must exactly match those of its matrix.
- Each logical dimension and the product of the broadcast batch dimensions must not exceed $2^{32}-1$. The number of output elements before activation must not exceed $2^{63}-1$.
- Both input scales and the output scales use FLOAT8_E8M0. Supported logical type combinations are:

| x1 | x2 | y | x2 Format |
| --- | --- | --- | --- |
| FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E4M3FN | ND, FRACTAL_NZ |
| FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT8_E5M2 | ND, FRACTAL_NZ |
| FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT8_E4M3FN | ND |
| FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT8_E5M2 | ND |
| FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT4_E2M1 | ND, FRACTAL_NZ |

| activation_type | Data Type | N Requirement | x1 Layout When x2 Is ND | x1 Layout When x2 Is NZ |
| --- | --- | --- | --- | --- |
| "gelu_tanh", "gelu_erf" | FP8 | N > 0 | Transpose views supported | Transpose views supported |
| "gelu_tanh", "gelu_erf" | FP4 | Positive even integer | Transpose views supported | Transpose views not supported |
| "silu" | FP8 | N > 0 | Transpose views supported | Transpose views not supported |
| "swiglu" | FP8 | Positive multiple of 64 | Transpose views supported | Transpose views not supported |

x2 supports transpose views in all cases. When x2 uses NZ, K and N must both exceed 1. FP4 supports GELU only, requires K > 2, and requires an even innermost axis in the contiguous storage layout. NZ additionally requires both K and N to be even.

### Layout and Storage

This API expresses transposition through tensor views. FP8 inputs are always passed with view shapes `x1=(batch1,M,K)` and `x2=(batch2,K,N)`. Scale shapes retain the axis order listed in the parameter table.

For example, if x1 is stored as `(K,M)`, transpose the matrix's last two axes and the scale's third-last and second-last axes:

```python
# x1_base.shape=(K,M), x1_scale_base.shape=(ceil(K/64),M,2)
x1 = x1_base.transpose(-1, -2)
x1_scale = x1_scale_base.transpose(-3, -2)
```

FP4 uses `torch.uint8` storage: the low four bits encode the first element, and the high four bits encode the second. Set `x1_dtype=x2_dtype=296`; `output_dtype` may be omitted or set to 296. The tensor shapes below omit batch dimensions:

| Input | Contiguous Layout | Transpose View |
| --- | --- | --- |
| x1 | `(M,K/2)` | Transpose `(K,M/2)` to obtain `(M/2,K)` |
| x2 | `(K,N/2)` | Transpose `(N,K/2)` to obtain `(K/2,N)` |

Construct scale tensors using logical M, N, and K. Two consecutive scales occupy the trailing dimension of size 2; scales are not packed as FP4.

ND inputs support non-contiguous tensors, provided all accesses stay within the underlying storage. NZ weights support only complete storage and last-two-axis transpose views, with `storage_offset()` equal to 0. `torch_npu` manages the physical NZ layout.

## Determinism and Batch Consistency

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:
  - Deterministic computation: Supported by default.
  - Batch consistency: [Batch consistency](../../../docs/en/context/batch_consistency.md) is supported by default; no additional switch is required. In the same runtime environment, keep N, K, data types, layouts, and activation/quantization attributes unchanged. For a given token, keep its x1 and x1_scale data and the corresponding x2, x2_scale, and bias data unchanged. Changing only the batch size, M, or the positions or combinations of tokens preserves bitwise-identical y and y_scale values for that token.
<!-- end id7 -->

## Example

Install compatible `torch`, `torch_npu`, and the repository's PyTorch extension. See the [PyTorch Extension Guide](../../../torch_extension/README.md) for installation instructions.

### FP8

This example uses SwiGLU and NZ weights. Set `activation_type` to `"gelu_tanh"`, `"gelu_erf"`, or `"silu"` for other activations. To use ND weights, omit the `npu_format_cast` line.

```python
import torch
import torch_npu
import cann_ops_nn

m, k, n = 5, 64, 128
activation_type = "swiglu"
x1 = torch.randn(m, k).to(torch.float8_e4m3fn).npu()
x2 = torch.randn(k, n).to(torch.float8_e4m3fn).npu()
x2 = torch_npu.npu_format_cast(x2, 29)  # FRACTAL_NZ

scale_k = (k + 63) // 64
# E8M0 byte 127 encodes scale=1.
x1_scale = torch.full((m, scale_k, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
x2_scale = torch.full((scale_k, n, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
bias = torch.zeros(n, dtype=torch.float32).npu()

y, y_scale = cann_ops_nn.quant_matmul_activation_quant(
    x1, x2, x2_scale, x1_scale=x1_scale, bias=bias,
    activation_type=activation_type, scale_alg=1,
)
h = n // 2 if activation_type == "swiglu" else n
assert tuple(y.shape) == (m, h)
assert tuple(y_scale.shape) == (m, (h + 63) // 64, 2)
print(y.cpu(), y_scale.cpu())
```

### FP4

This example uses ND weights and GELU. The output y is packed into uint8; the scale shape is calculated from the logical output width N.

```python
import torch
import torch_npu
import cann_ops_nn

m, k, n = 5, 64, 128
# 0x22 encodes two FLOAT4_E2M1 elements, both equal to 1.
x1 = torch.full((m, k // 2), 0x22, dtype=torch.uint8).npu()
x2 = torch.full((k, n // 2), 0x22, dtype=torch.uint8).npu()
scale_k = (k + 63) // 64
x1_scale = torch.full((m, scale_k, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
x2_scale = torch.full((scale_k, n, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()

y, y_scale = cann_ops_nn.quant_matmul_activation_quant(
    x1, x2, x2_scale, x1_scale=x1_scale,
    x1_dtype=296, x2_dtype=296, output_dtype=296,
    activation_type="gelu_tanh", scale_alg=2, dst_type_max=6.0,
)
assert tuple(y.shape) == (m, n // 2)
assert tuple(y_scale.shape) == (m, (n + 63) // 64, 2)
print(y.cpu(), y_scale.cpu())
```
