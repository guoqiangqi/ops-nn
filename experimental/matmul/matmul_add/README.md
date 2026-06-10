# MatmulAdd

## Product Support

| Product | Support |
|:--|:--:|
| Atlas A3 training/inference series | Yes |
| Atlas A2 training/inference series | Yes |

## Function

`MatmulAdd` computes a fused matrix multiplication with bias addition:

    y = matmul(a, b) + bias

For inputs `a` with shape `[M, K]` and `b` with shape `[K, N]`, `bias` has shape `[N]`,
and output `y` has shape `[M, N]`.

When `trans_a` is true, `a` is treated as `[K, M]` (transposed before multiplication).
When `trans_b` is true, `b` is treated as `[N, K]` (transposed before multiplication).

## Parameters

| Name | Input/Output/Attr | Description | Data Type | Format |
|:--|:--|:--|:--|:--|
| a | Input | Left matrix operand. | FLOAT16, BFLOAT16 | ND |
| b | Input | Right matrix operand. | FLOAT16, BFLOAT16 | ND |
| bias | Input (Optional) | Bias vector added to the matmul result. Shape broadcasts along M. | FLOAT16, FLOAT, BFLOAT16 | ND |
| y | Output | Result of matmul(a, b) + bias. | FLOAT16, FLOAT, BFLOAT16 | ND |
| trans_a | Attr | Whether to transpose `a` before multiplication. Default is `false`. | bool | - |
| trans_b | Attr | Whether to transpose `b` before multiplication. Default is `false`. | bool | - |

## Constraints

- `a` and `b` must be 2-D tensors.
- Inner dimensions must match after applying transpose attributes.
- `bias` must be a 1-D tensor whose length equals the N dimension of the output.
- `a` and `b` must use the same data type (FLOAT16 or BFLOAT16).
- `bias` may be FLOAT16, FLOAT, or BFLOAT16.
- Output `y` data type matches `bias` data type.

## Invocation

| Invocation | Example | Description |
|:--|:--|:--|
| ACLNN | - | Calls the operator through [aclnnMatmulAdd](./docs/aclnnMatmulAdd.md). |
| Graph mode | - | Builds the operator through [operator IR](./op_graph/matmul_add_proto.h). |

## Supported Model

- Step1X-Edit (DiT backbone linear layers with bias)

## Contribution

- Contributor: China Unicom (Guangdong) Industrial Internet Co., Ltd.
