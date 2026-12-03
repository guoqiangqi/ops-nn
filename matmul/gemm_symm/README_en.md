# GemmSymm

English | [简体中文](./README.md)

`GemmSymm` exposes two symmetric-matrix multiply modes on the same aclnn interface through `symmType`:

- `symmType="full"` (default, output-symmetric): `Y = alpha * (A @ B) + beta * C`. The caller guarantees that `A @ B` is symmetric; a is (…, m, k), b is (…, k, m), and c/y are (…, m, m). The kernel writes the full square matrix.
- `symmType="inplace"` (input-symmetric, cublas symm side="left"): `C_out = alpha * (A_sym @ B) + beta * C`. a is the symmetric (…, m, m) matrix and only the `fillMode` triangle (including the diagonal) is valid; the mirrored triangle may hold arbitrary data. b, c, and y are (…, m, n). Passing the same tensor for c and y updates C in place.

float16, bfloat16, and Ascend950 are supported; the format is ND only and a, b, c, and y must share the same dtype in one call. The full mode uses the CATLASS headers under `op_kernel/arch35/catlass` and does not depend on an external catlass library; the inplace mode uses the Blaze MatmulSymm assembly.

The two-phase aclnn interfaces are `aclnnGemmSymmGetWorkspaceSize` and `aclnnGemmSymm`. Parameter descriptions are in [aclnnGemmSymm](./docs/aclnnGemmSymm_en.md). The invocation sample is [test_aclnn_gemm_symm](./examples/arch35/test_aclnn_gemm_symm.cpp).

Torch:

```python
torch.ops.cann_ops_nn.gemm_symm(
    a, b, c, alpha=1.0, beta=1.0,
    transpose_a=False, transpose_b=False,
    symm_type="full", fill_mode="up", side="left", cube_math_type=0,
)
```

`c` may be `None`, in which case `beta` must be 0. In full mode, `k == 0` skips the matmul and the result is `beta * C`. In inplace mode, `fill_mode` is `"up"`/`"low"` and `side` currently supports `"left"` only.
