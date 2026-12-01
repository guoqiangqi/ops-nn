# GemmSymm

English | [简体中文](./README.md)

`Y = alpha * (A @ B) + beta * C`. The caller guarantees that `A @ B` is symmetric. The CATLASS headers used by this operator live in `op_kernel/arch35/catlass` and do not depend on an external catlass library. The kernel supports float16, bfloat16, and Ascend950. In one call, a, b, c, and y must share the same dtype.

The two-phase aclnn interfaces are `aclnnGemmSymmGetWorkspaceSize` and `aclnnGemmSymm`. Parameter descriptions are in [aclnnGemmSymm](./docs/aclnnGemmSymm_en.md). The invocation sample is [test_aclnn_gemm_symm](./examples/arch35/test_aclnn_gemm_symm.cpp).

If the installed CANN operator package includes `aclnn_gemm_symm.h` and exports the GemmSymm interfaces from `libopapi_nn.so`, set up the CANN environment and run the example from the repository root.

```bash
bash build.sh --run_example gemm_symm eager --example_name=gemm_symm --soc=ascend950
```

If the installed CANN operator package does not include GemmSymm, build and install a custom operator package from the repository root and run the example in `eager cust` mode.

```bash
bash build.sh --pkg --soc=ascend950 --ops=gemm_symm --vendor_name=gemm_symm
opp_dir=$(mktemp -d "${TMPDIR:-/tmp}/gemm-symm-XXXXXX")
bash "build_out/cann-ops-nn-gemm_symm_linux-$(uname -m).run" --quiet --install-path="$opp_dir"
source "$opp_dir/vendors/gemm_symm_nn/bin/set_env.bash"
bash build.sh --run_example gemm_symm eager cust --vendor_name=gemm_symm --example_name=gemm_symm --soc=ascend950
```

Torch:

```python
torch.ops.cann_ops_nn.gemm_symm(a, b, c, alpha=1.0, beta=1.0, transpose_a=False, transpose_b=False)
```

`c` may be `None`, in which case `beta` must be 0. When `k == 0`, the matmul is skipped and the result is `beta * C`.
