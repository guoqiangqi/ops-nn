# GemmSymm

简体中文 | [English](./README_en.md)

`Y = alpha * (A @ B) + beta * C`。调用方保证 `A @ B` 对称。用到的 CATLASS 头文件放在 `op_kernel/arch35/catlass`，不依赖外部 catlass 库。当前 kernel 支持 float16、bfloat16 和 Ascend950，同一调用里 a、b、c、y 的 dtype 必须一致。

aclnn 两段式接口是 `aclnnGemmSymmGetWorkspaceSize` 和 `aclnnGemmSymm`，参数说明见 [aclnnGemmSymm](./docs/aclnnGemmSymm.md)。调用示例见 [test_aclnn_gemm_symm](./examples/arch35/test_aclnn_gemm_symm.cpp)。

如果已安装的 CANN 算子包含 `aclnn_gemm_symm.h` 和提供 GemmSymm 接口的 `libopapi_nn.so`，配置 CANN 环境后可在仓库根目录直接运行示例。

```bash
bash build.sh --run_example gemm_symm eager --example_name=gemm_symm --soc=ascend950
```

如果 CANN 算子包尚未包含 GemmSymm，在仓库根目录构建并安装自定义算子包，然后使用 `eager cust` 运行示例。

```bash
bash build.sh --pkg --soc=ascend950 --ops=gemm_symm --vendor_name=gemm_symm
opp_dir=$(mktemp -d "${TMPDIR:-/tmp}/gemm-symm-XXXXXX")
bash "build_out/cann-ops-nn-gemm_symm_linux-$(uname -m).run" --quiet --install-path="$opp_dir"
source "$opp_dir/vendors/gemm_symm_nn/bin/set_env.bash"
bash build.sh --run_example gemm_symm eager cust --vendor_name=gemm_symm --example_name=gemm_symm --soc=ascend950
```

Torch：

```python
torch.ops.cann_ops_nn.gemm_symm(a, b, c, alpha=1.0, beta=1.0, transpose_a=False, transpose_b=False)
```

`c` 可以是 `None`，此时 `beta` 必须为 0。`k == 0` 时不做矩阵乘，结果是 `beta * C`。
