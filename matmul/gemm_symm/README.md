# GemmSymm

`Y = alpha * (A @ B) + beta * C`。调用方保证 `A @ B` 对称。CATLASS 模板 85 的源码放在 `op_kernel/arch35/catlass` 和 `op_kernel/arch35/tla`，不依赖外部 catlass 库。当前 kernel 支持 float16、bfloat16 和 Ascend950，同一调用里 a、b、c、y 的 dtype 必须一致。

aclnn 两段式接口是 `aclnnGemmSymmGetWorkspaceSize` 和 `aclnnGemmSymm`，参数说明见 [aclnnGemmSymm](./docs/aclnnGemmSymm.md)，英文版见 [aclnnGemmSymm_en](./docs/aclnnGemmSymm_en.md)。

Torch：

```python
torch.ops.cann_ops_nn.gemm_symm(a, b, c, alpha=1.0, beta=1.0, transpose_a=False, transpose_b=False)
```

`c` 可以是 `None`，此时 `beta` 必须为 0。`k == 0` 时不做矩阵乘，结果是 `beta * C`。
