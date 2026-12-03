# GemmSymm

简体中文 | [English](./README_en.md)

`GemmSymm` 通过 `symmType` 在同一个 aclnn 接口上提供两种对称矩阵乘模式：

- `symmType="full"`（默认，输出对称）：`Y = alpha * (A @ B) + beta * C`。调用方保证 `A @ B` 对称；a 为 (…, m, k)，b 为 (…, k, m)，c/y 为 (…, m, m)。kernel 按对称矩阵写出完整方阵。
- `symmType="inplace"`（输入对称，对标 cublas symm side="left"）：`C_out = alpha * (A_sym @ B) + beta * C`。a 为 (…, m, m) 对称矩阵，仅 `fillMode` 指定的三角（含对角）有效，镜像三角可为任意数据；b、c、y 为 (…, m, n)。c 与 y 传同一张量时原地更新 C。

支持 float16、bfloat16 和 Ascend950，格式仅 ND；同一调用里 a、b、c、y 的 dtype 必须一致。full 模式的 CATLASS 头文件放在 `op_kernel/arch35/catlass`，不依赖外部 catlass 库；inplace 模式使用 Blaze MatmulSymm 装配。

aclnn 两段式接口是 `aclnnGemmSymmGetWorkspaceSize` 和 `aclnnGemmSymm`，参数说明见 [aclnnGemmSymm](./docs/aclnnGemmSymm.md)。调用示例见 [test_aclnn_gemm_symm](./examples/arch35/test_aclnn_gemm_symm.cpp)。

Torch：

```python
torch.ops.cann_ops_nn.gemm_symm(
    a, b, c, alpha=1.0, beta=1.0,
    transpose_a=False, transpose_b=False,
    symm_type="full", fill_mode="up", side="left", cube_math_type=0,
)
```

`c` 可以是 `None`，此时 `beta` 必须为 0。full 模式 `k == 0` 时不做矩阵乘，结果是 `beta * C`。inplace 模式 `fill_mode` 取 `"up"`/`"low"`，`side` 当前仅支持 `"left"`。
