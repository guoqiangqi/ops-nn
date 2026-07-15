import torch

from golden_core import (
    E5M2,
    E8M0,
    npu_quant_matmul_activation_quant_golden,
)


if E5M2 is None:
    raise RuntimeError("This PyTorch build does not provide torch.float8_e5m2")


batch, m, k, n = 2, 4, 128, 64
generator = torch.Generator().manual_seed(20260706)

x1 = (torch.randn(batch, m, k, generator=generator) * 4.0).to(E5M2)
x2 = (torch.randn(batch, k, n, generator=generator) * 4.0).to(E5M2)
bias = torch.randn(n, generator=generator)

# Packed E8M0 scales: two logical K=32 blocks in each physical K=64 group.
x1_exp = torch.randint(
    -2,
    3,
    (batch, m, k // 64, 2),
    generator=generator,
)
x2_exp = torch.randint(
    -2,
    3,
    (batch, k // 64, n, 2),
    generator=generator,
)
x1_scale = torch.pow(2.0, x1_exp.float()).to(E8M0)
x2_scale = torch.pow(2.0, x2_exp.float()).to(E8M0)

# x2_scale is the third positional input. x1_scale and bias are keyword-only.
y, y_scale = npu_quant_matmul_activation_quant_golden(
    x1,
    x2,
    x2_scale,
    x1_scale=x1_scale,
    bias=bias,
    output_dtype=E5M2,
    x1_dtype=E5M2,
    x2_dtype=E5M2,
    x1scale_dtype=E8M0,
    x2scale_dtype=E8M0,
    group_sizes=[0, 0, 32],
    activation_type="gelu_tanh",
    quant_mode="mx",
    round_mode="rint",
    scale_alg=1,  # cuBLAS
    dst_type_max=0.0,
    x1_format="NZ",
    x2_format="NZ",
)

print("y:", y.shape, y.dtype)
print("y_scale:", y_scale.shape, y_scale.dtype)
