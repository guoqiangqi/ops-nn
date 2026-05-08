import os
import torch
import torch_npu
import numpy as np
M,K,N = 128, 512, 9216
x1 = torch.randn((M, K), dtype=torch.float16)
x2 = torch.randn((K, N), dtype=torch.float16)
bias = None
x3 = torch.randn((M, N), dtype=torch.float16)

# golden: matmul + add
golden = x1.npu() @ x2.npu() + x3.npu()

fused_op_type = "add"
y = torch_npu.npu_fused_matmul(x1.npu(), x2.npu(), bias=None, x3=x3.npu(), fused_op_type=fused_op_type)
y_cpu = y.cpu()
golden_cpu = golden.cpu()
print(y_cpu)
print(golden_cpu)

tolerance = 1e-3

if torch.allclose(y_cpu, golden_cpu, rtol=tolerance, atol=tolerance):
    print("✅ y 和 golden 在数值上一致！")
else:
    print("❌ y 和 golden 存在显著差异！")

    # 可选：打印最大误差位置
    diff = torch.abs(y_cpu - golden_cpu)
    max_diff = diff.max().item()
    max_idx = diff.argmax().item()
    print(f"最大误差: {max_diff:.6f}，位置: {max_idx}")
