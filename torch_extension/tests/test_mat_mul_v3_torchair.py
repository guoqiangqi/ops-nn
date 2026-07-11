import torch
# import torch_npu
import cann_ops_nn

npu_backend = "npu"

torch._dynamo.reset()
matmul_func_dynamic = torch.compile(
    lambda x1, x2: torch.ops.cann_ops_nn.mat_mul_v3(x1, x2),
    backend=npu_backend, dynamic=True, fullgraph=True
)
x1 = torch.randn(16, 32, dtype=torch.float16).npu()
x2 = torch.randn(32, 16, dtype=torch.float16).npu()
result1 = matmul_func_dynamic(x1, x2)

print("result1: ", result1)
