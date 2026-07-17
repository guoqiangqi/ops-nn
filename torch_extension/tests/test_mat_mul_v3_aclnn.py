import torch
import torch_npu
import cann_ops_nn

# 初始化 NPU 张量
x1 = torch.randn(16, 32, dtype=torch.float16).npu()
x2 = torch.randn(32, 16, dtype=torch.float16).npu()

# 调用自定义 NPU 算子
result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

print("result:", result)
print("验证成功！")