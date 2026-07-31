import torch
import torch_npu
import cann_ops_nn.ops

x = torch.randn(2, 32, dtype=torch.float32).npu()

y = torch.ops.cann_ops_nn.situ_glu(x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True)
print(y.shape, y.dtype)

x = torch.randn(2, 32, dtype=torch.float32, requires_grad=True).npu()
y = torch.ops.cann_ops_nn.situ_glu(x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True)
grad_y = torch.randn_like(y)
grad_x = torch.ops.cann_ops_nn.situ_glu_grad(
    grad_y, x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True
)
print(grad_x.shape, grad_x.dtype)