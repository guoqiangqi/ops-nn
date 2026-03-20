import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib

def module_fn(grad_output: torch.Tensor, input: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    return custom_ops_lib.mse_loss_backward_custom(grad_output, input, target, reduction)

class ModelNew(nn.Module):

    def __init__(self, reduction: str = "mean"):
        super(ModelNew, self).__init__()
        self.reduction = reduction

    def forward(self, grad_output, input, target, fn=module_fn):
        return fn(grad_output, input, target, self.reduction)