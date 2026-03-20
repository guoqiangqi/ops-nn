import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib

def module_fn(grad_output: torch.Tensor, self_tensor: torch.Tensor, target: torch.Tensor, weight: torch.Tensor = None, reduction: str = 'mean') -> torch.Tensor:
    return custom_ops_lib.binary_cross_entropy_backward_custom(grad_output, self_tensor, target, weight, reduction)

class ModelNew(nn.Module):

    def __init__(self, reduction: str = 'mean'):
        super(ModelNew, self).__init__()
        self.reduction = reduction

    def forward(self, grad_output, self_tensor, target, weight=None, fn=module_fn):
        return fn(grad_output, self_tensor, target, weight, self.reduction)
