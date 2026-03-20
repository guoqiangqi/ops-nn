import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib

def module_fn(input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return custom_ops_lib.kl_div_custom(input, target)

class ModelNew(nn.Module):

    def __init__(self, reduction='none'):
        super(ModelNew, self).__init__()
        self.reduction = reduction

    def forward(self, input, target, fn=module_fn):
        return fn(input, target)
