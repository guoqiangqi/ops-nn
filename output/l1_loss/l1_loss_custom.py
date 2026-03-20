import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib

def module_fn(input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return custom_ops_lib.l1_loss_custom(input, target)

class ModelNew(nn.Module):

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, input, target, fn=module_fn):
        return fn(input, target)
