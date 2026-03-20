import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib

def module_fn(input1: torch.Tensor, input2: torch.Tensor, target: torch.Tensor, margin: float = 0.0, reduction: str = "mean") -> torch.Tensor:
    return custom_ops_lib.margin_ranking_loss_custom(input1, input2, target, margin, reduction)

class ModelNew(nn.Module):

    def __init__(self, margin: float = 0.0, reduction: str = "mean"):
        super(ModelNew, self).__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, input1, input2, target, fn=module_fn):
        return fn(input1, input2, target, self.margin, self.reduction)
