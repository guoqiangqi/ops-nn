import torch
import torch.nn as nn
import torch.nn.functional as F


def module_fn(input1: torch.Tensor, input2: torch.Tensor, target: torch.Tensor, margin: float = 0.0, reduction: str = "mean") -> torch.Tensor:
    """
    Functional implementation of Margin Ranking Loss.
    Formula: loss = max(0, -target * (input1 - input2) + margin)

    Args:
        input1 (torch.Tensor): First input tensor.
        input2 (torch.Tensor): Second input tensor.
        target (torch.Tensor): Target tensor with values 1 or -1.
        margin (float, optional): The margin value. Defaults to 0.0.
        reduction (str, optional): The reduction method. Defaults to "mean".

    Returns:
        torch.Tensor: The computed margin ranking loss.
    """
    diff = input1 - input2
    loss = torch.clamp(-target * diff + margin, min=0)
    
    if reduction == "mean":
        return torch.mean(loss)
    elif reduction == "sum":
        return torch.sum(loss)
    else:  # 'none'
        return loss


class Model(nn.Module):
    """
    A model that computes the Margin Ranking Loss.

    Parameters:
        margin (float): The margin value.
        reduction (str): The reduction method.
    """
    def __init__(self, margin: float = 0.0, reduction: str = "mean"):
        super(Model, self).__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, input1, input2, target, fn=module_fn):
        return fn(input1, input2, target, self.margin, self.reduction)


batch_size = 64
seq_len = 128

def get_inputs():
    input1 = torch.rand(batch_size, seq_len)
    input2 = torch.rand(batch_size, seq_len)
    # Target should be 1 or -1
    target = torch.randint(0, 2, (batch_size, seq_len)).float() * 2 - 1
    return [input1, input2, target]

def get_init_inputs():
    return [0.0, "mean"]  # Provide margin and reduction for initialization
