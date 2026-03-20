import torch
import torch.nn as nn
import torch.nn.functional as F


def module_fn(input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Functional implementation of L1 loss (Mean Absolute Error).

    Args:
        input (torch.Tensor): Input tensor of any shape.
        target (torch.Tensor): Target tensor of the same shape as input.

    Returns:
        torch.Tensor: Mean of absolute differences.
    """
    return torch.mean(torch.abs(input - target))


class Model(nn.Module):
    """
    A model that computes the L1 loss (Mean Absolute Error) between input and target.

    Parameters:
        None
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input, target, fn=module_fn):
        return fn(input, target)


batch_size = 64
features = 128

def get_inputs():
    return [torch.rand(batch_size, features), torch.rand(batch_size, features)]

def get_init_inputs():
    return []
