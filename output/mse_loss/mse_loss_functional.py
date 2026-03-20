import torch
import torch.nn as nn
import torch.nn.functional as F


def module_fn(input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Functional implementation of Mean Squared Error loss.

    Args:
        input (torch.Tensor): Input tensor.
        target (torch.Tensor): Target tensor with the same shape as input.

    Returns:
        torch.Tensor: Mean squared error loss (scalar).
    """
    return torch.mean((input - target) ** 2)


class Model(nn.Module):
    """
    A model that computes the Mean Squared Error loss.

    Parameters:
        None
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input, target, fn=module_fn):
        return fn(input, target)


batch_size = 32
dim = 128

def get_inputs():
    return [torch.rand(batch_size, dim), torch.rand(batch_size, dim)]

def get_init_inputs():
    return []
