import torch
import torch.nn as nn
import torch.nn.functional as F


def module_fn(input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Functional implementation of KL divergence loss.
    Formula: target * (log(target) - input)

    Args:
        input (torch.Tensor): Input tensor of log probabilities.
        target (torch.Tensor): Target tensor of probabilities.

    Returns:
        torch.Tensor: KL divergence loss, same shape as input.
    """
    return target * (torch.log(target) - input)


class Model(nn.Module):
    """
    A model that computes the KL divergence loss.

    Parameters:
        None
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input, target, fn=module_fn):
        return fn(input, target)


batch_size = 32
num_classes = 10

def get_inputs():
    # input is log probabilities
    input = torch.randn(batch_size, num_classes)
    # target is probabilities (softmax of random values)
    target = torch.softmax(torch.randn(batch_size, num_classes), dim=-1)
    return [input, target]

def get_init_inputs():
    return []
