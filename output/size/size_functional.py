import torch
import torch.nn as nn


def module_fn(x: torch.Tensor) -> torch.Tensor:
    """
    Functional implementation of Size.

    Args:
        x (torch.Tensor): Input tensor of any shape.

    Returns:
        torch.Tensor: A 1D tensor containing the size of each dimension.
    """
    return torch.tensor(x.size(), dtype=torch.int64)


class Model(nn.Module):
    """
    Simple model that returns the size of a tensor.
    """
    def __init__(self):
        """
        Initializes the Size model.
        """
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Returns the size of the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: A 1D tensor containing the size of each dimension.
        """
        return fn(x)

def get_inputs():
    x = torch.rand(4, 16, 256)
    return [x]

def get_init_inputs():
    return []
