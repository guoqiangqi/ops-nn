import torch
import torch.nn as nn


def module_fn(x: torch.Tensor) -> torch.Tensor:
    """
    Functional implementation of alias_copy.
    Returns a copy of the input tensor (not a view).

    Args:
        x (torch.Tensor): Input tensor of any shape.

    Returns:
        torch.Tensor: A copy of the input tensor with the same shape.
    """
    return torch.clone(x)


class Model(nn.Module):
    """
    Model that performs alias_copy operation.
    Returns a copy of the input tensor (not a view).
    """
    def __init__(self):
        """
        Initializes the alias_copy model.
        """
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Returns a copy of the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: A copy of the input tensor with the same shape.
        """
        return fn(x)


batch_size = 32
hidden_dim = 128

def get_inputs():
    x = torch.rand(batch_size, hidden_dim)
    return [x]

def get_init_inputs():
    return []
