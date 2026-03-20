import torch
import torch.nn as nn


def module_fn(x: torch.Tensor) -> torch.Tensor:
    """
    Functional implementation of alias.

    Args:
        x (torch.Tensor): Input tensor of any shape.

    Returns:
        torch.Tensor: Output tensor that is a view of the input, same shape and data.
    """
    return torch.ops.aten.alias(x)


class Model(nn.Module):
    """
    Simple model that returns an alias (view) of the input tensor.
    """
    def __init__(self):
        """
        Initializes the alias model.
        No parameters needed as alias is a simple view operation.
        """
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Returns an alias (view) of the input tensor without copying data.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor that is a view of the input, same shape and data.
        """
        return fn(x)

batch_size = 16
dim = 4096

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return []  # No initialization parameters needed for alias
