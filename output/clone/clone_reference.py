import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Model that performs clone operation.
    Returns a deep copy of the input tensor with the same size and data type.
    """
    def __init__(self):
        """
        Initializes the clone model.
        """
        super(Model, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Creates a deep copy of the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: A deep copy of the input tensor with the same shape and dtype.
        """
        return x.clone()


batch_size = 16
dim = 256


def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]


def get_init_inputs():
    return []  # No initialization parameters needed for clone
