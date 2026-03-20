import torch
import torch.nn as nn


def module_fn(x: torch.Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1) -> torch.Tensor:
    """
    Functional implementation of diagonal extraction.

    Args:
        x (torch.Tensor): Input tensor.
        offset (int, optional): Offset from the main diagonal. Defaults to 0.
        dim1 (int, optional): First dimension with respect to which to take diagonal. Defaults to 0.
        dim2 (int, optional): Second dimension with respect to which to take diagonal. Defaults to 1.

    Returns:
        torch.Tensor: Output tensor containing the diagonal elements.
    """
    return torch.diagonal(x, offset=offset, dim1=dim1, dim2=dim2).clone()


class Model(nn.Module):
    """
    Model that extracts a diagonal from a tensor.
    """
    def __init__(self, offset: int = 0, dim1: int = 0, dim2: int = 1):
        """
        Initializes the DiagonalCopy model.

        Args:
            offset (int, optional): Offset from the main diagonal. Defaults to 0.
            dim1 (int, optional): First dimension with respect to which to take diagonal. Defaults to 0.
            dim2 (int, optional): Second dimension with respect to which to take diagonal. Defaults to 1.
        """
        super(Model, self).__init__()
        self.offset = offset
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Extracts diagonal from the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape [N, M, ...].

        Returns:
            torch.Tensor: Output tensor containing the diagonal elements.
        """
        return fn(x, self.offset, self.dim1, self.dim2)

def get_inputs():
    # Input tensor with shape [4, 5, 6]
    x = torch.rand(4, 5, 6)
    return [x]

def get_init_inputs():
    return [0, 0, 1]  # offset, dim1, dim2
