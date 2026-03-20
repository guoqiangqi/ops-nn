import torch
import torch.nn as nn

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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts diagonal from the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape [N, M, ...].

        Returns:
            torch.Tensor: Output tensor containing the diagonal elements.
        """
        return torch.diagonal(x, offset=self.offset, dim1=self.dim1, dim2=self.dim2).clone()

def get_inputs():
    # Input tensor with shape [4, 5, 6]
    x = torch.rand(4, 5, 6)
    return [x]

def get_init_inputs():
    return [0, 0, 1]  # offset, dim1, dim2
