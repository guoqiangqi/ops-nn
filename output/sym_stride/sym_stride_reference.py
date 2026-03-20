import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that returns the stride at a specified dimension of the input tensor.
    """
    def __init__(self, dim: int = 0):
        """
        Initializes the sym_stride model.

        Args:
            dim (int): The dimension for which to return the stride.
        """
        super(Model, self).__init__()
        self.dim = dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the stride at the specified dimension of the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Scalar tensor containing the stride at dimension self.dim.
        """
        stride_val = x.stride(self.dim)
        return torch.tensor(stride_val, dtype=torch.int64)

batch_size = 8
channels = 16
height = 32
width = 64

def get_inputs():
    x = torch.rand(batch_size, channels, height, width)
    return [x]

def get_init_inputs():
    return [0]  # Provide dim value for initialization
