import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs diag_embed operation.
    Creates a diagonal matrix from a 1D input tensor.
    """
    def __init__(self, offset: int = 0, dim1: int = -2, dim2: int = -1):
        """
        Initializes the diag_embed model.

        Args:
            offset (int, optional): The diagonal offset. Defaults to 0.
            dim1 (int, optional): First dimension for the diagonal. Defaults to -2.
            dim2 (int, optional): Second dimension for the diagonal. Defaults to -1.
        """
        super(Model, self).__init__()
        self.offset = offset
        self.dim1 = dim1
        self.dim2 = dim2
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies diag_embed to the input tensor.

        Args:
            x (torch.Tensor): Input 1D tensor of shape [N].

        Returns:
            torch.Tensor: Output 2D tensor of shape [N, N] with input on diagonal.
        """
        return torch.diag_embed(x, offset=self.offset, dim1=self.dim1, dim2=self.dim2)

vector_len = 128

def get_inputs():
    x = torch.rand(vector_len, dtype=torch.float32)
    return [x]

def get_init_inputs():
    return [0, -2, -1]  # offset, dim1, dim2
