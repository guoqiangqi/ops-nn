import torch
import torch.nn as nn


def module_fn(x: torch.Tensor, offset: int = 0, dim1: int = -2, dim2: int = -1) -> torch.Tensor:
    """
    Functional implementation of diag_embed.

    Args:
        x (torch.Tensor): Input 1D tensor of shape [N].
        offset (int, optional): The diagonal offset. Defaults to 0.
        dim1 (int, optional): First dimension for the diagonal. Defaults to -2.
        dim2 (int, optional): Second dimension for the diagonal. Defaults to -1.

    Returns:
        torch.Tensor: Output 2D tensor with input on diagonal, shape depends on offset.
    """
    return torch.diag_embed(x, offset=offset, dim1=dim1, dim2=dim2)


class Model(nn.Module):
    """
    Model that performs diag_embed operation.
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

    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Applies diag_embed to the input tensor.

        Args:
            x (torch.Tensor): Input 1D tensor.

        Returns:
            torch.Tensor: Output 2D tensor with input on diagonal.
        """
        return fn(x, self.offset, self.dim1, self.dim2)


vector_len = 128


def get_inputs():
    x = torch.rand(vector_len, dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [0, -2, -1]  # offset, dim1, dim2
