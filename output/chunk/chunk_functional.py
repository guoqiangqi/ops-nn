import torch
import torch.nn as nn
from typing import List, Tuple


def module_fn(x: torch.Tensor, chunks: int, dim: int = 0) -> Tuple[torch.Tensor, ...]:
    """
    Functional implementation of chunk operation.

    Args:
        x (torch.Tensor): Input tensor to be split.
        chunks (int): Number of chunks to split the tensor into.
        dim (int, optional): Dimension along which to split the tensor. Defaults to 0.

    Returns:
        List[torch.Tensor]: List of tensor chunks.
    """
    return torch.chunk(x, chunks=chunks, dim=dim)


class Model(nn.Module):
    """
    Model that performs chunk operation - splits tensor into specified number of chunks along dimension.
    """
    def __init__(self, chunks: int, dim: int = 0):
        """
        Initializes the chunk model.

        Args:
            chunks (int): Number of chunks to split the tensor into.
            dim (int, optional): Dimension along which to split the tensor. Defaults to 0.
        """
        super(Model, self).__init__()
        self.chunks = chunks
        self.dim = dim
    
    def forward(self, x: torch.Tensor, fn=module_fn) -> Tuple[torch.Tensor, ...]:
        """
        Splits the input tensor into chunks along the specified dimension.

        Args:
            x (torch.Tensor): Input tensor to be split.

        Returns:
            List[torch.Tensor]: List of tensor chunks.
        """
        return fn(x, self.chunks, self.dim)


# Input configuration
batch_size = 8
channels = 16
height = 32
width = 64
num_chunks = 4
split_dim = 0

def get_inputs():
    x = torch.rand(batch_size, channels, height, width)
    return [x]

def get_init_inputs():
    return [num_chunks, split_dim]  # Provide chunks and dim for initialization
