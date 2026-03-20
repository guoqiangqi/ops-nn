# Functional API conversion of contiguous operator reference code
# This file contains functional API style implementation converted from nn.Module style

import torch
import torch.nn.functional as F
from typing import Union


def forward(x: torch.Tensor, memory_format: torch.memory_format = torch.contiguous_format) -> torch.Tensor:
    """
    Returns a contiguous in-memory tensor.

    Args:
        x (torch.Tensor): Input tensor of any shape.
        memory_format (torch.memory_format, optional): The desired memory format. Defaults to torch.contiguous_format.

    Returns:
        torch.Tensor: Output tensor with contiguous memory layout, same shape as input.
    """
    return x.contiguous(memory_format=memory_format)


batch_size = 64
seq_len = 128


def get_inputs():
    # Create a non-contiguous tensor (transposed) to test contiguous operation
    x = torch.rand(seq_len, batch_size).transpose(0, 1)  # This creates a non-contiguous tensor
    return [x]


def get_init_inputs():
    return [torch.contiguous_format]  # Provide memory_format value for initialization
