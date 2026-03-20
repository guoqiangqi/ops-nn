import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs contiguous operation on input tensor.
    """
    def __init__(self, memory_format: torch.memory_format = torch.contiguous_format):
        """
        Initializes the Contiguous model.

        Args:
            memory_format (torch.memory_format, optional): The desired memory format. Defaults to torch.contiguous_format.
        """
        super(Model, self).__init__()
        self.memory_format = memory_format
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a contiguous in-memory tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with contiguous memory layout, same shape as input.
        """
        return x.contiguous(memory_format=self.memory_format)

batch_size = 64
seq_len = 128

def get_inputs():
    # Create a non-contiguous tensor (transposed) to test contiguous operation
    x = torch.rand(seq_len, batch_size).transpose(0, 1)  # This creates a non-contiguous tensor
    return [x]

def get_init_inputs():
    return [torch.contiguous_format]  # Provide memory_format value for initialization
