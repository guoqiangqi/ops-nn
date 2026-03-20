import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib

def module_fn(x: torch.Tensor, memory_format: int = 0) -> torch.Tensor:
    return custom_ops_lib.contiguous_custom(x, memory_format)

class ModelNew(nn.Module):

    def __init__(self, memory_format: torch.memory_format = torch.contiguous_format):
        """
        Initializes the Contiguous model.

        Args:
            memory_format (torch.memory_format, optional): The desired memory format. Defaults to torch.contiguous_format.
        """
        super(ModelNew, self).__init__()
        self.memory_format = memory_format
        # Convert torch.memory_format to int (0 for contiguous_format)
        self._memory_format_int = 0 if memory_format == torch.contiguous_format else 1

    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Returns a contiguous in-memory tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.
            fn: Function to apply (defaults to module_fn)

        Returns:
            torch.Tensor: Output tensor with contiguous memory layout, same shape as input.
        """
        return fn(x, self._memory_format_int)
