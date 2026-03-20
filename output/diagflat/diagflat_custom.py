import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib

def module_fn(x: torch.Tensor, offset: int = 0) -> torch.Tensor:
    return custom_ops_lib.diagflat_custom(x, offset)

class ModelNew(nn.Module):
    """
    Model that performs diagflat operation.
    Flattens input and creates a diagonal matrix.
    """
    def __init__(self, offset: int = 0):
        """
        Initializes the diagflat model.

        Args:
            offset (int, optional): The diagonal to populate. 0 is the main diagonal,
                                   positive values are above the main diagonal,
                                   negative values are below. Defaults to 0.
        """
        super(ModelNew, self).__init__()
        self.offset = offset

    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Applies diagflat to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.
            fn: Function to apply (defaults to module_fn)

        Returns:
            torch.Tensor: 2-D diagonal matrix with flattened input values on the diagonal.
        """
        return fn(x, self.offset)
