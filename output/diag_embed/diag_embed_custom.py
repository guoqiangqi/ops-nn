import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib

def module_fn(x: torch.Tensor, offset: int = 0, dim1: int = -2, dim2: int = -1) -> torch.Tensor:
    return custom_ops_lib.diag_embed_custom(x, offset, dim1, dim2)

class ModelNew(nn.Module):

    def __init__(self, offset: int = 0, dim1: int = -2, dim2: int = -1):
        """
        Initializes the diag_embed model.

        Args:
            offset (int, optional): The diagonal offset. Defaults to 0.
            dim1 (int, optional): First dimension for the diagonal. Defaults to -2.
            dim2 (int, optional): Second dimension for the diagonal. Defaults to -1.
        """
        super(ModelNew, self).__init__()
        self.offset = offset
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Applies diag_embed to the input tensor.

        Args:
            x (torch.Tensor): Input 1D tensor.
            fn: Function to apply (defaults to module_fn)

        Returns:
            torch.Tensor: Output 2D tensor with input on diagonal.
        """
        return fn(x, self.offset, self.dim1, self.dim2)
