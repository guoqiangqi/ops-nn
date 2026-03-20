import torch
import torch.nn as nn


def module_fn(x: torch.Tensor, offset: int = 0) -> torch.Tensor:
    """
    Functional implementation of diagflat.

    Args:
        x (torch.Tensor): Input tensor of any shape.
        offset (int): The diagonal to populate. 0 is the main diagonal,
                      positive values are above, negative values are below.

    Returns:
        torch.Tensor: 2-D diagonal matrix with flattened input values on the diagonal.
    """
    return torch.diagflat(x, offset=offset)


class Model(nn.Module):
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
        super(Model, self).__init__()
        self.offset = offset

    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Applies diagflat to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: 2-D diagonal matrix with flattened input values on the diagonal.
        """
        return fn(x, self.offset)

batch_size = 4
inner_dim = 3

def get_inputs():
    x = torch.rand(batch_size, inner_dim)
    return [x]

def get_init_inputs():
    return [0]  # Provide offset value for initialization
