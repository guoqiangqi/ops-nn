import torch
import torch.nn as nn


def module_fn(x: torch.Tensor, diagonal: int = 0) -> torch.Tensor:
    """
    Functional implementation of diag operation.
    
    If input is 1-D, creates a 2-D diagonal matrix.
    If input is 2-D, extracts diagonal elements.

    Args:
        x (torch.Tensor): Input tensor. Can be 1-D or 2-D.
        diagonal (int, optional): The diagonal to use. 0 for main diagonal,
            positive values for upper diagonals, negative for lower diagonals.

    Returns:
        torch.Tensor: If input is 1-D, returns 2-D diagonal matrix.
                     If input is 2-D, returns 1-D diagonal elements.
    """
    return torch.diag(x, diagonal=diagonal)


class Model(nn.Module):
    """
    Simple model that performs diag operation.
    If input is 1-D, creates a 2-D diagonal matrix.
    If input is 2-D, extracts diagonal elements.
    """
    def __init__(self, diagonal: int = 0):
        """
        Initializes the diag model.

        Args:
            diagonal (int, optional): The diagonal to use. 0 for main diagonal,
                positive values for upper diagonals, negative for lower diagonals.
                Defaults to 0.
        """
        super(Model, self).__init__()
        self.diagonal = diagonal
    
    def forward(self, x: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Applies diag operation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor. Can be 1-D or 2-D.

        Returns:
            torch.Tensor: If input is 1-D, returns 2-D diagonal matrix.
                         If input is 2-D, returns 1-D diagonal elements.
        """
        return fn(x, self.diagonal)


def get_inputs():
    """Generate input tensors for testing (1-D case to create diagonal matrix)."""
    x = torch.rand(4)
    return [x]


def get_init_inputs():
    """Return initialization parameters."""
    return [0]  # diagonal=0
