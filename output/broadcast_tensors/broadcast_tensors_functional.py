import torch
import torch.nn as nn
from typing import List


def module_fn(*tensors: torch.Tensor) -> List[torch.Tensor]:
    """
    Functional implementation of broadcast_tensors.

    Args:
        *tensors: Variable number of input tensors to broadcast.

    Returns:
        List[torch.Tensor]: List of broadcasted tensors with common shape.
    """
    return torch.broadcast_tensors(*tensors)


class Model(nn.Module):
    """
    Model that broadcasts a list of tensors to a common shape following NumPy broadcasting rules.
    """
    def __init__(self):
        """
        Initializes the broadcast_tensors model.
        """
        super(Model, self).__init__()
    
    def forward(self, *tensors: torch.Tensor, fn=module_fn) -> List[torch.Tensor]:
        """
        Broadcasts input tensors to a common shape.

        Args:
            *tensors: Variable number of input tensors to broadcast.

        Returns:
            List[torch.Tensor]: List of broadcasted tensors with common shape.
        """
        return fn(*tensors)

def get_inputs():
    # Create input tensors with different but broadcastable shapes
    # Example: (3, 1) and (1, 4) broadcast to (3, 4)
    x1 = torch.rand(3, 1)
    x2 = torch.rand(1, 4)
    x3 = torch.rand(3, 4)  # Already matching shape
    return [x1, x2, x3]

def get_init_inputs():
    return []  # No initialization parameters needed
