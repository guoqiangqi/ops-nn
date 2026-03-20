import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    """
    Model that performs L1 loss (Mean Absolute Error) between input and target.
    """
    def __init__(self):
        """
        Initializes the L1 Loss model.
        """
        super(Model, self).__init__()
    
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Applies L1 loss between input and target tensors.

        Args:
            input (torch.Tensor): Input tensor of any shape.
            target (torch.Tensor): Target tensor of the same shape as input.

        Returns:
            torch.Tensor: Scalar tensor containing the mean of absolute differences.
        """
        return F.l1_loss(input, target)

batch_size = 64
features = 128

def get_inputs():
    input = torch.rand(batch_size, features)
    target = torch.rand(batch_size, features)
    return [input, target]

def get_init_inputs():
    return []
