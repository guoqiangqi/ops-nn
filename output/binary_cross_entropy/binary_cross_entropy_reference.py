import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    """
    Model that performs Binary Cross Entropy loss computation.
    """
    def __init__(self, reduction: str = "mean"):
        """
        Initializes the Binary Cross Entropy model.

        Args:
            reduction (str, optional): Specifies the reduction to apply to the output.
                Can be 'none', 'mean', or 'sum'. Defaults to 'mean'.
        """
        super(Model, self).__init__()
        self.reduction = reduction
    
    def forward(self, self_tensor: torch.Tensor, target: torch.Tensor, weight: torch.Tensor = None) -> torch.Tensor:
        """
        Computes Binary Cross Entropy loss.

        Args:
            self_tensor (torch.Tensor): Input tensor of shape [N, *] with values in [0, 1].
            target (torch.Tensor): Target tensor of the same shape as self_tensor with values in [0, 1].
            weight (torch.Tensor, optional): Manual weight tensor of the same shape as self_tensor.

        Returns:
            torch.Tensor: Output tensor containing the loss value(s).
        """
        return F.binary_cross_entropy(self_tensor, target, weight=weight, reduction=self.reduction)

batch_size = 32
num_classes = 10

def get_inputs():
    # Input values should be in range [0, 1] for BCE
    self_tensor = torch.rand(batch_size, num_classes)
    # Target values should be in range [0, 1]
    target = torch.rand(batch_size, num_classes)
    # Optional weight tensor
    weight = torch.rand(batch_size, num_classes)
    return [self_tensor, target, weight]

def get_init_inputs():
    return ["mean"]  # Provide reduction value for initialization
