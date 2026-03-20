import torch
import torch.nn as nn
import torch.nn.functional as F


def module_fn(self_tensor: torch.Tensor, target: torch.Tensor, weight: torch.Tensor = None, reduction: str = "mean") -> torch.Tensor:
    """
    Functional implementation of Binary Cross Entropy loss.

    Args:
        self_tensor (torch.Tensor): Input tensor with values in [0, 1].
        target (torch.Tensor): Target tensor with values in [0, 1].
        weight (torch.Tensor, optional): Manual weight tensor.
        reduction (str, optional): Specifies the reduction to apply to the output.
            Can be 'none', 'mean', or 'sum'. Defaults to 'mean'.

    Returns:
        torch.Tensor: Binary cross entropy loss.
    """
    # Clamp input to avoid log(0)
    self_tensor = torch.clamp(self_tensor, min=1e-7, max=1 - 1e-7)
    
    # Compute BCE: -[target*log(input) + (1-target)*log(1-input)]
    loss = -(target * torch.log(self_tensor) + (1 - target) * torch.log(1 - self_tensor))
    
    # Apply weight if provided
    if weight is not None:
        loss = loss * weight
    
    # Apply reduction
    if reduction == "mean":
        return torch.mean(loss)
    elif reduction == "sum":
        return torch.sum(loss)
    else:  # reduction == "none"
        return loss


class Model(nn.Module):
    """
    A model that computes Binary Cross Entropy loss.

    Parameters:
        reduction (str): Specifies the reduction to apply to the output.
    """
    def __init__(self, reduction: str = "mean"):
        super(Model, self).__init__()
        self.reduction = reduction

    def forward(self, self_tensor, target, weight=None, fn=module_fn):
        return fn(self_tensor, target, weight, self.reduction)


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
