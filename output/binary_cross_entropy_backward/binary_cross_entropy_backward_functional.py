import torch
import torch.nn as nn
import torch.nn.functional as F


def module_fn(grad_output: torch.Tensor, self_tensor: torch.Tensor, target: torch.Tensor, weight: torch.Tensor = None, reduction: str = 'mean') -> torch.Tensor:
    """
    Functional implementation of binary cross entropy backward.

    Computes the gradient of binary cross entropy w.r.t. input.
    The gradient formula is:
    grad_input = grad_output * (self - target) / (self * (1 - self))
    
    If weight is provided, the gradient is multiplied by weight.
    If reduction is 'mean', the gradient is divided by the number of elements.

    Args:
        grad_output (torch.Tensor): Gradient of loss w.r.t. BCE output.
        self_tensor (torch.Tensor): Input tensor (predicted probabilities).
        target (torch.Tensor): Target tensor (ground truth probabilities).
        weight (torch.Tensor, optional): Manual weight for each sample. Default: None.
        reduction (str): Specifies the reduction to apply to the output:
            'none' | 'mean' | 'sum'. Default: 'mean'.

    Returns:
        torch.Tensor: Gradient of loss w.r.t. input.
    """
    # Clamp self to avoid division by zero and log(0)
    eps = 1e-8
    self_clamped = torch.clamp(self_tensor, eps, 1.0 - eps)
    
    # Compute gradient: d(BCE)/d(self) = (self - target) / (self * (1 - self))
    grad_input = (self_clamped - target) / (self_clamped * (1.0 - self_clamped))
    
    # Apply weight if provided
    if weight is not None:
        grad_input = grad_input * weight
    
    # Apply grad_output (chain rule)
    grad_input = grad_input * grad_output
    
    # Apply reduction
    if reduction == 'mean':
        grad_input = grad_input / self_tensor.numel()
    elif reduction == 'sum':
        pass  # No additional operation needed for sum
    # else: 'none' - no reduction
    
    return grad_input


class Model(nn.Module):
    """
    Model that computes the gradient of binary cross entropy loss with respect to input.
    """
    def __init__(self, reduction: str = 'mean'):
        """
        Initializes the BinaryCrossEntropyBackward model.

        Args:
            reduction (str): Specifies the reduction to apply to the output:
                'none' | 'mean' | 'sum'. Default: 'mean'.
        """
        super(Model, self).__init__()
        self.reduction = reduction
    
    def forward(self, grad_output: torch.Tensor, self_tensor: torch.Tensor, target: torch.Tensor, weight: torch.Tensor = None, fn=module_fn) -> torch.Tensor:
        """
        Computes the gradient of binary cross entropy w.r.t. input.

        Args:
            grad_output (torch.Tensor): Gradient of loss w.r.t. BCE output.
            self_tensor (torch.Tensor): Input tensor (predicted probabilities).
            target (torch.Tensor): Target tensor (ground truth probabilities).
            weight (torch.Tensor, optional): Manual weight for each sample. Default: None.
            fn: Functional implementation to use.

        Returns:
            torch.Tensor: Gradient of loss w.r.t. input.
        """
        return fn(grad_output, self_tensor, target, weight, self.reduction)


batch_size = 64
dim = 128

def get_inputs():
    # Generate inputs for binary cross entropy backward
    # self (predictions) should be in range (0, 1)
    self_tensor = torch.rand(batch_size, dim).clamp(1e-7, 1.0 - 1e-7)
    target = torch.rand(batch_size, dim)  # Target can be any value in [0, 1]
    grad_output = torch.ones(batch_size, dim)  # Gradient from upstream
    weight = torch.rand(batch_size, dim)  # Weight tensor
    return [grad_output, self_tensor, target, weight]

def get_init_inputs():
    return ['mean']  # Provide reduction value for initialization
