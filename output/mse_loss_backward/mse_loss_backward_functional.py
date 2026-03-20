import torch
import torch.nn as nn
import torch.nn.functional as F


def module_fn(grad_output: torch.Tensor, input: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """
    Functional implementation of MSE loss backward pass.

    Computes the gradient of MSE loss with respect to the input.
    MSE loss: loss = mean((input - target)^2)
    Gradient: grad_input = 2 * grad_output * (input - target) / reduction_factor

    Args:
        grad_output (torch.Tensor): Gradient from the next layer.
        input (torch.Tensor): Input tensor.
        target (torch.Tensor): Target tensor.
        reduction (str): The reduction mode ('mean', 'sum', or 'none').

    Returns:
        torch.Tensor: Gradient with respect to input.
    """
    diff = input - target
    
    if reduction == "mean":
        reduction_factor = input.numel()
        grad_input = 2 * grad_output * diff / reduction_factor
    elif reduction == "sum":
        grad_input = 2 * grad_output * diff
    else:  # 'none'
        grad_input = 2 * grad_output * diff
    
    return grad_input


class Model(nn.Module):
    """
    A model that computes the gradient of MSE loss with respect to the input.

    Parameters:
        reduction (str): The reduction mode for MSE loss.
    """
    def __init__(self, reduction: str = "mean"):
        super(Model, self).__init__()
        self.reduction = reduction

    def forward(self, grad_output, input, target, fn=module_fn):
        return fn(grad_output, input, target, self.reduction)


batch_size = 32
seq_len = 128

def get_inputs():
    grad_output = torch.rand(batch_size, seq_len)
    input_tensor = torch.rand(batch_size, seq_len)
    target = torch.rand(batch_size, seq_len)
    return [grad_output, input_tensor, target]

def get_init_inputs():
    return ["mean"]  # Provide reduction mode for initialization