import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    """
    Model that computes the gradient of MSE loss with respect to the input.
    """
    def __init__(self, reduction: str = "mean"):
        """
        Initializes the MSE loss backward model.

        Args:
            reduction (str): The reduction mode for MSE loss ('mean', 'sum', or 'none').
        """
        super(Model, self).__init__()
        self.reduction = reduction
    
    def forward(self, grad_output: torch.Tensor, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Computes the gradient of MSE loss with respect to the input.

        The MSE loss is: loss = mean((input - target)^2)
        The gradient is: grad_input = 2 * grad_output * (input - target) / reduction_factor

        Args:
            grad_output (torch.Tensor): Gradient from the next layer.
            input (torch.Tensor): Input tensor.
            target (torch.Tensor): Target tensor.

        Returns:
            torch.Tensor: Gradient with respect to input.
        """
        diff = input - target
        
        if self.reduction == "mean":
            reduction_factor = input.numel()
            grad_input = 2 * grad_output * diff / reduction_factor
        elif self.reduction == "sum":
            grad_input = 2 * grad_output * diff
        else:  # 'none'
            grad_input = 2 * grad_output * diff
        
        return grad_input

batch_size = 32
seq_len = 128

def get_inputs():
    grad_output = torch.rand(batch_size, seq_len)
    input_tensor = torch.rand(batch_size, seq_len)
    target = torch.rand(batch_size, seq_len)
    return [grad_output, input_tensor, target]

def get_init_inputs():
    return ["mean"]  # Provide reduction mode for initialization