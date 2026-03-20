import torch
import torch.nn as nn
import torch.nn.functional as F


def module_fn(input: torch.Tensor, hx: torch.Tensor) -> torch.Tensor:
    """
    Simplified RNN tanh cell functional implementation.
    Computes: hy = tanh(input + hx)
    
    Args:
        input: Input tensor of shape (batch, hidden_size)
        hx: Hidden state tensor of shape (batch, hidden_size)
    
    Returns:
        New hidden state tensor of shape (batch, hidden_size)
    """
    return torch.tanh(input + hx)


class Model(nn.Module):
    """
    Simplified RNN cell with tanh activation.
    Computes: hy = tanh(input + hx)
    """
    def __init__(self, hidden_size: int):
        """
        Initializes the RNN tanh cell.

        Args:
            hidden_size (int): Size of hidden state
        """
        super(Model, self).__init__()
        self.hidden_size = hidden_size
    
    def forward(self, input: torch.Tensor, hx: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Applies RNN tanh cell computation.

        Args:
            input (torch.Tensor): Input tensor of shape (batch, hidden_size)
            hx (torch.Tensor): Hidden state tensor of shape (batch, hidden_size)
            fn: The functional implementation to use

        Returns:
            torch.Tensor: New hidden state tensor of shape (batch, hidden_size)
        """
        return fn(input, hx)


batch_size = 32
hidden_size = 512


def get_inputs():
    input = torch.rand(batch_size, hidden_size)
    hx = torch.rand(batch_size, hidden_size)
    return [input, hx]


def get_init_inputs():
    return [hidden_size]
