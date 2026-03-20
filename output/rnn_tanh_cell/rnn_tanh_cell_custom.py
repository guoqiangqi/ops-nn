import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib

def module_fn(input: torch.Tensor, hx: torch.Tensor) -> torch.Tensor:
    return custom_ops_lib.rnn_tanh_cell_custom(input, hx)

class ModelNew(nn.Module):

    def __init__(self, hidden_size: int):
        """
        Initializes the RNN tanh cell.

        Args:
            hidden_size (int): Size of hidden state
        """
        super(ModelNew, self).__init__()
        self.hidden_size = hidden_size

    def forward(self, input: torch.Tensor, hx: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Applies RNN tanh cell computation.

        Args:
            input (torch.Tensor): Input tensor of shape (batch, hidden_size)
            hx (torch.Tensor): Hidden state tensor of shape (batch, hidden_size)
            fn: Function to apply (defaults to module_fn)

        Returns:
            torch.Tensor: New hidden state tensor of shape (batch, hidden_size)
        """
        return fn(input, hx)
