import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    """
    Margin Ranking Loss model.
    Computes the margin ranking loss between input1 and input2 based on target.
    Formula: loss = max(0, -target * (input1 - input2) + margin)
    """
    def __init__(self, margin: float = 0.0, reduction: str = "mean"):
        """
        Initializes the Margin Ranking Loss model.

        Args:
            margin (float, optional): The margin value. Defaults to 0.0.
            reduction (str, optional): The reduction method. Defaults to "mean".
        """
        super(Model, self).__init__()
        self.margin = margin
        self.reduction = reduction
    
    def forward(self, input1: torch.Tensor, input2: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Applies Margin Ranking Loss to the input tensors.

        Args:
            input1 (torch.Tensor): First input tensor.
            input2 (torch.Tensor): Second input tensor.
            target (torch.Tensor): Target tensor with values 1 or -1.

        Returns:
            torch.Tensor: The computed loss.
        """
        return F.margin_ranking_loss(input1, input2, target, margin=self.margin, reduction=self.reduction)

batch_size = 64
seq_len = 128

def get_inputs():
    input1 = torch.rand(batch_size, seq_len)
    input2 = torch.rand(batch_size, seq_len)
    # Target should be 1 or -1
    target = torch.randint(0, 2, (batch_size, seq_len)).float() * 2 - 1
    return [input1, input2, target]

def get_init_inputs():
    return [0.0, "mean"]  # Provide margin and reduction for initialization
