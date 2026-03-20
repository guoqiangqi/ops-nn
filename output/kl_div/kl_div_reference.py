import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    """
    Model that performs KL divergence loss.
    """
    def __init__(self, reduction: str = 'none'):
        """
        Initializes the KL divergence model.

        Args:
            reduction (str, optional): Specifies the reduction to apply to the output.
                Defaults to 'none'.
        """
        super(Model, self).__init__()
        self.reduction = reduction
    
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Applies KL divergence loss between input (log probabilities) and target (probabilities).
        Formula: target * (log(target) - input)

        Args:
            input (torch.Tensor): Input tensor of log probabilities, shape [batch_size, num_classes].
            target (torch.Tensor): Target tensor of probabilities, same shape as input.

        Returns:
            torch.Tensor: Output tensor with KL divergence, same shape as input.
        """
        return F.kl_div(input, target, reduction=self.reduction)

batch_size = 32
num_classes = 10

def get_inputs():
    # input is log probabilities
    input = torch.randn(batch_size, num_classes)
    # target is probabilities (softmax of random values)
    target = torch.softmax(torch.randn(batch_size, num_classes), dim=-1)
    return [input, target]

def get_init_inputs():
    return ['none']  # Provide reduction value for initialization
