import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    """
    Model that computes Mean Squared Error (MSE) loss between input and target.
    """
    def __init__(self, reduction: str = 'mean'):
        """
        Initializes the MSE Loss model.

        Args:
            reduction (str, optional): Specifies the reduction to apply to the output.
                'mean': the sum of the output will be divided by the number of elements.
                'sum': the output will be summed.
                'none': no reduction will be applied.
                Defaults to 'mean'.
        """
        super(Model, self).__init__()
        self.reduction = reduction
    
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Computes MSE loss between input and target tensors.

        Args:
            input (torch.Tensor): Input tensor of any shape.
            target (torch.Tensor): Target tensor with the same shape as input.

        Returns:
            torch.Tensor: Scalar tensor containing the MSE loss.
        """
        return F.mse_loss(input, target, reduction=self.reduction)

batch_size = 32
dim = 128

def get_inputs():
    input_tensor = torch.rand(batch_size, dim)
    target_tensor = torch.rand(batch_size, dim)
    return [input_tensor, target_tensor]

def get_init_inputs():
    return ['mean']  # Provide reduction value for initialization
