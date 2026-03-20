import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
import custom_ops_lib

class ModelNew(nn.Module):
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
        super(ModelNew, self).__init__()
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
        return custom_ops_lib.mse_loss_custom(input, target)
