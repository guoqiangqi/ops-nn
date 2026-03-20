import torch
import torch.nn as nn
import torch_npu
import custom_ops_lib


def module_fn(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    num_weights: int,
    padding_idx: int = -1,
    scale_grad_by_freq: bool = False
) -> torch.Tensor:
    return custom_ops_lib.embedding_sparse_backward_custom(
        grad_output, indices, num_weights, padding_idx, scale_grad_by_freq
    )


class ModelNew(nn.Module):
    """
    Model that computes sparse backward for embedding layer using custom Ascend operator.
    """

    def __init__(self, num_weights: int = 50000, padding_idx: int = -1, scale_grad_by_freq: bool = False):
        """
        Initializes the embedding sparse backward model.

        Args:
            num_weights (int): Total number of rows in the embedding weight matrix.
            padding_idx (int): Index to be treated as padding (-1 means no padding).
            scale_grad_by_freq (bool): Whether to scale gradients by frequency.
        """
        super(ModelNew, self).__init__()
        self.num_weights = num_weights
        self.padding_idx = padding_idx
        self.scale_grad_by_freq = scale_grad_by_freq

    def forward(self, grad_output: torch.Tensor, indices: torch.Tensor, fn=module_fn) -> torch.Tensor:
        """
        Computes sparse gradient with respect to embedding weights.

        Args:
            grad_output (torch.Tensor): Gradient from output, shape [N, embedding_dim].
            indices (torch.Tensor): Indices used for lookup, shape [N].

        Returns:
            torch.Tensor: Sparse gradient for embedding weights, shape [num_weights, embedding_dim].
        """
        return fn(grad_output, indices, self.num_weights, self.padding_idx, self.scale_grad_by_freq)
