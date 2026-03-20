import torch
import torch.nn as nn
import torch.nn.functional as F


def module_fn(grad_output: torch.Tensor, indices: torch.Tensor, num_weights: int, padding_idx: int = -1, scale_grad_by_freq: bool = False) -> torch.Tensor:
    """
    Functional implementation of embedding sparse backward.

    Args:
        grad_output (torch.Tensor): Gradient from output, shape [N, embedding_dim].
        indices (torch.Tensor): Indices used for lookup, shape [N].
        num_weights (int): Total number of rows in the embedding weight matrix.
        padding_idx (int): Index to be treated as padding (-1 means no padding).
        scale_grad_by_freq (bool): Whether to scale gradients by frequency.

    Returns:
        torch.Tensor: Sparse gradient for embedding weights, shape [num_weights, embedding_dim].
    """
    N, embedding_dim = grad_output.shape
    
    # Initialize gradient for all weights
    grad_weight = torch.zeros(num_weights, embedding_dim, dtype=grad_output.dtype, device=grad_output.device)
    
    # Compute scaling factors if needed
    if scale_grad_by_freq:
        # Count frequency of each index
        counts = torch.bincount(indices, minlength=num_weights).float()
        # Scale by inverse frequency
        scale = counts[indices].reciprocal()
        scale = scale.unsqueeze(1).expand_as(grad_output)
        scaled_grad = grad_output * scale
    else:
        scaled_grad = grad_output
    
    # Accumulate gradients at specified indices
    grad_weight.index_add_(0, indices, scaled_grad)
    
    # Zero out padding index if specified
    if padding_idx >= 0:
        grad_weight[padding_idx].zero_()
    
    return grad_weight


class Model(nn.Module):
    """
    Model that computes sparse backward for embedding layer.
    """
    def __init__(self, num_weights: int = 50000, padding_idx: int = -1, scale_grad_by_freq: bool = False):
        """
        Initializes the embedding sparse backward model.

        Args:
            num_weights (int): Total number of rows in the embedding weight matrix.
            padding_idx (int): Index to be treated as padding (-1 means no padding).
            scale_grad_by_freq (bool): Whether to scale gradients by frequency.
        """
        super(Model, self).__init__()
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


# Configuration
batch_size = 256
embedding_dim = 768
num_weights = 50000

# Sample indices (valid range: 0 to num_weights-1)
sample_indices = torch.randint(0, num_weights, (batch_size,))

def get_inputs():
    grad_output = torch.rand(batch_size, embedding_dim)
    indices = sample_indices.clone()
    return [grad_output, indices]

def get_init_inputs():
    return [num_weights, -1, False]
