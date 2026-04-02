"""
SoftplusV2 Golden Reference Computation

Generates expected (golden) outputs using PyTorch CPU FP32 computation.
This module is the single source of truth for expected values.
"""
import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def softplus_v2_golden_pytorch(x_np: np.ndarray, beta: float, threshold: float) -> np.ndarray:
    """
    Compute SoftplusV2 golden reference using PyTorch CPU FP32.

    Formula:
        y_i = (1/beta) * ln(1 + exp(beta * x_i))   when beta * x_i <= threshold
        y_i = x_i                                     when beta * x_i > threshold

    Args:
        x_np: Input numpy array (any dtype, will be cast to fp32 for golden).
        beta: Scaling factor (must not be 0).
        threshold: Linearization threshold.

    Returns:
        Golden output as numpy array in fp32.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for golden computation. Install with: pip install torch")

    # Always compute golden in FP32
    x_tensor = torch.tensor(x_np, dtype=torch.float32)
    # Use PyTorch's built-in Softplus with beta and threshold
    result = torch.nn.functional.softplus(x_tensor, beta=beta, threshold=threshold)
    return result.numpy()


def softplus_v2_golden_numpy(x_np: np.ndarray, beta: float, threshold: float) -> np.ndarray:
    """
    Compute SoftplusV2 golden reference using pure NumPy FP32.

    Fallback when PyTorch is not available. Uses the same formula.

    Args:
        x_np: Input numpy array (any dtype, will be cast to fp64 for computation).
        beta: Scaling factor (must not be 0).
        threshold: Linearization threshold.

    Returns:
        Golden output as numpy array in fp32.
    """
    x = x_np.astype(np.float64)
    beta_x = beta * x

    # Softplus branch: (1/beta) * ln(1 + exp(beta*x))
    # Use stable computation to avoid overflow
    softplus_result = np.where(
        beta_x > 20.0,
        beta_x / beta,  # For large beta*x, ln(1+exp(beta*x)) ~ beta*x
        np.log1p(np.exp(np.clip(beta_x, -500, 500))) / beta,
    )

    # Threshold branch: y = x when beta*x > threshold
    result = np.where(beta_x > threshold, x, softplus_result)
    return result.astype(np.float32)


def compute_golden(x_np: np.ndarray, beta: float, threshold: float) -> np.ndarray:
    """
    Compute golden reference, preferring PyTorch, falling back to NumPy.

    Args:
        x_np: Input numpy array.
        beta: Scaling factor.
        threshold: Linearization threshold.

    Returns:
        Golden output as numpy fp32 array.
    """
    if HAS_TORCH:
        return softplus_v2_golden_pytorch(x_np, beta, threshold)
    else:
        return softplus_v2_golden_numpy(x_np, beta, threshold)
