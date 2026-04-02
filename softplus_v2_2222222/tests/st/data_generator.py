"""
SoftplusV2 Test Data Generator

Generates input test data based on test case specifications.
Handles special values (inf, -inf, nan), dtype-specific ranges,
and provides utilities for saving/loading test data.
"""
import math
import os
from typing import List, Tuple

import numpy as np

from test_case_loader import TestCase

# Dtype mapping from CSV names to numpy dtypes
DTYPE_MAP = {
    "fp16": np.float16,
    "fp32": np.float32,
    "bf16": "bfloat16",  # Special handling needed
}


def _create_bfloat16_array(data: np.ndarray) -> np.ndarray:
    """
    Create bfloat16 data by truncating fp32 mantissa bits.
    NumPy does not natively support bfloat16, so we store as uint16.
    For golden computation, we always use fp32.
    """
    fp32_data = data.astype(np.float32)
    # Truncate lower 16 bits of mantissa to simulate bfloat16
    int_view = fp32_data.view(np.uint32)
    int_view &= np.uint32(0xFFFF0000)
    return fp32_data


def generate_input_data(test_case: TestCase, seed: int = None) -> np.ndarray:
    """
    Generate input data for a test case.

    Args:
        test_case: TestCase with shape, range, dtype info.
        seed: Optional random seed for reproducibility.

    Returns:
        NumPy array with the specified shape and value range.
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState(42)

    shape = test_case.input_shape
    low, high = test_case.input_range

    # Handle special value ranges
    if math.isinf(low) and math.isinf(high):
        if low > 0:
            # All inf
            data = np.full(shape, np.inf, dtype=np.float32)
        elif low < 0 and high < 0:
            # All -inf
            data = np.full(shape, -np.inf, dtype=np.float32)
        else:
            # Mix of -inf and inf
            data = rng.choice([-np.inf, np.inf], size=shape).astype(np.float32)
    elif math.isnan(low) or math.isnan(high):
        data = np.full(shape, np.nan, dtype=np.float32)
    elif low == high:
        data = np.full(shape, low, dtype=np.float32)
    else:
        data = rng.uniform(low, high, size=shape).astype(np.float32)

    # Cast to target dtype for input (golden always uses fp32)
    target_dtype = test_case.input_dtype
    if target_dtype == "fp16":
        data = data.astype(np.float16).astype(np.float32)  # Simulate fp16 precision
    elif target_dtype == "bf16":
        data = _create_bfloat16_array(data)
    # fp32 stays as is

    return data


def save_test_data(data: np.ndarray, path: str):
    """Save test data to binary file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data.tofile(path)


def load_test_data(path: str, dtype: np.dtype, shape: List[int]) -> np.ndarray:
    """Load test data from binary file."""
    data = np.fromfile(path, dtype=dtype)
    return data.reshape(shape)
