#!/usr/bin/env python3
"""
Generate test data for GLU kernel UT
GLU: output = x1 * sigmoid(x2)
"""

import numpy as np
import os

def sigmoid(x):
    """Sigmoid activation function"""
    return 1.0 / (1.0 + np.exp(-x))

def glu_golden(x):
    """
    GLU golden reference implementation
    Input: [batch, 2*hidden_size]
    Output: [batch, hidden_size]
    """
    # Split input into two halves
    split_dim = x.shape[-1] // 2
    x1 = x[..., :split_dim]
    x2 = x[..., split_dim:]

    # GLU: x1 * sigmoid(x2)
    return x1 * sigmoid(x2)

def generate_test_data(batch, hidden_size, output_dir=".", dtype=np.float16):
    """Generate test data for GLU operator"""

    # Create output directories
    input_dir = os.path.join(output_dir, "input")
    output_dir_path = os.path.join(output_dir, "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir_path, exist_ok=True)

    # Generate input data
    input_shape = (batch, 2 * hidden_size)
    x = np.random.randn(*input_shape).astype(dtype)

    # Compute golden output
    golden = glu_golden(x).astype(dtype)

    # Save to binary files
    input_file = os.path.join(input_dir, "input.bin")
    golden_file = os.path.join(output_dir_path, "golden.bin")

    x.tofile(input_file)
    golden.tofile(golden_file)

    print(f"✓ Generated test data:")
    print(f"  Input shape: {input_shape}")
    print(f"  Output shape: {golden.shape}")
    print(f"  Input file: {input_file}")
    print(f"  Golden file: {golden_file}")
    print(f"  Data type: {dtype}")
    print(f"  Input range: [{x.min():.4f}, {x.max():.4f}]")
    print(f"  Output range: [{golden.min():.4f}, {golden.max():.4f}]")

if __name__ == "__main__":
    # Test configuration
    batch = 8
    hidden_size = 512

    print("=== GLU Kernel UT - Data Generation ===")
    generate_test_data(batch, hidden_size)
