#!/usr/bin/env python3
"""
Threshold Probe - Result verification
Compare NPU fp32 output against fp32 golden (PyTorch CPU FP32)
Precision: fp32 rtol=0.0001, atol=0.0001

Special focus: verify that elements where beta*x > threshold correctly
output y=x (linear branch), and elements where beta*x <= threshold
correctly output the softplus result.
"""

import numpy as np
import sys
import os

# FP32 precision requirements (task spec: rtol=0.0001, atol=0.0001)
rtol = 0.0001
atol = 0.0001

# Probe parameters
beta = 1.0
threshold = 10.0

def verify_result(output_path, golden_path, input_path=None):
    """Verify NPU fp32 output against fp32 golden"""
    output = np.fromfile(output_path, dtype=np.float32)
    golden = np.fromfile(golden_path, dtype=np.float32)

    if len(output) != len(golden):
        print(f"Element count mismatch: output {len(output)} vs golden {len(golden)}")
        return False

    count = len(output)

    # Overall comparison
    all_close = np.allclose(output, golden, rtol=rtol, atol=atol)

    max_diff = np.max(np.abs(output - golden))
    mean_diff = np.mean(np.abs(output - golden))

    # Branch-specific analysis if input is available
    if input_path and os.path.exists(input_path):
        x = np.fromfile(input_path, dtype=np.float32)
        beta_x = beta * x
        linear_mask = beta_x > threshold
        softplus_mask = ~linear_mask

        linear_count = np.sum(linear_mask)
        softplus_count = np.sum(softplus_mask)

        if linear_count > 0:
            linear_diff = np.max(np.abs(output[linear_mask] - golden[linear_mask]))
            # For linear branch, output should equal x exactly
            linear_exact = np.max(np.abs(output[linear_mask] - x[linear_mask]))
            print(f"  Linear branch (beta*x > {threshold}): {linear_count} elements")
            print(f"    Max diff vs golden: {linear_diff:.6e}")
            print(f"    Max diff vs x (should be ~0): {linear_exact:.6e}")
        else:
            print(f"  Linear branch: 0 elements (no coverage)")

        if softplus_count > 0:
            softplus_diff = np.max(np.abs(output[softplus_mask] - golden[softplus_mask]))
            print(f"  Softplus branch (beta*x <= {threshold}): {softplus_count} elements")
            print(f"    Max diff vs golden: {softplus_diff:.6e}")
        else:
            print(f"  Softplus branch: 0 elements (no coverage)")

    if all_close:
        print(f"Verification PASSED! Elements: {count}")
        print(f"  Max abs diff: {max_diff:.6e}")
        print(f"  Mean abs diff: {mean_diff:.6e}")
        print(f"  atol={atol}, rtol={rtol}")
        return True
    else:
        diff = np.abs(output - golden)
        mismatches = np.where(diff > atol + rtol * np.abs(golden))[0]
        print(f"Verification FAILED!")
        print(f"  Max abs diff: {max_diff:.6e}, Mean abs diff: {mean_diff:.6e}")
        print(f"  Mismatch count: {len(mismatches)} / {count}")
        print(f"  atol={atol}, rtol={rtol}")
        for idx in mismatches[:10]:
            print(f"  idx={idx}: output={output[idx]:.6f}, golden={golden[idx]:.6f}, diff={diff[idx]:.6e}")
        return False

if __name__ == "__main__":
    output_path = sys.argv[1] if len(sys.argv) > 1 else "output/output.bin"
    golden_path = sys.argv[2] if len(sys.argv) > 2 else "output/golden.bin"
    input_path = sys.argv[3] if len(sys.argv) > 3 else "input/input_x.bin"
    success = verify_result(output_path, golden_path, input_path)
    sys.exit(0 if success else 1)
