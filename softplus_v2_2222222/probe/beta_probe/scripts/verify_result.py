#!/usr/bin/env python3
"""
SoftplusV2 Beta Probe - 结果验证脚本
FP32 精度要求：rtol=0.0001, atol=0.0001 (双万分之一)
"""

import numpy as np
import sys

dtype = np.float32
rtol = 0.0001  # fp32 双万分之一
atol = 0.0001  # fp32 双万分之一

def verify_result(output_path, golden_path):
    output = np.fromfile(output_path, dtype=dtype)
    golden = np.fromfile(golden_path, dtype=dtype)

    if output.shape != golden.shape:
        print(f"Shape mismatch: output {output.shape} vs golden {golden.shape}")
        return False

    if output.size == 0:
        print("Empty output!")
        return False

    max_abs_diff = np.max(np.abs(output - golden))
    mean_abs_diff = np.mean(np.abs(output - golden))

    # Check for NaN/Inf
    nan_count = np.sum(np.isnan(output))
    inf_count = np.sum(np.isinf(output))
    if nan_count > 0 or inf_count > 0:
        print(f"FAILED: output contains {nan_count} NaN, {inf_count} Inf")
        return False

    if np.allclose(output, golden, rtol=rtol, atol=atol):
        print(f"Verification PASSED! Shape: {output.shape}")
        print(f"  Max abs diff: {max_abs_diff:.8f}")
        print(f"  Mean abs diff: {mean_abs_diff:.8f}")
        print(f"  Output range: [{output.min():.6f}, {output.max():.6f}]")
        print(f"  Golden range: [{golden.min():.6f}, {golden.max():.6f}]")
        return True
    else:
        diff = np.abs(output - golden)
        rel_diff = diff / (np.abs(golden) + 1e-10)
        print(f"Verification FAILED!")
        print(f"  Max abs diff: {max_abs_diff:.8f}")
        print(f"  Mean abs diff: {mean_abs_diff:.8f}")
        print(f"  Max rel diff: {np.max(rel_diff):.8f}")
        mismatches = np.where(diff > atol + rtol * np.abs(golden))[0]
        print(f"  Mismatch count: {len(mismatches)} / {len(golden)}")
        if len(mismatches) > 0:
            for i in range(min(5, len(mismatches))):
                idx = mismatches[i]
                print(f"  Mismatch at index {idx}: output={output[idx]:.8f}, golden={golden[idx]:.8f}, diff={diff[idx]:.8f}")
        return False

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python verify_result.py <output.bin> <golden.bin>")
        sys.exit(1)

    success = verify_result(sys.argv[1], sys.argv[2])
    sys.exit(0 if success else 1)
