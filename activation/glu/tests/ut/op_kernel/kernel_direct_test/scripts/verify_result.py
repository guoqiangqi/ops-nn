#!/usr/bin/env python3
"""
Verify GLU kernel output against golden reference
"""

import numpy as np
import sys
import os

def compare_results(output_file, golden_file, rtol=1e-3, atol=1e-4, dtype=np.float16):
    """Compare kernel output with golden reference"""

    if not os.path.exists(output_file):
        print(f"✗ Output file not found: {output_file}")
        return False

    if not os.path.exists(golden_file):
        print(f"✗ Golden file not found: {golden_file}")
        return False

    # Load data
    output = np.fromfile(output_file, dtype=dtype)
    golden = np.fromfile(golden_file, dtype=dtype)

    # Check shape
    if output.shape != golden.shape:
        print(f"✗ Shape mismatch:")
        print(f"  Output shape: {output.shape}")
        print(f"  Golden shape: {golden.shape}")
        return False

    # Compute errors
    abs_diff = np.abs(output - golden)
    rel_diff = abs_diff / (np.abs(golden) + 1e-8)

    max_abs_err = np.max(abs_diff)
    max_rel_err = np.max(rel_diff)
    mean_abs_err = np.mean(abs_diff)
    mean_rel_err = np.mean(rel_diff)

    # Check tolerance
    abs_pass = np.all(abs_diff <= atol)
    rel_pass = np.all(rel_diff <= rtol)

    print("=== GLU Kernel UT - Verification Results ===")
    print(f"Shape: {output.shape}")
    print(f"Data type: {dtype}")
    print(f"\nError Statistics:")
    print(f"  Max absolute error: {max_abs_err:.6e}")
    print(f"  Max relative error: {max_rel_err:.6e}")
    print(f"  Mean absolute error: {mean_abs_err:.6e}")
    print(f"  Mean relative error: {mean_rel_err:.6e}")
    print(f"\nTolerance:")
    print(f"  rtol: {rtol}")
    print(f"  atol: {atol}")
    print(f"\nResults:")
    print(f"  Absolute error check: {'✓ PASS' if abs_pass else '✗ FAIL'}")
    print(f"  Relative error check: {'✓ PASS' if rel_pass else '✗ FAIL'}")

    # Show sample values
    print(f"\nSample values (first 5):")
    for i in range(min(5, len(output))):
        print(f"  [{i}] Output: {output[i]:.6f}, Golden: {golden[i]:.6f}, Diff: {abs_diff[i]:.6e}")

    # Overall result
    passed = abs_pass or rel_pass
    if passed:
        print(f"\n{'='*50}")
        print("✓ VERIFICATION PASSED")
        print(f"{'='*50}")
    else:
        print(f"\n{'='*50}")
        print("✗ VERIFICATION FAILED")
        print(f"{'='*50}")

        # Show worst cases
        worst_indices = np.argsort(abs_diff)[-5:][::-1]
        print(f"\nWorst 5 errors:")
        for idx in worst_indices:
            print(f"  [{idx}] Output: {output[idx]:.6f}, Golden: {golden[idx]:.6f}, "
                  f"Abs: {abs_diff[idx]:.6e}, Rel: {rel_diff[idx]:.6e}")

    return passed

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 verify_result.py <output_file> <golden_file>")
        sys.exit(1)

    output_file = sys.argv[1]
    golden_file = sys.argv[2]

    passed = compare_results(output_file, golden_file)
    sys.exit(0 if passed else 1)
