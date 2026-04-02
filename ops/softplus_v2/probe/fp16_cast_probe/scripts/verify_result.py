#!/usr/bin/env python3
"""
SoftplusV2 FP16 Cast Probe - 结果验证脚本
"""

import numpy as np
import sys

dtype = np.float16
rtol = 0.001   # fp16 精度要求
atol = 0.001   # fp16 精度要求

def verify_result(output_path, golden_path):
    output = np.fromfile(output_path, dtype=dtype)
    golden = np.fromfile(golden_path, dtype=dtype)

    if output.shape != golden.shape:
        print(f"Shape mismatch: output {output.shape} vs golden {golden.shape}")
        return False

    if np.allclose(output, golden, rtol=rtol, atol=atol):
        print(f"Verification PASSED! Shape: {output.shape}")
        print(f"  Max abs diff: {np.max(np.abs(output.astype(np.float32) - golden.astype(np.float32)))}")
        print(f"  Mean abs diff: {np.mean(np.abs(output.astype(np.float32) - golden.astype(np.float32)))}")
        return True
    else:
        diff = np.abs(output.astype(np.float32) - golden.astype(np.float32))
        print(f"Verification FAILED!")
        print(f"  Max diff: {np.max(diff)}, Mean diff: {np.mean(diff)}")
        mismatches = np.where(diff > atol + rtol * np.abs(golden.astype(np.float32)))[0]
        print(f"  Mismatch count: {len(mismatches)} / {len(golden)}")
        if len(mismatches) > 0:
            idx = mismatches[0]
            print(f"  First mismatch at index {idx}: output={output[idx]}, golden={golden[idx]}, diff={diff[idx]}")
        return False

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python verify_result.py <output.bin> <golden.bin>")
        sys.exit(1)

    success = verify_result(sys.argv[1], sys.argv[2])
    sys.exit(0 if success else 1)
