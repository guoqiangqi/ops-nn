#!/usr/bin/env python3

import sys
import numpy as np


def dtype_for(name):
    if name == "float32":
        return np.float32
    if name == "float16":
        return np.float16
    if name == "bfloat16":
        import ml_dtypes
        return ml_dtypes.bfloat16
    raise ValueError(f"unsupported dtype: {name}")


def main():
    name, dtype_name = sys.argv[1:]
    dtype = dtype_for(dtype_name)
    actual = np.fromfile(f"{name}_out.bin", dtype=dtype).astype(np.float32)
    expected = np.fromfile(f"{name}_golden.bin", dtype=dtype).astype(np.float32)
    if actual.shape != expected.shape or not np.array_equal(actual, expected, equal_nan=True):
        print(f"FAILED: {name}: actual={actual}, expected={expected}")
        return 1
    print(f"PASSED: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
