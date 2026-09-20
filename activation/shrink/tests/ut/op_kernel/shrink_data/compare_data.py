#!/usr/bin/env python3
"""Compare the Shrink kernel UT output against the golden bin file."""

import sys

import numpy as np


def dtype_for(name):
    if name == "float32":
        return np.float32
    if name == "float16":
        return np.float16
    raise ValueError(f"unsupported dtype: {name}")


def main():
    name, dtype_name = sys.argv[1:3]
    dtype = dtype_for(dtype_name)
    actual = np.fromfile(f"{name}_out.bin", dtype=dtype).astype(np.float32)
    expected = np.fromfile(f"{name}_golden.bin", dtype=dtype).astype(np.float32)
    if actual.shape != expected.shape or not np.array_equal(actual, expected, equal_nan=True):
        max_err = np.nanmax(np.abs(actual - expected)) if actual.shape == expected.shape else float("inf")
        print(f"FAILED: {name}: max_abs_err={max_err}")
        bad = np.flatnonzero(~(actual == expected))
        for idx in bad[:8]:
            print(f"  index {idx}: actual={actual[idx]}, expected={expected[idx]}")
        return 1
    print(f"PASSED: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
