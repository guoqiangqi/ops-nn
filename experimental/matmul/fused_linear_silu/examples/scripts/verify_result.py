#!/usr/bin/env python3

import sys
from pathlib import Path

import numpy as np


def from_bf16_bits(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: verify_result.py ACTUAL GOLDEN")
        return 2

    actual_path = Path(sys.argv[1])
    golden_path = Path(sys.argv[2])
    actual = from_bf16_bits(np.fromfile(actual_path, dtype=np.uint16))
    golden = from_bf16_bits(np.fromfile(golden_path, dtype=np.uint16))
    if actual.shape != golden.shape:
        print(f"shape mismatch: actual={actual.shape}, golden={golden.shape}")
        return 1

    diff = np.abs(actual - golden)
    max_abs = float(diff.max()) if diff.size else 0.0
    max_rel = float((diff / np.maximum(np.abs(golden), 1e-3)).max()) if diff.size else 0.0
    print(f"max_abs_error={max_abs:.6f}, max_rel_error={max_rel:.6f}")
    if not np.allclose(actual, golden, rtol=2e-2, atol=2e-2):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
