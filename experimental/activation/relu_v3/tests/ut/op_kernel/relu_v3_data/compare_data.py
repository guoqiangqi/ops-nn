#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare relu_v3 outputs against references.
"""

from pathlib import Path
import numpy as np


def main() -> int:
    data_dir = Path(__file__).resolve().parent
    y_ref = np.fromfile(data_dir / "y_fp16_ref.bin", dtype=np.float16)
    y_out = np.fromfile(data_dir / "y_fp16_out.bin", dtype=np.float16)
    if y_ref.shape != y_out.shape:
        print("shape mismatch:", y_ref.shape, y_out.shape)
        return 1

    ok = np.allclose(y_ref, y_out, atol=1e-3, rtol=1e-3)
    print("y compare:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
