#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate minimal test data for relu_v3 kernel UT.
"""

from pathlib import Path
import numpy as np


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    x = np.array([-3, -1, 0, 1, 5, -7, 8, 0], dtype=np.float16)
    y = np.maximum(x, 0).astype(np.float16)
    mask = (x > 0).astype(np.uint8)
    np.tile(x, 32).tofile(out_dir / "x_fp16.bin")     # 256 elems
    np.tile(y, 32).tofile(out_dir / "y_fp16_ref.bin") # 256 elems
    np.tile(mask, 32).tofile(out_dir / "mask_ref_u8.bin")
    print("generated relu_v3 UT data under", out_dir)


if __name__ == "__main__":
    main()
