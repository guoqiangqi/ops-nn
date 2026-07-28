"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under CANN Open Software License Agreement Version 2.0.
"""

import sys
import numpy as np

RELATIVE_TOL = 1e-6
ABSOLUTE_TOL = 1e-9
ERROR_TOL = 1e-3

DTYPE_MAP = {
    "float": np.float32,
    "float16": np.float16,
    "int8": np.int8,
    "uint8": np.uint8,
}


def compare_result(output_path, golden_path, dtype_str):
    np_dtype = DTYPE_MAP.get(dtype_str, np.float32)
    output = np.fromfile(output_path, dtype=np_dtype).reshape(-1).astype(np.float64)
    golden = np.fromfile(golden_path, dtype=np_dtype).reshape(-1).astype(np.float64)

    diff_results = np.isclose(output, golden, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL, equal_nan=True)
    diff_indexes = np.where(diff_results == False)[0]

    for idx in range(min(len(diff_indexes), 100)):
        real_idx = diff_indexes[idx]
        print("data index: %06d, expected: %-.9f, actual: %-.9f, rdiff: %-.6f" % (
            real_idx, golden[real_idx], output[real_idx],
            abs(output[real_idx] - golden[real_idx]) / max(abs(golden[real_idx]), 1e-12)))

    error_ratio = float(diff_indexes.size) / golden.size
    print("error ratio: %.4f, tolerance: %.4f" % (error_ratio, ERROR_TOL))

    if error_ratio <= ERROR_TOL:
        print("test pass!")
        return True
    else:
        print("test failed!")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python compare_data.py <output.bin> <golden.bin> <dtype>")
        sys.exit(1)
    try:
        result = compare_result(sys.argv[1], sys.argv[2], sys.argv[3])
        sys.exit(0 if result else 1)
    except Exception as e:
        print(e)
        sys.exit(1)
