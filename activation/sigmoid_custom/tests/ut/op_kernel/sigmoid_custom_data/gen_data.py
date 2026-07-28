"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under CANN Open Software License Agreement Version 2.0.
"""

import os
import numpy as np
import argparse

np.random.seed(42)

SUPPORTED_DTYPES = {
    "float": np.float32,
    "float16": np.float16,
    "bfloat16": None,
    "int8": np.int8,
    "uint8": np.uint8,
}


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float32)))


def gen_golden_data(shape, case_name, dtype_str):
    np_dtype = SUPPORTED_DTYPES.get(dtype_str)
    if np_dtype is None and dtype_str == "bfloat16":
        src_gm = np.random.randint(-5, 5, shape).astype(np.float32)
        golden = sigmoid_np(src_gm).astype(np.float32)
        np_dtype = np.float32
    else:
        src_gm = np.random.randint(-5, 5, shape).astype(np_dtype)
        golden = sigmoid_np(src_gm).astype(np_dtype)

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sigmoid_custom_data")
    os.makedirs(data_dir, exist_ok=True)

    src_gm.tofile(os.path.join(data_dir, f"input_{case_name}.bin"))
    golden.tofile(os.path.join(data_dir, f"golden_{case_name}.bin"))
    print(f"Generated data for {case_name}: shape={shape}, dtype={dtype_str}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", nargs="*", type=int, default=[8, 2048])
    parser.add_argument("--case-name", type=str, default="fp32_8x2048")
    parser.add_argument("--dtype", type=str, default="float")
    args = parser.parse_args()
    gen_golden_data(args.shape, args.case_name, args.dtype)
