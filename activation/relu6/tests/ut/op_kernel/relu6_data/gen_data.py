#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import numpy as np


SPECIAL_FLOAT_VALUES = np.array(
    [-np.inf, -7.0, -0.0, 0.0, 3.0, 6.0, 7.0, np.inf, np.nan], dtype=np.float32
)


def relu6_fp32(x):
    return np.where(x < 0, np.float32(0), np.where(x > 6, np.float32(6), x))

def relu6_int32(x):
    return np.minimum(np.maximum(x, 0), 6)


def inject_special_values(data):
    count = min(data.size, SPECIAL_FLOAT_VALUES.size)
    data.reshape(-1)[:count] = SPECIAL_FLOAT_VALUES[:count]


def gen_golden_data_simple(shape_str, dtype):
    np.random.seed(42)
    dtype_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "bfloat16": None,
    }
    np_dtype = dtype_dict[dtype]

    shape_list = [int(x) for x in shape_str.strip('(').strip(')').split(",")]
    shape = tuple(shape_list)

    if dtype == "bfloat16":
        import ml_dtypes
        data_x = np.random.uniform(-10, 10, shape).astype(np.float32)
        inject_special_values(data_x)
        data_x_bf16 = data_x.astype(ml_dtypes.bfloat16)
        golden = relu6_fp32(data_x_bf16.astype(np.float32))
        golden_bf16 = golden.astype(ml_dtypes.bfloat16)
        data_x_bf16.tofile("./input_x.bin")
        golden_bf16.tofile("./golden.bin")
    elif dtype == "int32":
        data_x = np.random.randint(-10, 10, shape).astype(np.int32)
        golden = relu6_int32(data_x)
        data_x.tofile("./input_x.bin")
        golden.tofile("./golden.bin")
    else:
        data_x = np.random.uniform(-10, 10, shape).astype(np_dtype)
        inject_special_values(data_x)
        golden = relu6_fp32(data_x.astype(np.float32)).astype(np_dtype)
        data_x.tofile("./input_x.bin")
        golden.tofile("./golden.bin")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python gen_data.py <shape> <dtype>")
        print("Example: python gen_data.py '(64)' float32")
        exit(1)
    gen_golden_data_simple(sys.argv[1], sys.argv[2])
