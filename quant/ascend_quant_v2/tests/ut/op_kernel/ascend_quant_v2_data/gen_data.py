#!/usr/bin/python3
import sys
import os
import numpy as np


def gen_data_and_golden(dtype_x):
    data_x = np.random.uniform(-2, 2, [10240, 1023]).astype(dtype_x)
    data_scale = np.random.uniform(-3, 2, [1023]).astype(dtype_x)
    data_offset = np.random.uniform(-3, 4, [1023]).astype(dtype_x)
    data_x.tofile("./x.bin")
    data_scale.tofile("./scale.bin")
    data_offset.tofile("./offset.bin")

if __name__ == "__main__":
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1])
    exit(0)