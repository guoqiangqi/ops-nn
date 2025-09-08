#!/usr/bin/python3
import sys
import numpy as np


def quant_batch_matmul_v3(shape, has_offset):

    scale_shape = [shape,]
    scale = np.random.uniform(-1, 1, scale_shape).astype(np.float32)
    scale.tofile("scale.bin")

    if has_offset:
        offset_shape = [shape,]
        offset = np.random.uniform(-5, 5, offset_shape).astype(np.float32)
        offset.tofile("offset.bin")

if __name__ == '__main__':
    shape, has_offset = [int(p) for p in sys.argv[1:3]]
    quant_batch_matmul_v3(shape, has_offset)