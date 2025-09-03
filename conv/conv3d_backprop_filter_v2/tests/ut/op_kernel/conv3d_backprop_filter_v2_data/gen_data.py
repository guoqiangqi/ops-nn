#!/usr/bin/python3
# coding=utf-8

import sys
import numpy as np


def conv3d_backprop_filter_v2(n, cin, cout, dout, ho, wo, di, hi, wi, dk, hk, wk):
    x_shape = [n, cin, di, hi, wi]
    dedy_shape = [n, cout, dout, ho, wo]
    filter_size = np.array([cout, cin, dk, hk, wk]).astype(np.int32)
    x = np.random.uniform(-5, 5, x_shape).astype(np.float16)
    dedy = np.random.uniform(-5, 5, dedy_shape).astype(np.float16)

    x.tofile("x.bin")
    dedy.tofile("dedy.bin")
    filter_size.tofile("filter_size.bin")


if __name__ == '__main__':
    n, cin, cout, dout, ho, wo, di, hi, wi, dk, hk, wk = [int(p) for p in sys.argv[1:13]]

    conv3d_backprop_filter_v2(n, cin, cout, dout, ho, wo, di, hi, wi, dk, hk, wk)