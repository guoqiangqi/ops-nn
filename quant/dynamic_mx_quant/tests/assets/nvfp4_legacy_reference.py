# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Independent finite legacy subset from the frozen black-box design.

The original golden remains unchanged for algorithms 0/1/2. This reference
covers the manifest's finite legacy inputs including maxLowBound/dstTypeMax.
It does not claim to implement legacy special-value semantics.
"""
import numpy as np
from nvfp4_golden import FP4, FP8, encode_nearest


TABLES = {
    40: FP4,
    41: np.array([0, .25, .5, .75, 1, 1.25, 1.5, 1.75], np.float32),
    36: FP8,
    35: np.array([i * 2.0**-16 if i < 4 else (1 + (i & 3) / 4) * 2.0**((i >> 2) - 15)
                  for i in range(124)], np.float32),
}


def finite_legacy_reference(case, x):
    p = case['params']
    values = x.astype(np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError('Legacy fixture oracle only supports finite inputs')
    axis = p['axis'] % values.ndim
    blocksize = p['blocksize']
    moved = np.moveaxis(values, axis, -1)
    n = moved.shape[-1]
    blocks = (n + blocksize - 1) // blocksize
    codes = np.zeros(moved.shape, np.uint8)
    scales = np.zeros((*moved.shape[:-1], (blocks + 1) // 2 * 2), np.uint8)
    table = TABLES[p['dstType']]
    # Only valid elements are materialized, including non-tail blocks of size 1.
    for block in range(blocks):
        section = slice(block * blocksize, min(n, (block + 1) * blocksize))
        parts = moved[..., section]
        amax = np.max(np.abs(parts), axis=-1)
        with np.errstate(all='ignore'):
            if p['scaleAlg'] == 0:
                exponent = np.floor(np.log2(amax)) - {40: 2, 41: 0, 36: 8, 35: 15}[p['dstType']]
            else:
                used = np.maximum(amax, p['maxLowBound']) if p['scaleAlg'] == 1 else amax
                maximum = float(table[-1]) if p['scaleAlg'] == 1 else p['dstTypeMax'] or 6.0
                exponent = np.ceil(np.log2(used.astype(np.float64) / maximum))
            exponent = np.maximum(exponent, -127)
            product = parts * np.exp2(-exponent).astype(np.float32)[..., None]
            codes[..., section] = encode_nearest(product, table, p['roundMode'])
        scales[..., block] = (exponent + 127).astype(np.uint8)
    flat = np.moveaxis(codes, -1, axis).ravel()
    y = flat[::2] | (flat[1::2] << 4) if p['dstType'] in (40, 41) else flat
    scales = scales.reshape(*moved.shape[:-1], (blocks + 1) // 2, 2)
    scales = np.moveaxis(scales, -2, axis)
    return y, scales.ravel(), np.ones(values.size, np.uint8)
