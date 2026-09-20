#!/usr/bin/env python3
import sys
import numpy as np


def dtype_for(name):
    if name == "float32":
        return np.float32
    if name == "float16":
        return np.float16
    if name == "bfloat16":
        import ml_dtypes
        return ml_dtypes.bfloat16
    raise ValueError(name)


name, dtype_name, count_text = sys.argv[1:]
count = int(count_text)
dtype = dtype_for(dtype_name)
grad = np.ones(count, dtype=np.float32).astype(dtype)
self_data = np.linspace(-3.1, 3.1, count, dtype=np.float32).astype(dtype)
if "special" in name:
    self_data[0:4] = np.array([np.nan, np.inf, -np.inf, -0.0], dtype=np.float32).astype(dtype)
golden = np.where((self_data.astype(np.float32) > -3.0) & (self_data.astype(np.float32) < 3.0),
                  grad.astype(np.float32) / 6.0, 0.0).astype(dtype)
grad.tofile(f"{name}_grad.bin")
self_data.tofile(f"{name}_self.bin")
golden.tofile(f"{name}_golden.bin")
