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
    raise ValueError(f"unsupported dtype: {name}")


def main():
    name, dtype_name, count_text, lambd_text = sys.argv[1:]
    count = int(count_text)
    lambd = np.float32(lambd_text)
    dtype = dtype_for(dtype_name)
    grad = np.arange(1, count + 1, dtype=np.float32).astype(dtype)
    self_data = np.linspace(-1.0, 1.0, count, dtype=np.float32)
    if name == "fp16_adjacent":
        self_data[0] = np.float32(0.5)
    if name == "bf16_nan_self":
        self_data[0] = np.nan
    self_data = self_data.astype(dtype)
    golden = np.where(np.abs(self_data.astype(np.float32)) <= lambd, 0, grad.astype(np.float32)).astype(dtype)
    grad.tofile(f"{name}_grad.bin")
    self_data.tofile(f"{name}_self.bin")
    golden.tofile(f"{name}_golden.bin")


if __name__ == "__main__":
    main()
