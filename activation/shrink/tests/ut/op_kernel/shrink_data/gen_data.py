#!/usr/bin/env python3
"""Generate Shrink kernel UT inputs and golden data.

Independent oracle strictly follows spec.yaml: the comparison and the
add/subtract run in fp32 with the ORIGINAL float lambd/bias, and the result is
narrowed back to the tensor dtype at the end (round-to-nearest-even).
"""

import sys

import numpy as np


def dtype_for(name):
    if name == "float32":
        return np.float32
    if name == "float16":
        return np.float16
    raise ValueError(f"unsupported dtype: {name}")


def shrink_fp32_oracle(x_f32, lambd, bias):
    lam = np.float32(lambd)
    b = np.float32(bias)
    return np.where(x_f32 > lam, x_f32 - b, np.where(x_f32 < -lam, x_f32 + b, np.float32(0.0)))


def build_input(name, count):
    data = np.linspace(-2.0, 2.0, count, dtype=np.float32)
    if name == "fp16_float_lambd_65":
        # 0.5 is exactly representable in half; with the original float lambd
        # 0.4999 it must take the positive branch (0.5 - bias), not the dead zone.
        data[0] = np.float32(0.5)
        data[1] = np.float32(-0.5)
    if name in ("fp32_special_64", "fp16_special_64"):
        special = np.array(
            [np.nan, np.inf, -np.inf, 0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 0.75, -0.75, 65504.0, -65504.0, 0.1],
            dtype=np.float32,
        )
        data[:special.size] = special
    return data


def main():
    name, dtype_name, count_text, lambd_text, bias_text = sys.argv[1:6]
    count = int(count_text)
    lambd = np.float32(lambd_text)
    bias = np.float32(bias_text)
    dtype = dtype_for(dtype_name)

    data = build_input(name, count).astype(dtype)
    golden = shrink_fp32_oracle(data.astype(np.float32), lambd, bias).astype(dtype)

    data.tofile(f"{name}_self.bin")
    golden.tofile(f"{name}_golden.bin")


if __name__ == "__main__":
    main()
