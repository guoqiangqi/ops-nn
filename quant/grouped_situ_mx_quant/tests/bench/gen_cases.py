# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Generate fixed-seed input cases for the GroupedSituMxQuant bit-compare bench.

Each case directory contains:
    x.bin        raw bf16/fp16 bitstream of x (uint16 little-endian, shape in meta)
    tokens.bin   int64 group_index values
    meta.txt     simple key=value metadata consumed by bench_grouped_situ_mx_quant
    meta.md5     md5 of x.bin/tokens.bin (input fingerprint)

Usage:
    python3 gen_cases.py --out cases
"""

import argparse
import hashlib
import json
import os

import numpy as np

SEED = 42


def f32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (round-to-nearest-even) and return the raw uint16 bits."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounded = u32 + (0x7FFF + lsb.astype(np.uint32))
    return (rounded >> 16).astype(np.uint16)


def bf16_special(kind: str) -> int:
    if kind == "inf":
        return 0x7F80
    if kind == "nan":
        return 0x7FC0  # quiet NaN
    if kind == "zero":
        return 0x0000
    raise ValueError(kind)


def fp16_special(kind: str) -> int:
    if kind == "inf":
        return 0x7C00
    if kind == "nan":
        return 0x7E00
    if kind == "zero":
        return 0x0000
    raise ValueError(kind)


def make_x(dtype: str, rows: int, last_dim: int, flavor: str) -> np.ndarray:
    """Return uint16 bitstream of shape (rows, last_dim) with the requested numeric flavor."""
    rng = np.random.default_rng(SEED)
    if flavor == "normal":
        data = rng.random((rows, last_dim), dtype=np.float32) * 4.0 - 2.0
    elif flavor == "asym":  # gate wide, up tiny
        data = rng.random((rows, last_dim), dtype=np.float32) * 4.0 - 2.0
        half = last_dim // 2
        data[:, half:] = rng.random((rows, half), dtype=np.float32) * 0.2 - 0.1
    else:
        data = rng.random((rows, last_dim), dtype=np.float32) * 4.0 - 2.0

    if dtype == "bfloat16":
        bits = f32_to_bf16_bits(data)
        if flavor == "zero-row":
            bits[1, :] = bf16_special("zero")
        elif flavor == "large":
            # multiply one row up so the activated value saturates the e4m3 cast (>=448)
            big = data[2, :] * 400.0
            bits[2, :] = f32_to_bf16_bits(big)
        elif flavor == "subnormal":
            tiny = np.full(last_dim, 1e-38, dtype=np.float32)
            bits[3, :] = f32_to_bf16_bits(tiny)
        elif flavor == "inf":
            bits[0, : last_dim // 4] = bf16_special("inf")
        elif flavor == "nan":
            bits[0, : last_dim // 4] = bf16_special("nan")
        return bits

    # float16
    fp = data.astype(np.float16)
    bits = fp.view(np.uint16)
    if flavor == "zero-row":
        bits[1, :] = fp16_special("zero")
    elif flavor == "large":
        bits[2, :] = (data[2, :] * 400.0).astype(np.float16).view(np.uint16)
    elif flavor == "subnormal":
        bits[3, :] = np.full(last_dim, 1e-7, dtype=np.float16).view(np.uint16)
    elif flavor == "inf":
        bits[0, : last_dim // 4] = fp16_special("inf")
    elif flavor == "nan":
        bits[0, : last_dim // 4] = fp16_special("nan")
    return bits


# case_id -> (dtype, dims, tokens, beta, linear_beta, hp, flavor); last dim of dims = 2*EPR
CASES = {
    # ---- basic matrix ----
    "c01_bf16_e128_full_hp0": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 0, "normal"),
    "c02_bf16_e128_full_hp1": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 1, "normal"),
    "c03_bf16_e128_pad_hp0": ("bfloat16", [8, 256], [2, 0, 3], 0.5, 1.5, 0, "normal"),
    "c04_bf16_e128_pad_hp1": ("bfloat16", [8, 256], [2, 0, 3], 0.5, 1.5, 1, "normal"),
    "c05_bf16_e128_clamp_hp0": ("bfloat16", [8, 256], [20], 1.0, 2.0, 0, "normal"),
    "c06_bf16_e1024_multicore_hp0": (
        "bfloat16",
        [128, 2048],
        [64, 64],
        1.0,
        1.0,
        0,
        "normal",
    ),
    "c07_bf16_e1024_multicore_hp1": (
        "bfloat16",
        [128, 2048],
        [64, 64],
        1.0,
        1.0,
        1,
        "normal",
    ),
    "c08_fp16_e128_full_hp0": ("float16", [8, 256], [4, 4], 1.0, 2.0, 0, "normal"),
    "c09_fp16_e128_full_hp1": ("float16", [8, 256], [4, 4], 1.0, 2.0, 1, "normal"),
    "c10_bf16_e3072_boundary": ("bfloat16", [4, 6144], [4], 1.0, 2.0, 0, "normal"),
    "c11_bf16_rank3": ("bfloat16", [2, 2, 512], [1, 1, 2], 1.0, 2.0, 0, "normal"),
    "c12_bf16_rank1_hp1": ("bfloat16", [1, 256], [1], 1.0, 2.0, 1, "normal"),
    # ---- numeric edge matrix ----
    "c13_bf16_zero_row_hp0": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 0, "zero-row"),
    "c14_bf16_zero_row_hp1": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 1, "zero-row"),
    "c15_bf16_large_sat_hp0": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 0, "large"),
    "c16_bf16_large_sat_hp1": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 1, "large"),
    "c17_bf16_subnormal_hp0": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 0, "subnormal"),
    "c18_bf16_inf_hp0": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 0, "inf"),
    "c19_bf16_inf_hp1": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 1, "inf"),
    "c20_bf16_nan_hp0": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 0, "nan"),
    "c21_bf16_asym_gateup_hp0": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 0, "asym"),
    "c22_bf16_asym_gateup_hp1": ("bfloat16", [8, 256], [4, 4], 1.0, 2.0, 1, "asym"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", default="cases", help="output directory for case files"
    )
    args = parser.parse_args()

    manifest = {}
    for cid, (dtype, dims, tokens, beta, linear_beta, hp, flavor) in CASES.items():
        cdir = os.path.join(args.out, cid)
        os.makedirs(cdir, exist_ok=True)

        rows = 1
        for d in dims[:-1]:
            rows *= d
        last_dim = dims[-1]
        x_bits = make_x(dtype, rows, last_dim, flavor)
        x_path = os.path.join(cdir, "x.bin")
        x_bits.tofile(x_path)

        tokens_arr = np.asarray(tokens, dtype=np.int64)
        tokens_path = os.path.join(cdir, "tokens.bin")
        tokens_arr.tofile(tokens_path)

        meta_lines = [
            "dtype=%s" % dtype,
            "dims=%s" % ",".join(str(d) for d in dims),
            "tokens=%s" % ",".join(str(t) for t in tokens),
            "beta=%.6f" % beta,
            "linear_beta=%.6f" % linear_beta,
            "hp=%d" % hp,
            "activate_left=1",  # keep recipes direction for bit-compare with the original op
            "note=%s" % flavor,
        ]
        meta_path = os.path.join(cdir, "meta.txt")
        with open(meta_path, "w") as f:
            f.write("\n".join(meta_lines) + "\n")

        fp = {
            "x": hashlib.md5(open(x_path, "rb").read()).hexdigest(),
            "tokens": hashlib.md5(open(tokens_path, "rb").read()).hexdigest(),
        }
        manifest[cid] = fp
        with open(os.path.join(cdir, "meta.md5"), "w") as f:
            json.dump(fp, f, indent=1)

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("[gen_cases] %d cases written to %s" % (len(CASES), args.out))


if __name__ == "__main__":
    main()
