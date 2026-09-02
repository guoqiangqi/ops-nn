#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software under CANN Open Software License Agreement Version 2.0.
# ----------------------------------------------------------------------------
"""Generate deterministic boundary golden for foreach_add_list int8/int16/uint8.

y = x1 + x2 * alpha, computed in int64 then cast to target dtype (two's complement
wraparound). Verified bit-identical to torch._foreach_add on CPU/CUDA.
Run: python3 gen_golden.py  -> writes golden/*.bin + manifest.json
"""
import numpy as np
import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "golden")
os.makedirs(OUT, exist_ok=True)
NP = {"int8": np.int8, "int16": np.int16, "uint8": np.uint8}

# (tag, dtype, alpha, tensors) where tensors = [(shape, x1_list, x2_list), ...]
# Case list MUST stay in sync with the driver test_aclnn_foreach_add_list_v2_int8.cpp.
CASES = [
    # --- int8 value boundaries ---
    ("i8_upper",   "int8", 1,   [([2], [127, 127], [127, 0])]),        # 254 -> -2
    ("i8_lower",   "int8", 1,   [([2], [-128, -128], [-128, 0])]),      # -256 -> 0
    ("i8_mid",     "int8", 2,   [([2], [100, 100], [100, 100])]),       # 300 -> 44
    ("i8_negpos",  "int8", -2,  [([2], [0, 0], [100, 100])]),           # -200 -> 56
    ("i8_posneg",  "int8", 2,   [([2], [0, 0], [100, 100])]),           # 200 -> -56
    ("i8_a0",      "int8", 0,   [([2], [127, -128], [0, 0])]),          # 127, -128
    ("i8_edge",    "int8", 1,   [([1], [127], [1])]),                   # 128 -> -128
    ("i8_biga",    "int8", 256, [([4], [0, 0, 0, 0], [127, 127, 127, 127])]),  # 32512 -> 0
    # --- uint8 ---
    ("u8_upper",   "uint8", 1,  [([2], [255, 255], [255, 0])]),         # 510 -> 254
    ("u8_negmid",  "uint8", -2, [([2], [0, 0], [100, 100])]),           # -200 -> 56
    ("u8_posov",   "uint8", 2,  [([2], [200, 200], [100, 100])]),       # 400 -> 144
    ("u8_a0",      "uint8", 0,  [([2], [255, 255], [0, 0])]),           # 255
    # --- int16 ---
    ("i16_upper",  "int16", 1,  [([1], [32767], [32767])]),             # 65534 -> -2
    ("i16_lower",  "int16", 1,  [([1], [-32768], [-32768])]),           # -65536 -> 0
    ("i16_mid",    "int16", 2,  [([1], [30000], [10000])]),             # 50000 -> -15536
    ("i16_negpos", "int16", -2, [([1], [0], [30000])]),                 # -60000 -> 5536
    # --- shape edges (int8, overflow tail) ---
    ("i8_align31", "int8", 2, [([31], [100] * 31, [100] * 31)]),        # 300 -> 44, tail
    ("i8_align32", "int8", 2, [([32], [100] * 32, [100] * 32)]),        # 32B boundary
    ("i8_align33", "int8", 2, [([33], [100] * 33, [100] * 33)]),        # tail +1
    ("i8_empty",   "int8", 2, [([0], [], [])]),                         # empty tensor
    ("i8_multi",   "int8", 2, [([2], [100, 100], [100, 100]),
                              ([3], [100, 100, 100], [100, 100, 100])]),  # 2-tensor list
    # --- large alpha regression (float mantissa 24-bit precision loss) ---
    ("i8_alpha2p24",  "int8",  16777217,   [([2], [0, 0], [1, 1])]),    # alpha=2^24+1, mod256=1 (float would give 0)
    ("i8_alphamax",   "int8",  2147483647, [([2], [0, 0], [1, 1])]),    # alpha=INT32_MAX, mod256=255
    ("i16_alpha2p24", "int16", 16777217,   [([2], [0, 0], [1, 1])]),    # mod65536=1 (float would give 0)
    ("u8_alphamax",   "uint8", 2147483647, [([2], [0, 0], [1, 1])]),    # mod256=255
]

manifest = []
for tag, dt, alp, tensors in CASES:
    for ti, (shape, x1, x2) in enumerate(tensors):
        a = np.array(x1, dtype=NP[dt])
        b = np.array(x2, dtype=NP[dt])
        g = (a.astype(np.int64) + b.astype(np.int64) * alp).astype(NP[dt])
        a.tofile(os.path.join(OUT, f"{tag}_t{ti}_x1.bin"))
        b.tofile(os.path.join(OUT, f"{tag}_t{ti}_x2.bin"))
        g.tofile(os.path.join(OUT, f"{tag}_t{ti}_golden.bin"))
    manifest.append({
        "tag": tag, "dtype": dt, "alpha": int(alp),
        "tensors": [{"shape": s, "count": int(len(x1))} for s, x1, _ in tensors],
    })

with open(os.path.join(OUT, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1)

total_t = sum(len(t) for _, _, _, t in CASES)
print(f"generated {len(CASES)} cases ({total_t} tensors) into {OUT}/")
