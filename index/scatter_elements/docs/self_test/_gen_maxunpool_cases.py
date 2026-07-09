#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate aot correctness cases + unique-index bins for MaxUnpool2d / MaxUnpool3d.
Run ON REMOTE (needs numpy). Emits cases2d.json, cases3d.json under BASE, bins under BASE/bins.
Indices are unique per row (real max-pool indices are unique) -> exact golden via put_along_axis.
err_threshold omitted -> aot uses AscendOpTest default thresholds (per task requirement).
"""
import json
import os
import numpy as np

BASE = "/mnt/workspace/du/mu_selftest"
BINS = BASE + "/bins"
os.makedirs(BINS, exist_ok=True)

VRANGE = {"uint8": [0, 200], "int8": [-100, 100], "int16": [-1000, 1000],
          "int32": [-1000, 1000], "bfloat16": [-10, 10], "float16": [-10, 10], "float32": [-10, 10]}


def mkidx(name, rows, l, out_len, idx_dt):
    npdt = np.int32 if idx_dt == "int32" else np.int64
    rng = np.random.default_rng(20260607 + (abs(hash(name)) % 100000))
    a = np.empty((rows, l), dtype=npdt)
    for r in range(rows):
        a[r] = rng.choice(out_len, size=l, replace=False).astype(npdt)
    p = "{}/{}.bin".format(BINS, name)
    a.tofile(p)
    return p


def case2d(name, sdt, idt, shape, out_hw):
    if len(shape) == 3:
        rows, l = shape[0], shape[1] * shape[2]
        out_shape = [shape[0], out_hw[0], out_hw[1]]
    else:
        rows, l = shape[0] * shape[1], shape[2] * shape[3]
        out_shape = [shape[0], shape[1], out_hw[0], out_hw[1]]
    binp = mkidx(name, rows, l, out_hw[0] * out_hw[1], idt)
    return {
        "case_name": name, "op_name": "MaxUnpool2d", "expect_func": BASE + "/golden.py:calc_2d",
        "input_desc": [
            {"name": "self", "data_path": "", "format": "ND", "data_type": sdt, "param_type": "required",
             "shape": list(shape), "value_range": VRANGE[sdt]},
            {"name": "indices", "data_path": binp, "format": "ND", "data_type": idt, "param_type": "required",
             "shape": list(shape)}],
        "output_desc": [{"name": "out", "format": "ND", "data_type": sdt, "param_type": "required", "shape": out_shape}],
        "attr_desc": [{"name": "outputSize", "param_type": "required", "type": "list_int", "value": list(out_hw)}],
    }


def case3d(name, sdt, idt, shape, out_dhw):
    if len(shape) == 4:
        rows, l = shape[0], shape[1] * shape[2] * shape[3]
        out_shape = [shape[0], out_dhw[0], out_dhw[1], out_dhw[2]]
    else:
        rows, l = shape[0] * shape[1], shape[2] * shape[3] * shape[4]
        out_shape = [shape[0], shape[1], out_dhw[0], out_dhw[1], out_dhw[2]]
    binp = mkidx(name, rows, l, out_dhw[0] * out_dhw[1] * out_dhw[2], idt)
    return {
        "case_name": name, "op_name": "MaxUnpool3d", "expect_func": BASE + "/golden.py:calc_3d",
        "input_desc": [
            {"name": "self", "data_path": "", "format": "ND", "data_type": sdt, "param_type": "required",
             "shape": list(shape), "value_range": VRANGE[sdt]},
            {"name": "indices", "data_path": binp, "format": "ND", "data_type": idt, "param_type": "required",
             "shape": list(shape)}],
        "output_desc": [{"name": "out", "format": "ND", "data_type": sdt, "param_type": "required", "shape": out_shape}],
        "attr_desc": [
            {"name": "outputSize", "param_type": "required", "type": "list_int", "value": list(out_dhw)},
            {"name": "stride", "param_type": "required", "type": "list_int", "value": [1, 1, 1]},
            {"name": "padding", "param_type": "required", "type": "list_int", "value": [0, 0, 0]}],
    }


# (name, self_dtype, idx_dtype, self_shape, outputSize) ; bf16 is the new dtype (primary focus)
CASES_2D = [
    ("mu2d_bf16_i64_3d",  "bfloat16", "int64", (3, 4, 5),       (8, 9)),     # bf16 3d small
    ("mu2d_bf16_i32_4d",  "bfloat16", "int32", (2, 3, 4, 5),    (8, 9)),     # bf16 4d small
    ("mu2d_bf16_i64_lg",  "bfloat16", "int64", (4, 8, 16, 16),  (40, 40)),   # bf16 4d large
    ("mu2d_fp16_i32",     "float16",  "int32", (2, 3, 8, 8),    (16, 16)),   # fp16 baseline
    ("mu2d_fp32_i64_3d",  "float32",  "int64", (5, 7, 7),       (20, 20)),
    ("mu2d_int32_i32",    "int32",    "int32", (2, 2, 6, 6),    (12, 12)),
    ("mu2d_int16_i64_3d", "int16",    "int64", (3, 5, 5),       (11, 11)),
    ("mu2d_int8_i32",     "int8",     "int32", (2, 3, 4, 4),    (9, 9)),
    ("mu2d_uint8_i64_3d", "uint8",    "int64", (4, 5, 5),       (13, 13)),
    ("mu2d_bf16_single",  "bfloat16", "int32", (1, 1, 1, 1),    (2, 2)),     # boundary: 1 element
]

CASES_3D = [
    ("mu3d_bf16_i64_4d",  "bfloat16", "int64", (2, 2, 3, 4),       (4, 6, 8)),     # bf16 4d
    ("mu3d_bf16_i32_5d",  "bfloat16", "int32", (2, 2, 2, 3, 3),    (4, 5, 6)),     # bf16 5d
    ("mu3d_bf16_i64_lg",  "bfloat16", "int64", (2, 3, 4, 8, 8),    (8, 16, 16)),   # bf16 5d large
    ("mu3d_fp16_i32_4d",  "float16",  "int32", (1, 7, 8, 8),       (14, 16, 16)),  # fp16 baseline 4d
    ("mu3d_fp32_i64_5d",  "float32",  "int64", (2, 3, 2, 4, 4),    (4, 8, 8)),
    ("mu3d_int32_i32_5d", "int32",    "int32", (2, 2, 2, 4, 4),    (4, 8, 8)),
    ("mu3d_int16_i64_4d", "int16",    "int64", (1, 3, 5, 5),       (6, 10, 10)),
    ("mu3d_int8_i32_5d",  "int8",     "int32", (2, 2, 3, 4, 4),    (6, 8, 8)),
    ("mu3d_uint8_i64_4d", "uint8",    "int64", (1, 2, 4, 4),       (4, 8, 8)),
    ("mu3d_bf16_single",  "bfloat16", "int32", (1, 1, 1, 1, 1),    (2, 2, 2)),     # boundary
]

c2 = [case2d(*a) for a in CASES_2D]
c3 = [case3d(*a) for a in CASES_3D]
json.dump(c2, open(BASE + "/cases2d.json", "w"), ensure_ascii=False, indent=1)
json.dump(c3, open(BASE + "/cases3d.json", "w"), ensure_ascii=False, indent=1)
print("2d cases:", len(c2), "  3d cases:", len(c3))
print("bins:", len(os.listdir(BINS)))
