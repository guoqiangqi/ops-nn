#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ttk_extract_case_info.py -- wts_arq S5 mapped cases -> TTK kernel-mode CSV.

直接从 S5_mapped_cases_*.json 的 case["tensors"] / case["params"] 提取字段，无 torch 依赖。

用法：
  python ttk_extract_case_info.py S5_mapped_cases_low.json            # 打印 case[0] 信息
  python ttk_extract_case_info.py S5_mapped_cases_low.json --csv out.csv
"""
import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

OP_NAME = "wts_arq"

# S5_mapping_spec.md §属性：仅 num_bits 参与代码路径（offset_flag 不参与，不写入 params）。
# 无 const input（_def.cpp 无 .ValueDepend()）。
ATTR_NAMES = {"num_bits"}

CSV_COLUMNS = [
    "testcase_name", "network_name", "op_name", "input_shapes", "input_dtypes",
    "input_formats", "output_shapes", "output_dtypes", "output_formats",
    "input_ori_shapes", "input_ori_formats", "output_ori_shapes", "output_ori_formats",
    "attributes", "input_data_ranges", "precision_tolerances", "absolute_precision",
    "output_inplace_indexes", "output_shape_unknown_indexes", "is_enabled", "remark",
    "soc_series", "priority", "dump_file_prefix", "manual_input_binaries",
    "manual_golden_binaries",
]

PRECISION_TOL = {"float16": (0.001, 0.001), "bfloat16": (0.001, 0.001), "float32": (0.0001, 0.0001)}
DTYPE_MAX = {"float16": 65504.0, "bfloat16": 3.3895e38, "float32": 3.4e38}
DTYPE_BYTES = {"float16": 2, "float32": 4, "bfloat16": 2, "int8": 1, "int4": 0.5, "int32": 4}

_rng = random.Random(42)


def _data_range_to_ttk(data_range, dtype_str, value_domain=None):
    def _range_normal():
        lo = value_domain.get("min") if value_domain else None
        hi = value_domain.get("max") if value_domain else None
        return (lo if lo is not None else -10.0, hi if hi is not None else 10.0)

    if data_range == "normal":
        if value_domain:
            t = value_domain["type"]
            if t == "positive":
                return (0.01, 10.0)
            elif t == "non_negative":
                return (0.0, 10.0)
            elif t == "non_zero":
                a, b = _rng.uniform(-10, 10), _rng.uniform(-10, 10)
                a, b = min(a, b), max(a, b)
                if abs(a) < 0.1:
                    a = -10.0
                if abs(b) < 0.1:
                    b = 10.0
                return (round(a, 2), round(b, 2))
            elif t == "range":
                return _range_normal()
        a, b = _rng.uniform(-10, 10), _rng.uniform(-10, 10)
        return (round(min(a, b), 2), round(max(a, b), 2))
    elif data_range == "zero":
        return (0, 0)
    elif data_range == "extreme":
        mx = DTYPE_MAX.get(dtype_str, 3.4e38)
        return (mx * 0.9, mx)
    elif data_range == "negative":
        if value_domain and value_domain["type"] == "range":
            lo = value_domain.get("min")
            hi = value_domain.get("max")
            eff_lo = lo if lo is not None else -100.0
            eff_hi = min(0, hi) if hi is not None else -0.01
            if eff_lo < eff_hi:
                return (eff_lo, eff_hi)
            return _range_normal()
        a, b = _rng.uniform(-100, -0.01), _rng.uniform(-100, -0.01)
        return (round(min(a, b), 2), round(max(a, b), 2))
    elif data_range == "tiny_pos":
        if value_domain and value_domain["type"] == "range":
            lo = value_domain.get("min")
            hi = value_domain.get("max")
            tp_lo = max(lo, 1e-7) if lo is not None else 1e-7
            tp_hi = min(hi, 1e-5) if hi is not None else 1e-5
            if tp_lo < tp_hi:
                return (tp_lo, tp_hi)
            return _range_normal()
        return (1e-7, 1e-5)
    elif data_range == "all_ones":
        return (1, 1)
    elif data_range == "near_zero":
        if value_domain and value_domain["type"] == "range":
            lo = value_domain.get("min")
            hi = value_domain.get("max")
            nz_lo = max(lo, -0.01) if lo is not None else -0.01
            nz_hi = min(hi, 0.01) if hi is not None else 0.01
            if nz_lo < nz_hi:
                return (nz_lo, nz_hi)
            return _range_normal()
        return (-0.01, 0.01)
    elif data_range == "with_inf":
        return (1, float("inf"))
    elif data_range == "with_nan":
        return (float("nan"), float("nan"))
    return (-2, 2)


def build_input_data_ranges(tensors):
    """遍历 inputs，按每个 tensor 的 _data_range + _value_domain 逐个映射。"""
    inputs = tensors.get("inputs", {})
    ranges = []
    for name, spec in inputs.items():
        if spec is None:
            ranges.append(None)
        elif isinstance(spec, list):
            dr = spec[0].get("_data_range", "normal")
            dt = spec[0]["dtype"]
            vd = spec[0].get("_value_domain")
            r = _data_range_to_ttk(dr, dt, vd)
            ranges.append(tuple(r for _ in spec))
        else:
            dr = spec.get("_data_range", "normal")
            dt = spec["dtype"]
            vd = spec.get("_value_domain")
            ranges.append(_data_range_to_ttk(dr, dt, vd))
    return tuple(ranges)


def extract_case_info(case, index):
    params = case.get("params", {})
    tensors = case["tensors"]
    inputs = tensors["inputs"]
    outputs = tensors["outputs"]

    in_shapes, in_dtypes, in_formats = [], [], []
    for name, spec in inputs.items():
        if spec is None:
            in_shapes.append(None)
            in_dtypes.append(None)
        elif isinstance(spec, list):  # DYNAMIC TensorList：shapes 展开，dtypes 压缩
            in_shapes.append(tuple(tuple(sub["shape"]) for sub in spec))
            in_dtypes.append((spec[0]["dtype"],))
        else:
            in_shapes.append(tuple(spec["shape"]))
            in_dtypes.append(spec["dtype"])
        in_formats.append("ND")

    out_shapes, out_dtypes, out_formats = [], [], []
    for name, spec in outputs.items():
        if isinstance(spec, list):  # DYNAMIC TensorList
            out_shapes.append(tuple(tuple(sub["shape"]) for sub in spec))
            out_dtypes.append((spec[0]["dtype"],))
        else:
            out_shapes.append(tuple(spec["shape"]))
            out_dtypes.append(spec["dtype"])
        out_formats.append("ND")

    attributes = {k: v for k, v in params.items() if k in ATTR_NAMES}

    tolerances = []
    for name, spec in outputs.items():
        if isinstance(spec, list):
            tol = PRECISION_TOL[spec[0]["dtype"]]
            tolerances.append(tuple(tol for _ in spec))
        else:
            tolerances.append(PRECISION_TOL[spec["dtype"]])

    cid = case["id"]
    suffix = cid.split("_", 1)[1] if "_" in cid else None
    group = params.get("_group", "")
    remark = "group={}, data_range={}".format(group, suffix) if suffix else "group={}".format(group)

    return {
        "testcase_name": cid,
        "network_name": None,
        "op_name": OP_NAME,
        "input_shapes": tuple(in_shapes),
        "input_dtypes": tuple(in_dtypes),
        "input_formats": tuple(in_formats),
        "output_shapes": tuple(out_shapes),
        "output_dtypes": tuple(out_dtypes),
        "output_formats": tuple(out_formats),
        "input_ori_shapes": None,
        "input_ori_formats": None,
        "output_ori_shapes": None,
        "output_ori_formats": None,
        "attributes": attributes,
        "input_data_ranges": build_input_data_ranges(tensors),
        "precision_tolerances": tuple(tolerances),
        "absolute_precision": 1e-8,
        "output_inplace_indexes": (),
        "output_shape_unknown_indexes": (),
        "is_enabled": True,
        "remark": remark,
        "soc_series": None,
        "priority": 0,
        "dump_file_prefix": None,
        "manual_input_binaries": (),
        "manual_golden_binaries": (),
    }


# ---------------- CSV 序列化 ----------------

def _fmt_float(v):
    if math.isnan(v):
        return "float('nan')"
    if math.isinf(v):
        return "float('inf')" if v > 0 else "-float('inf')"
    return repr(v)


def _fmt_item(v):
    """tuple 内部元素：字符串加单引号。"""
    if isinstance(v, str):
        return "'{}'".format(v)
    return _fmt_value(v, top_level=False)


def _fmt_value(v, top_level=True):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _fmt_float(v)
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return json.dumps(v)
    if isinstance(v, (tuple, list)):
        open_c, close_c = ("(", ")") if isinstance(v, tuple) else ("[", "]")
        items = [_fmt_item(e) for e in v]
        if isinstance(v, tuple) and len(items) == 1:
            return open_c + items[0] + "," + close_c
        return open_c + ", ".join(items) + close_c
    return str(v)


def write_csv(cases, csv_path):
    rows = []
    for idx, case in enumerate(cases):
        info = extract_case_info(case, idx)
        rows.append([_fmt_value(info[col]) for col in CSV_COLUMNS])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
    print("wrote {} rows -> {}".format(len(rows), csv_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    data = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
    cases = data["cases"]
    if args.csv:
        write_csv(cases, args.csv)
    else:
        info = extract_case_info(cases[0], 0)
        for col in CSV_COLUMNS:
            print("{:32s} {}".format(col, _fmt_value(info[col])))


if __name__ == "__main__":
    main()
