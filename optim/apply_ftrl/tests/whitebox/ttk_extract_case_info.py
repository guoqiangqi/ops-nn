#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""TTK kernel-mode case info extractor for apply_ftrl.

Reads S5_mapped_cases_{low,high}.json and emits a flat dict per case whose keys
correspond to the TTK kernel CSV columns. No torch dependency.

apply_ftrl characteristics (verified against apply_ftrl_def.cpp /
apply_ftrl_infershape.cpp / S2P1_operator_model.json / S5_mapping_spec.md):
  - inputs (order): var, accum, linear, grad, lr, l1, l2, lr_power  (all REQUIRED)
  - outputs (order): var  (REQUIRED, same_as_input var)
  - all tensors share one dtype (bfloat16 / float16 / float32)
  - no DYNAMIC (TensorList) input/output -> no nested expansion
  - no participating attributes (use_locking does NOT participate) -> attributes == {}
  - no const input (.ValueDepend) -> nothing extra written to attributes
  - route B (no aclnn/op_api) -> no inplace docs -> output_inplace_indexes == ()
"""
import csv
import json
import os
import random
import sys

# --------------------------------------------------------------------------- #
# Static config (权威源: _def.cpp / operator_model / mapping_spec)
# --------------------------------------------------------------------------- #
OP_NAME = "apply_ftrl"

# 参与代码路径的属性名 + const input 名集合。
# S5_mapping_spec.md §属性: use_locking 判定为「不参与」；无 const input。
ATTR_NAMES = set()  # 空 -> attributes 恒为 {}

DTYPE_BYTES = {"float16": 2, "float32": 4, "bfloat16": 2, "int8": 1, "int4": 0.5, "int32": 4}
DTYPE_MAX = {"float16": 65504.0, "bfloat16": 3.3895e38, "float32": 3.4e38}

# 精度容差按输出 dtype 取（ops-precision-standard）
PRECISION_BY_DTYPE = {
    "float16": (0.001, 0.001),
    "bfloat16": (0.001, 0.001),
    "float32": (0.0001, 0.0001),
}

_rng = random.Random(42)


# --------------------------------------------------------------------------- #
# data_range -> input_data_ranges 映射
# --------------------------------------------------------------------------- #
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
    """遍历 inputs，按每个 tensor 的 _data_range + _value_domain 逐个映射。

    apply_ftrl 全 REQUIRED，故均走扁平分支。保留 DYNAMIC 分支以防复用。
    """
    inputs = tensors.get("inputs", {})
    ranges = []
    for _name, spec in inputs.items():
        if isinstance(spec, list):  # DYNAMIC (未使用)
            dr = spec[0].get("_data_range", "normal")
            dt = spec[0]["dtype"]
            vd = spec[0].get("_value_domain")
            r = _data_range_to_ttk(dr, dt, vd)
            ranges.append(tuple(r for _ in spec))
        else:  # REQUIRED
            dr = spec.get("_data_range", "normal")
            dt = spec["dtype"]
            vd = spec.get("_value_domain")
            ranges.append(_data_range_to_ttk(dr, dt, vd))
    return tuple(ranges)


# --------------------------------------------------------------------------- #
# 字段提取
# --------------------------------------------------------------------------- #
def _collect_shapes_dtypes(tensor_map):
    """遍历 REQUIRED/DYNAMIC tensor，返回 (shapes_tuple, dtypes_tuple)。"""
    shapes = []
    dtypes = []
    for _name, spec in tensor_map.items():
        if spec is None:  # 可选输入占位
            shapes.append(None)
            dtypes.append(None)
        elif isinstance(spec, list):  # DYNAMIC (未使用)
            shapes.append(tuple(tuple(sub["shape"]) for sub in spec))
            dtypes.append((spec[0]["dtype"],))
        else:  # REQUIRED
            shapes.append(tuple(spec["shape"]))
            dtypes.append(spec["dtype"])
    return tuple(shapes), tuple(dtypes)


def _build_attributes(params):
    """只保留 ATTR_NAMES 中列出的 key（属性 + const input）。apply_ftrl 为空。"""
    return {k: v for k, v in params.items() if k in ATTR_NAMES}


def _build_precision_tolerances(out_dtypes):
    tols = []
    for dt in out_dtypes:
        if isinstance(dt, tuple):  # DYNAMIC 输出 (未使用)
            base = PRECISION_BY_DTYPE.get(dt[0], (0.001, 0.001))
            tols.append((base,))  # 展开占位；apply_ftrl 不触发
        else:
            tols.append(PRECISION_BY_DTYPE.get(dt, (0.001, 0.001)))
    return tuple(tols)


def _build_remark(case):
    params = case.get("params", {})
    group = params.get("_group", "unknown")
    cid = case.get("id", "")
    if "_" in cid:
        suffix = cid.split("_", 1)[1]
        return "group={}, data_range={}".format(group, suffix)
    return "group={}".format(group)


def extract_case_info(case, index):
    tensors = case["tensors"]
    params = case.get("params", {})

    in_shapes, in_dtypes = _collect_shapes_dtypes(tensors["inputs"])
    out_shapes, out_dtypes = _collect_shapes_dtypes(tensors["outputs"])

    n_in = len(in_shapes)
    n_out = len(out_shapes)

    return {
        "testcase_name": case.get("id", "auto_testcase_name_{}".format(index)),
        "network_name": None,
        "op_name": OP_NAME,
        "input_shapes": in_shapes,
        "input_dtypes": in_dtypes,
        "input_formats": tuple("ND" for _ in range(n_in)),
        "output_shapes": out_shapes,
        "output_dtypes": out_dtypes,
        "output_formats": tuple("ND" for _ in range(n_out)),
        "input_ori_shapes": None,
        "input_ori_formats": None,
        "output_ori_shapes": None,
        "output_ori_formats": None,
        "attributes": _build_attributes(params),
        "input_data_ranges": build_input_data_ranges(tensors),
        "precision_tolerances": _build_precision_tolerances(out_dtypes),
        "absolute_precision": 1e-8,
        "output_inplace_indexes": (),
        "output_shape_unknown_indexes": (),
        "is_enabled": True,
        "remark": _build_remark(case),
        "soc_series": None,
        "priority": 0,
        "dump_file_prefix": None,
        "manual_input_binaries": (),
        "manual_golden_binaries": (),
    }


# --------------------------------------------------------------------------- #
# CSV 序列化
# --------------------------------------------------------------------------- #
CSV_COLUMNS = [
    "testcase_name", "network_name", "op_name",
    "input_shapes", "input_dtypes", "input_formats",
    "output_shapes", "output_dtypes", "output_formats",
    "input_ori_shapes", "input_ori_formats",
    "output_ori_shapes", "output_ori_formats",
    "attributes", "input_data_ranges", "precision_tolerances",
    "absolute_precision",
    "output_inplace_indexes", "output_shape_unknown_indexes",
    "is_enabled", "remark", "soc_series", "priority",
    "dump_file_prefix", "manual_input_binaries", "manual_golden_binaries",
]

# 顶层字段（不加引号，直接文本）
_PLAIN_FIELDS = {"testcase_name", "network_name", "op_name", "remark"}


def _fmt_float(x):
    if x != x:  # nan
        return "float('nan')"
    if x == float("inf"):
        return "float('inf')"
    if x == float("-inf"):
        return "float('-inf')"
    return repr(x)


def _fmt_value(v):
    """把 python 值渲染为 CSV 单元格文本（tuple 内字符串带单引号）。"""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, str):
        return "'{}'".format(v)
    if isinstance(v, float):
        return _fmt_float(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, dict):
        items = ", ".join('"{}": {}'.format(k, _fmt_value(val)) for k, val in v.items())
        return "{" + items + "}"
    if isinstance(v, (tuple, list)):
        if len(v) == 1:
            return "(" + _fmt_value(v[0]) + ",)"
        return "(" + ", ".join(_fmt_value(x) for x in v) + ")"
    return str(v)


def _cell(col, value):
    if col in _PLAIN_FIELDS:
        return "" if value is None else str(value)
    return _fmt_value(value)


def write_csv(cases, out_path):
    rows = []
    for i, case in enumerate(cases):
        info = extract_case_info(case, i)
        rows.append([_cell(col, info[col]) for col in CSV_COLUMNS])
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
    return len(rows)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _load_cases(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["cases"] if isinstance(data, dict) and "cases" in data else data


def main():
    if len(sys.argv) < 2:
        print("用法: python ttk_extract_case_info.py <S5_json> [--csv <out.csv>]")
        sys.exit(1)
    json_path = sys.argv[1]
    csv_path = None
    if "--csv" in sys.argv:
        csv_path = sys.argv[sys.argv.index("--csv") + 1]

    cases = _load_cases(json_path)

    if csv_path:
        n = write_csv(cases, csv_path)
        print("[OK] wrote {} rows -> {}".format(n, csv_path))
        # 抽查第 0 条与最后一条
        for idx in (0, len(cases) - 1):
            info = extract_case_info(cases[idx], idx)
            print("--- case[{}] {} ---".format(idx, info["testcase_name"]))
            print("  input_shapes :", _fmt_value(info["input_shapes"]))
            print("  input_dtypes :", _fmt_value(info["input_dtypes"]))
            print("  output_shapes:", _fmt_value(info["output_shapes"]))
            print("  data_ranges  :", _fmt_value(info["input_data_ranges"]))
            print("  precision    :", _fmt_value(info["precision_tolerances"]))
            print("  remark       :", info["remark"])
    else:
        info = extract_case_info(cases[0], 0)
        print(json.dumps(
            {k: (_fmt_value(v) if not isinstance(v, (str, int, float, bool, type(None)))
                 else v)
             for k, v in info.items()},
            indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
