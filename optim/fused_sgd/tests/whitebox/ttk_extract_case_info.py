#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TTK kernel-mode case-info extractor for fused_sgd.

Directly reads S5_mapped_cases_*.json (Step 5 mapped tensor configs) and
converts each case into a flat dict keyed by TTK CSV column names.
No torch dependency.

Usage:
    python ttk_extract_case_info.py S5_mapped_cases_low.json                       # print case[0]
    python ttk_extract_case_info.py S5_mapped_cases_low.json --csv out.csv         # write CSV
"""

import csv
import json
import os
import random
import re
import sys

# ---------------------------------------------------------------------------
# Attribute names (from S2P1_operator_model.json §attributes / S5_mapping_spec.md).
# No const input for fused_sgd (no .ValueDepend() in fused_sgd_def.cpp).
# ---------------------------------------------------------------------------
ATTR_NAMES = [
    "weight_decay",
    "momentum",
    "lr",
    "dampening",
    "nesterov",
    "maximize",
    "is_first_step",
]

# Inplace inputs (aclnnFusedSgd doc GetWorkspaceSize param table «输入/输出» column):
#   paramsRef(0), gradsRef(1), momentumBufferListOptionalRef/x(2) -> «输入/输出»
#   gradScaleOptional(3) -> «输入» only
# TTK expects FLAT input indexes after tensor-list expansion (testcase_op.py:186):
# for tensorNum=N the three inplace lists (params/grads/x) flatten to input flat
# indexes 0..3N-1, aliased 1:1 by the 3N output sub-tensors (grad_scale=input 3N
# is not aliased). N=1 degenerates to (0, 1, 2).
def build_output_inplace_indexes(inputs):
    params = inputs.get("params")
    n = len(params) if isinstance(params, list) else 1
    return tuple(range(3 * n))

DTYPE_BYTES = {"float16": 2, "float32": 4, "bfloat16": 2, "int8": 1, "int4": 0.5, "int32": 4}
DTYPE_MAX = {"float16": 65504.0, "bfloat16": 3.3895e38, "float32": 3.4e38}

# Precision tolerance (rtol, atol) by output dtype.
PREC_TOL = {
    "float16": (0.001, 0.001),
    "bfloat16": (0.001, 0.001),
    "float32": (0.0001, 0.0001),
}

_rng = random.Random(42)


# ---------------------------------------------------------------------------
# data_range -> input_data_ranges mapping (03-kernel-extraction.md).
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Field builders.
# ---------------------------------------------------------------------------
def _is_dynamic(spec):
    return isinstance(spec, list)


def build_input_shapes(inputs):
    out = []
    for spec in inputs.values():
        if spec is None:
            out.append(None)
        elif _is_dynamic(spec):
            out.append(tuple(tuple(sub["shape"]) for sub in spec))
        else:
            out.append(tuple(spec["shape"]))
    return tuple(out)


def build_input_dtypes(inputs):
    out = []
    for spec in inputs.values():
        if spec is None:
            out.append(None)
        elif _is_dynamic(spec):
            # compressed nested: 1 dtype broadcast to all sub tensors
            out.append((spec[0]["dtype"],))
        else:
            out.append(spec["dtype"])
    return tuple(out)


def build_output_shapes(outputs):
    out = []
    for spec in outputs.values():
        if spec is None:
            out.append(None)
        elif _is_dynamic(spec):
            out.append(tuple(tuple(sub["shape"]) for sub in spec))
        else:
            out.append(tuple(spec["shape"]))
    return tuple(out)


def build_output_dtypes(outputs):
    out = []
    for spec in outputs.values():
        if spec is None:
            out.append(None)
        elif _is_dynamic(spec):
            out.append((spec[0]["dtype"],))
        else:
            out.append(spec["dtype"])
    return tuple(out)


def build_input_data_ranges(inputs):
    ranges = []
    for spec in inputs.values():
        if spec is None:
            ranges.append((None, None))
        elif _is_dynamic(spec):
            dr = spec[0].get("_data_range", "normal")
            dt = spec[0]["dtype"]
            vd = spec[0].get("_value_domain")
            r = _data_range_to_ttk(dr, dt, vd)
            # expanded nested: one range per sub tensor
            ranges.append(tuple(r for _ in spec))
        else:
            dr = spec.get("_data_range", "normal")
            dt = spec["dtype"]
            vd = spec.get("_value_domain")
            ranges.append(_data_range_to_ttk(dr, dt, vd))
    return tuple(ranges)


def build_precision_tolerances(outputs):
    tols = []
    for spec in outputs.values():
        if spec is None:
            continue
        if _is_dynamic(spec):
            dt = spec[0]["dtype"]
            tol = PREC_TOL.get(dt, (0.001, 0.001))
            tols.append(tuple(tol for _ in spec))
        else:
            dt = spec["dtype"]
            tols.append(PREC_TOL.get(dt, (0.001, 0.001)))
    return tuple(tols)


def build_attributes(params):
    return {k: params[k] for k in ATTR_NAMES if k in params}


def build_remark(case):
    params = case.get("params", {})
    group = params.get("_group", "default")
    cid = case.get("id", "")
    m = re.match(r"(?:case|network)\d+_(.+)$", cid)
    if m:
        return "group={}, data_range={}".format(group, m.group(1))
    return "group={}".format(group)


# ---------------------------------------------------------------------------
# Main extraction.
# ---------------------------------------------------------------------------
def extract_case_info(case, index):
    tensors = case["tensors"]
    inputs = tensors.get("inputs", {})
    outputs = tensors.get("outputs", {})
    params = case.get("params", {})

    n_in = len(inputs)
    n_out = len(outputs)

    return {
        "testcase_name": case.get("id", "auto_testcase_name_{}".format(index)),
        "network_name": None,
        "op_name": "fused_sgd",
        "input_shapes": build_input_shapes(inputs),
        "input_dtypes": build_input_dtypes(inputs),
        "input_formats": tuple("ND" for _ in range(n_in)),
        "output_shapes": build_output_shapes(outputs),
        "output_dtypes": build_output_dtypes(outputs),
        "output_formats": tuple("ND" for _ in range(n_out)),
        "input_ori_shapes": None,
        "input_ori_formats": None,
        "output_ori_shapes": None,
        "output_ori_formats": None,
        "attributes": build_attributes(params),
        "input_data_ranges": build_input_data_ranges(inputs),
        "precision_tolerances": build_precision_tolerances(outputs),
        "absolute_precision": 1e-8,
        "output_inplace_indexes": build_output_inplace_indexes(inputs),
        "output_shape_unknown_indexes": (),
        "is_enabled": True,
        "remark": build_remark(case),
        "soc_series": None,
        "priority": 0,
        "dump_file_prefix": None,
        "manual_input_binaries": (),
        "manual_golden_binaries": (),
    }


CSV_COLUMNS = [
    "testcase_name", "network_name", "op_name",
    "input_shapes", "input_dtypes", "input_formats",
    "output_shapes", "output_dtypes", "output_formats",
    "input_ori_shapes", "input_ori_formats",
    "output_ori_shapes", "output_ori_formats",
    "attributes", "input_data_ranges", "precision_tolerances",
    "absolute_precision", "output_inplace_indexes",
    "output_shape_unknown_indexes", "is_enabled", "remark",
    "soc_series", "priority", "dump_file_prefix",
    "manual_input_binaries", "manual_golden_binaries",
]

# Columns whose default should be rendered as an empty CSV cell when None.
_BLANK_WHEN_NONE = {
    "network_name", "input_ori_shapes", "input_ori_formats",
    "output_ori_shapes", "output_ori_formats", "soc_series",
    "dump_file_prefix",
}


def _fmt_cell(col, val):
    if val is None:
        return "" if col in _BLANK_WHEN_NONE else "None"
    if col in ("testcase_name", "op_name", "remark"):
        return "" if val is None else str(val)
    if col == "attributes":
        # dict with double-quoted keys
        items = ", ".join('"{}": {}'.format(k, _pyval(v)) for k, v in val.items())
        return "{" + items + "}"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, (tuple, list)):
        return _pyval(val)
    return str(val)


def _pyval(v):
    """Render a python value as it should appear inside a CSV tuple cell."""
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, str):
        return "'{}'".format(v)
    if isinstance(v, float):
        if v != v:
            return "float('nan')"
        if v == float("inf"):
            return "float('inf')"
        if v == float("-inf"):
            return "float('-inf')"
        return repr(v)
    if isinstance(v, int):
        return repr(v)
    if v is None:
        return "None"
    if isinstance(v, (tuple, list)):
        inner = ", ".join(_pyval(x) for x in v)
        if isinstance(v, tuple) and len(v) == 1:
            inner += ","
        return "(" + inner + ")"
    return str(v)


def write_csv(cases, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(CSV_COLUMNS)
        for idx, case in enumerate(cases):
            info = extract_case_info(case, idx)
            writer.writerow([_fmt_cell(c, info[c]) for c in CSV_COLUMNS])
    return len(cases)


def main():
    if len(sys.argv) < 2:
        print("usage: ttk_extract_case_info.py <S5_json> [--csv out.csv]")
        sys.exit(1)
    json_path = sys.argv[1]
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    cases = data["cases"] if isinstance(data, dict) else data

    if "--csv" in sys.argv:
        out = sys.argv[sys.argv.index("--csv") + 1]
        n = write_csv(cases, out)
        print("wrote {} rows -> {}".format(n, out))
    else:
        info = extract_case_info(cases[0], 0)
        print(json.dumps(info, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
