#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""TTK kernel-mode case-info extractor for dynamic_quant_update_scatter.

Reads a Step 5 mapped-cases JSON (S5_mapped_cases_low.json /
S5_mapped_cases_high.json) and converts each case into the flat dict / CSV row
format consumed by ``python3 -m ttk kernel`` (UniversalTestcaseStructure).

Usage:
    python ttk_extract_case_info.py <cases.json>              # print case[0]
    python ttk_extract_case_info.py <cases.json> --csv <out>  # write CSV
"""

import csv
import json
import math
import os
import random
import sys

OP_NAME = "dynamic_quant_update_scatter"

# CSV column order (26 columns, kernel mode) -- must not be reordered.
KERNEL_COLUMNS = [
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

# Per-output precision tolerance (rtol, atol) keyed by dtype.
#   float16 / bfloat16 -> (0.001, 0.001)   (03-kernel-extraction.md)
#   float32            -> (0.0001, 0.0001) (03-kernel-extraction.md)
#   int8               -> (0.0, 1.0)       one-unit tolerance for the quantized
#                                          INT8 output, per the operator design
#                                          doc dynamic_quant_update_scatter_arch35_design.md
#                                          section 7 ("one-unit comparison tolerance").
PRECISION = {
    "float16": (0.001, 0.001),
    "bfloat16": (0.001, 0.001),
    "float32": (0.0001, 0.0001),
    "int8": (0.0, 1.0),
}

DTYPE_MAX = {"float16": 65504.0, "bfloat16": 3.3895e38, "float32": 3.4e38}
_rng = random.Random(42)


def _load_attr_names(json_path):
    """ATTR_NAMES = attribute names declared in S2P1_operator_model.json.

    No const inputs exist for this operator (no .ValueDepend() in *_def.cpp).
    """
    model_path = os.path.join(os.path.dirname(os.path.abspath(json_path)),
                              "S2P1_operator_model.json")
    if os.path.isfile(model_path):
        with open(model_path, "r", encoding="utf-8") as f:
            model = json.load(f)
        return [a["name"] for a in model.get("attributes", [])]
    return ["reduce", "axis"]


def _clamp_to_domain(rng, value_domain):
    """Force a (min, max) pair inside a `range` _value_domain.

    The generic data_range table only consults _value_domain for the
    normal / negative / tiny_pos / near_zero rows; extreme, all_ones,
    with_inf and with_nan escape it. For `indices` that is fatal rather
    than merely inaccurate: the kernel feeds indices straight into the GM
    offset computation with no bounds check (regbase.h:97-118), so an
    out-of-domain value is an illegal access, not a wrong result. Clamp
    every data_range against the domain instead.
    """
    if not value_domain or value_domain.get("type") != "range":
        return rng
    lo, hi = value_domain.get("min"), value_domain.get("max")
    if lo is None or hi is None:
        return rng
    a, b = rng
    if not (math.isfinite(a) and math.isfinite(b)):
        return (lo, hi)          # inf / nan -> whole legal domain
    a = min(max(a, lo), hi)
    b = min(max(b, lo), hi)
    return (a, b) if a <= b else (b, a)


def _data_range_to_ttk(data_range, dtype_str, value_domain=None):
    return _clamp_to_domain(_data_range_to_ttk_raw(data_range, dtype_str, value_domain),
                            value_domain)


def _data_range_to_ttk_raw(data_range, dtype_str, value_domain=None):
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


#: Inputs that are *control quantities*: the kernel feeds their values straight
#: into address arithmetic, so a data_range label must never be allowed to steer
#: them. For these the per-case `_value_domain` IS the range -- unconditionally.
CONTROL_TENSORS = ("indices",)


def _pin_control_tensor(name, spec):
    """For a control tensor, return its full legal domain, ignoring _data_range.

    Rationale (dynamic_quant_update_scatter, verified against source):

    * `indices` values are used directly by GetOutputOffset()
      (op_kernel/arch35/dynamic_quant_update_scatter_regbase.h:97-118) to compute
      a GM offset, with no bounds check whatsoever. Any label-driven value is at
      best meaningless and at worst an illegal access.
    * The data_range label is *cosmetic* for this input anyway: the TTK `__input__`
      hook in tests/assets/golden.py regenerates indices unconditionally
      (honoured at ttk/core_modules/npu/op/input_generation.py:260-270), so the
      CSV range never reaches the kernel. Pinning therefore loses no coverage.
    * Pinning additionally removes a real semantic trap: the uniform `all_zero`
      label collapses indices to (0, 0). For rank-2 indices with updates_batch > 1
      (e.g. the paged-attention case network00008: var=(8,1,4096,576),
      indices=(8,2)) that means all 8 update batches target var batch 0 / axis 0 --
      an 8-way write collision whose order is undefined under reduce="update".
      Emitting the true domain (0, min(var_batch-1, var_axis-updates_axis)) keeps
      the CSV self-consistent and collision-free on its own merits, rather than
      relying on the plugin to paper over it.

    Returns None for non-control tensors so the caller falls through to the
    generic data_range mapping.
    """
    if name not in CONTROL_TENSORS:
        return None
    vd = spec.get("_value_domain")
    if not vd or vd.get("type") != "range":
        return None
    return (vd.get("min", 0), vd.get("max", 0))


def extract_case_info(case, index, attr_names):
    """Return a flat dict keyed by TTK CSV column names for one case."""
    tensors = case["tensors"]
    inputs = tensors["inputs"]
    outputs = tensors["outputs"]
    params = case.get("params", {})

    input_shapes = []
    input_dtypes = []
    input_formats = []
    input_data_ranges = []
    for name, spec in inputs.items():
        if spec is None:                      # absent OPTIONAL input (smooth_scales)
            input_shapes.append(None)
            input_dtypes.append(None)
            input_formats.append("ND")
            input_data_ranges.append((None, None))
        else:                                 # REQUIRED tensor
            input_shapes.append(tuple(spec["shape"]))
            input_dtypes.append(spec["dtype"])
            input_formats.append("ND")
            input_data_ranges.append(
                _pin_control_tensor(name, spec)
                or _data_range_to_ttk(spec.get("_data_range", "normal"),
                                      spec["dtype"],
                                      spec.get("_value_domain"))
            )

    output_shapes = []
    output_dtypes = []
    output_formats = []
    precision_tolerances = []
    for spec in outputs.values():
        output_shapes.append(tuple(spec["shape"]))
        output_dtypes.append(spec["dtype"])
        output_formats.append("ND")
        precision_tolerances.append(PRECISION.get(spec["dtype"], (0.001, 0.001)))

    attributes = {k: params[k] for k in attr_names if k in params}

    # remark: group (tiling route) + optional data_range suffix from case id.
    group = params.get("_group", "")
    cid = case["id"]
    if "_" in cid:
        suffix = cid.split("_", 1)[1]
        remark = "group={}, data_range={}".format(group, suffix)
    else:
        remark = "group={}".format(group)

    return {
        "testcase_name": cid,
        "network_name": "",
        "op_name": OP_NAME,
        "input_shapes": tuple(input_shapes),
        "input_dtypes": tuple(input_dtypes),
        "input_formats": tuple(input_formats),
        "output_shapes": tuple(output_shapes),
        "output_dtypes": tuple(output_dtypes),
        "output_formats": tuple(output_formats),
        "input_ori_shapes": None,
        "input_ori_formats": None,
        "output_ori_shapes": None,
        "output_ori_formats": None,
        "attributes": attributes,
        "input_data_ranges": tuple(input_data_ranges),
        "precision_tolerances": tuple(precision_tolerances),
        "absolute_precision": 1e-8,
        "output_inplace_indexes": (0, 1),
        "output_shape_unknown_indexes": (),
        "is_enabled": True,
        "remark": remark,
        "soc_series": None,
        "priority": 0,
        "dump_file_prefix": None,
        "manual_input_binaries": (),
        "manual_golden_binaries": (),
    }


def _fmt(value, column):
    """Render a field value into its CSV cell string."""
    if column == "attributes":
        # dict keys must be double-quoted (json), empty dict -> {}
        return json.dumps(value, ensure_ascii=False)
    if value is None:
        return ""            # leave-empty columns / absent ori fields
    if isinstance(value, bool):
        return str(value)    # True / False
    if isinstance(value, tuple):
        return repr(value)   # single-quoted strings, trailing comma on 1-tuples
    return str(value)


def to_row(info):
    return {col: _fmt(info[col], col) for col in KERNEL_COLUMNS}


def write_csv(cases, attr_names, out_path):
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=KERNEL_COLUMNS)
        writer.writeheader()
        for i, case in enumerate(cases):
            writer.writerow(to_row(extract_case_info(case, i, attr_names)))


def main():
    if len(sys.argv) < 2:
        print("usage: python ttk_extract_case_info.py <cases.json> [--csv <out>]")
        sys.exit(1)
    json_path = sys.argv[1]
    with open(json_path, "r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    attr_names = _load_attr_names(json_path)

    if "--csv" in sys.argv:
        out_path = sys.argv[sys.argv.index("--csv") + 1]
        write_csv(cases, attr_names, out_path)
        print("wrote {} rows -> {}".format(len(cases), out_path))
    else:
        info = extract_case_info(cases[0], 0, attr_names)
        for col in KERNEL_COLUMNS:
            print("{:28s} = {}".format(col, info[col]))


if __name__ == "__main__":
    main()
