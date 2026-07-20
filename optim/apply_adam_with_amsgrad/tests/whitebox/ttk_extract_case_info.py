#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""ttk_extract_case_info.py — S5_mapped_cases_*.json -> TTK kernel-mode CSV.

用法:
    python3 ttk_extract_case_info.py S5_mapped_cases_low.json                 # 打印 case[0]
    python3 ttk_extract_case_info.py S5_mapped_cases_low.json --csv out.csv   # 生成 CSV

算子: apply_adam_with_amsgrad (fp32-only, ascend950/arch35)

权威源校验要点:
  * 输入顺序 (11, _def.cpp:33-106): var, m, v, vhat, beta1_power, beta2_power,
    lr, beta1, beta2, epsilon, grad
  * 输出端口 (1, _def.cpp:109): var，shape == 输入 var (infershape.cpp:31-40)。
    m/v/vhat 为算法性 inplace（kernel 写回输入 GM），无输出端口，禁止写入 output_*。
  * output_inplace_indexes = (0,): 输出端口 0 (var) 原地更新输入下标 0 (var)。
  * 6 个标量为 .ValueDepend(REQUIRED, DependScope::TILING) const input
    (_def.cpp:64/71/78/85/92/99)，host tiling 用 GetData<float>() 直读。其值必须经
    attributes 传给 TTK，否则 liboptiling.so 解引用空指针 -> SIGSEGV。
    值写为长度 1 的 list，使 _resolve_const_value (op_interface.py:121-122) 推出的
    shape 为 (1,)，与 input_shapes 一致。
  * 6 个标量的 input_data_ranges 取 (None, None): 其随机值会被 attributes 覆写
    (input_generation.py:257-259 顺序: 随机生成 -> attributes 覆写 -> input 插件)。
  * 属性 use_locking 经 S5 判定为「不参与」(tiling 仅存 TilingData.useLocking，
    kernel 从不读取)，未注入 params，故不写入 attributes。
"""
import argparse
import csv
import json
import os
import random
import sys

OP_NAME = "apply_adam_with_amsgrad"

# _def.cpp 中 .ValueDepend(REQUIRED, DependScope::TILING) 标记的 6 个 const input。
# 同时是 S5_mapping_spec.md §属性/§const input 节列出的全部名称
# (use_locking 判定为不参与，不在此列)。
ATTR_NAMES = ("beta1_power", "beta2_power", "lr", "beta1", "beta2", "epsilon")

# _def.cpp 输入注册顺序（校验用）
INPUT_ORDER = ("var", "m", "v", "vhat", "beta1_power", "beta2_power",
               "lr", "beta1", "beta2", "epsilon", "grad")
OUTPUT_ORDER = ("var",)

DTYPE_MAX = {"float16": 65504.0, "bfloat16": 3.3895e38, "float32": 3.4e38}
# 输出 dtype -> (rtol, atol)
PRECISION = {"float16": (0.001, 0.001), "bfloat16": (0.001, 0.001),
             "float32": (0.0001, 0.0001)}

_rng = random.Random(42)

CSV_COLUMNS = [
    "testcase_name", "network_name", "op_name", "input_shapes", "input_dtypes",
    "input_formats", "output_shapes", "output_dtypes", "output_formats",
    "input_ori_shapes", "input_ori_formats", "output_ori_shapes",
    "output_ori_formats", "attributes", "input_data_ranges",
    "precision_tolerances", "absolute_precision", "output_inplace_indexes",
    "output_shape_unknown_indexes", "is_enabled", "remark", "soc_series",
    "priority", "dump_file_prefix", "manual_input_binaries",
    "manual_golden_binaries",
]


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
        return (1, float('inf'))
    elif data_range == "with_nan":
        return (float('nan'), float('nan'))
    return (-2, 2)


def _remark(case):
    """group={group}[, data_range={suffix}]，suffix 取 case id 中 (case|network)\\d+ 之后的部分。"""
    group = case["params"].get("_group", "unknown")
    cid = case["id"]
    head, sep, suffix = cid.partition("_")
    if sep and suffix:
        return "group=%s, data_range=%s" % (group, suffix)
    return "group=%s" % group


def extract_case_info(case, index):
    """返回扁平 dict，key 对应 TTK CSV 列名。"""
    tensors = case["tensors"]
    inputs = tensors["inputs"]
    outputs = tensors["outputs"]
    params = case["params"]

    input_shapes, input_dtypes, input_ranges = [], [], []
    for name, spec in inputs.items():
        if spec is None:
            input_shapes.append(None)
            input_dtypes.append(None)
            input_ranges.append((None, None))
            continue
        input_shapes.append(tuple(spec["shape"]))
        input_dtypes.append(spec["dtype"])
        if name in ATTR_NAMES:
            # const input: 值由 attributes 覆写，不参与随机生成
            input_ranges.append((None, None))
        else:
            input_ranges.append(_data_range_to_ttk(
                spec.get("_data_range", "normal"), spec["dtype"],
                spec.get("_value_domain")))

    output_shapes, output_dtypes, tolerances = [], [], []
    for _name, spec in outputs.items():
        output_shapes.append(tuple(spec["shape"]))
        output_dtypes.append(spec["dtype"])
        tolerances.append(PRECISION.get(spec["dtype"], (0.001, 0.001)))

    # const input 的值 -> attributes，元素个数 1，key 为输入名
    attributes = {}
    for name in ATTR_NAMES:
        if name in params:
            attributes[name] = [float(params[name])]

    return {
        "testcase_name": case["id"],
        "network_name": None,
        "op_name": OP_NAME,
        "input_shapes": tuple(input_shapes),
        "input_dtypes": tuple(input_dtypes),
        "input_formats": tuple("ND" for _ in input_shapes),
        "output_shapes": tuple(output_shapes),
        "output_dtypes": tuple(output_dtypes),
        "output_formats": tuple("ND" for _ in output_shapes),
        "input_ori_shapes": None,
        "input_ori_formats": None,
        "output_ori_shapes": None,
        "output_ori_formats": None,
        "attributes": attributes,
        "input_data_ranges": tuple(input_ranges),
        "precision_tolerances": tuple(tolerances),
        "absolute_precision": 1e-8,
        # 输出端口 0 (var) 原地更新输入下标 0 (var)
        "output_inplace_indexes": (0,),
        "output_shape_unknown_indexes": (),
        "is_enabled": True,
        "remark": _remark(case),
        "soc_series": None,
        "priority": 0,
        "dump_file_prefix": None,
        "manual_input_binaries": (),
        "manual_golden_binaries": (),
    }


def _fmt(value):
    """Python 值 -> CSV 单元格文本（eval 可解析的字面量）。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, dict):
        items = ", ".join('"%s": %s' % (k, _lit(v)) for k, v in value.items())
        return "{%s}" % items
    if isinstance(value, tuple):
        return _lit(value)
    return _lit(value)


def _lit(value):
    """Python 字面量文本（字符串带单引号，float 保精度，单元素 tuple 带尾逗号）。"""
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return "'%s'" % value
    if isinstance(value, float):
        if value != value:
            return "float('nan')"
        if value == float('inf'):
            return "float('inf')"
        if value == float('-inf'):
            return "float('-inf')"
        return repr(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (tuple, list)):
        inner = ", ".join(_lit(v) for v in value)
        if isinstance(value, list):
            return "[%s]" % inner
        if len(value) == 1:
            return "(%s,)" % inner
        return "(%s)" % inner
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json_file")
    parser.add_argument("--csv", dest="csv_path", default=None)
    args = parser.parse_args()

    with open(args.json_file, encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    if not args.csv_path:
        info = extract_case_info(cases[0], 0)
        for col in CSV_COLUMNS:
            print("%-30s %r" % (col, info[col]))
        return

    with open(args.csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(CSV_COLUMNS)
        for i, case in enumerate(cases):
            info = extract_case_info(case, i)
            writer.writerow([_fmt(info[col]) for col in CSV_COLUMNS])
    print("wrote %d cases -> %s" % (len(cases), args.csv_path))


if __name__ == "__main__":
    main()
