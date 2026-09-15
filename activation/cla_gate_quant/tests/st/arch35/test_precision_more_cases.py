#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Generic-case precision test for cla_gate_quant.

The case list is loaded from the TTK kernel CSV so that this script covers the
same shapes/dtypes/dst_type/scale_alg/round_mode as the TTK cases.

For each case:
  1. call the transformer fused implementation:
       cann_ops_nn.cla_gate_quant(...)
  2. call the unfused NPU small-op reference:
       sigmoid gate -> broadcast mul/add -> reshape [T, -1]
       -> torch_npu.npu_dynamic_mx_quant_with_dual_axis(...)

The two outputs are compared byte-by-byte.

Besides the TTK CSV, every loaded case is also re-run with +Inf and -Inf
inputs so all shapes get special-value coverage.  A compact generated set
additionally covers NaN, +0/-0 and gate +/-Inf paths.  Disable all generated
cases with --no-special-cases, or run only generated cases with
--no-csv-cases.

Examples:
  python test_precision_more_cases.py
  python test_precision_more_cases.py --dtype bf16
  python test_precision_more_cases.py --dtype fp16 --scale-alg 1 --limit 20
  python test_precision_more_cases.py --dtype all --limit 6
  python test_precision_more_cases.py --no-csv-cases
  python test_precision_more_cases.py --no-special-cases
"""

import argparse
import ast
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch_npu
import cann_ops_nn


def _float8_dtype(dst_type):
    if dst_type == 35:
        return getattr(torch, "float8_e5m2", None) or getattr(torch_npu, "float8_e5m2", None)
    if dst_type == 36:
        return getattr(torch, "float8_e4m3fn", None) or getattr(torch_npu, "float8_e4m3fn", None)
    raise ValueError("FP4 should use torch_npu FP4 enum integers")


def _dst_torch_dtype(dst_type):
    if dst_type in (35, 36):
        return _float8_dtype(dst_type)
    if dst_type == 40:
        # torch_npu FP4 packed dtype enum, not GE dst_type 40.
        return 296
    if dst_type == 41:
        return 297
    raise ValueError(f"unsupported dst_type: {dst_type}")


def _dst_scalar_type(dst_type):
    """Map TTK/GE dst_type int to PTA ScalarType int enum."""
    mapping = {
        35: 23,   # torch.float8_e5m2
        36: 24,   # torch.float8_e4m3fn
        40: 296,  # torch_npu.float4_e2m1fn_x2
        41: 297,  # torch_npu.float4_e1m2fn_x2
    }
    if dst_type not in mapping:
        raise ValueError(f"unsupported dst_type: {dst_type}")
    return mapping[dst_type]


class _SpecialValueNodeTransformer(ast.NodeTransformer):
    """Rewrite inf/nan tokens and float('...') calls to numeric constants."""

    _NAMES = {
        "inf": float("inf"),
        "nan": float("nan"),
    }

    def visit_Name(self, node):
        if node.id in self._NAMES:
            return ast.copy_location(ast.Constant(value=self._NAMES[node.id]), node)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        func = node.func
        if (isinstance(func, ast.Name) and func.id == "float" and
                len(node.args) == 1 and not node.keywords):
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                try:
                    value = float(arg.value)
                except ValueError:
                    return node
                return ast.copy_location(ast.Constant(value=value), node)
        return node


def _literal_eval_special(text):
    """ast.literal_eval with support for inf, nan and float('inf') tokens."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        pass

    try:
        tree = ast.parse(text, mode="eval")
        tree = _SpecialValueNodeTransformer().visit(tree)
        ast.fix_missing_locations(tree)
        return ast.literal_eval(tree)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"unsupported literal: {text!r}") from exc


def _small_op(global_out, local_out, global_gate_logits, local_gate_logits, *,
              scale_alg=1, dst_type=36, round_mode="rint", quant_mode=1):
    """Unfused NPU small-op reference; this is the only golden used here."""
    orig_dtype = global_out.dtype
    if global_gate_logits.dim() == global_out.dim():
        # [T,N,1] (or legacy [S,B,N,1]) -> [T,N]
        global_gate_logits = global_gate_logits.squeeze(-1)
        local_gate_logits = local_gate_logits.squeeze(-1)
    global_scale = torch.sigmoid(global_gate_logits.to(torch.float32)).unsqueeze(-1)
    local_scale = torch.sigmoid(local_gate_logits.to(torch.float32)).unsqueeze(-1)
    merged = (
        global_out.to(torch.float32) * global_scale
        + local_out.to(torch.float32) * local_scale
    ).to(orig_dtype)
    merged = merged.reshape(merged.shape[0], -1)

    if quant_mode == 0:
        # Single-axis mode: only row-wise quant; col outputs are empty.
        row_data, row_scale = torch_npu.npu_dynamic_mx_quant(
            merged,
            round_mode=round_mode,
            dst_type=_dst_torch_dtype(dst_type),
            scale_alg=scale_alg,
        )
        torch.npu.synchronize()
        col_data = torch.empty((0,), dtype=row_data.dtype, device=row_data.device)
        col_scale = torch.empty((0,), dtype=row_scale.dtype, device=row_scale.device)
        return row_data, row_scale, col_data, col_scale

    return torch_npu.npu_dynamic_mx_quant_with_dual_axis(
        merged,
        round_mode=round_mode,
        dst_type=_dst_torch_dtype(dst_type),
        scale_alg=scale_alg,
    )


# Special-value pools used by the generated cases.  The fused operator and
# npu_dynamic_mx_quant must agree on this path: a block containing +/-Inf or
# NaN yields the E8M0 NaN scale marker and the quantized data is flushed to
# zero.  The pools are tiled over each shape so every 32-element quantization
# block sees special values, while finite and signed-zero entries keep the
# non-special branches in the same run.
SPECIAL_OUT_INF = (
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
    1.0,
    -1.0,
)
SPECIAL_OUT_NAN = (
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
    1.0,
    -1.0,
)
SPECIAL_FINITE = (
    0.0,
    -0.0,
    1.0,
    -1.0,
)
SPECIAL_GATE_INF = (
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
)
SPECIAL_ZERO = (
    0.0,
    -0.0,
)


def _special_tensor(shape, values, dtype):
    """Tile `values` over `shape` and cast the result to the input dtype."""
    values = tuple(values)
    if not values:
        raise ValueError("special value pool must not be empty")
    tiled = np.resize(np.asarray(values, dtype=np.float64), shape)
    return torch.tensor(tiled, dtype=dtype)


def _special_values_for_range(low, high):
    """Best-effort special-value pool for an unbounded CSV range.

    Handles exact infinities as well as rows such as (-1e1000, 1e1000), which
    ast.literal_eval turns into -inf/+inf.  Finite/nan entries are kept so a
    range with one infinite side still exercises mixed finite/special blocks.
    """
    values = []
    if math.isnan(low) or math.isnan(high):
        values.append(float("nan"))
    if low == float("-inf"):
        values.append(float("-inf"))
    if high == float("inf"):
        values.append(float("inf"))
    if not values:
        values.extend((low, high))

    values.extend((0.0, -0.0, 1.0, -1.0))
    if math.isfinite(low):
        values.append(low)
    if math.isfinite(high):
        values.append(high)
    return tuple(values)


def _rand_tensor(gen, shape, low, high, dtype):
    if low == high:
        return torch.full(shape, low, dtype=dtype)
    if not math.isfinite(low) or not math.isfinite(high):
        return _special_tensor(shape, _special_values_for_range(low, high), dtype)
    return (torch.rand(shape, generator=gen, dtype=torch.float32) * (high - low) + low).to(dtype)


def _load_ttk_cases(case_file):
    """Load the TTK kernel CSV cases used by run_ttk_kernel.sh."""
    with open(case_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cases = []
        for row in reader:
            if str(row.get("is_enabled", "True")).strip().lower() == "false":
                continue
            input_dtypes = ast.literal_eval(row["input_dtypes"])
            shapes = ast.literal_eval(row["input_ori_shapes"])
            attrs = ast.literal_eval(row["attributes"])
            ranges = _literal_eval_special(row["input_data_ranges"])
            cases.append({
                "name": row["testcase_name"],
                "input_dtype": input_dtypes[0],
                "global_out_shape": tuple(shapes[0]),
                "local_out_shape": tuple(shapes[1]),
                "global_gate_shape": tuple(shapes[2]),
                "local_gate_shape": tuple(shapes[3]),
                "dst_type": int(attrs["dst_type"]),
                "scale_alg": int(attrs["scale_alg"]),
                "round_mode": attrs.get("round_mode", "rint"),
                "dual_axis_flag": bool(attrs.get("dual_axis_flag", True)),
                "ranges": [tuple(r) for r in ranges],
            })
        return cases


def _make_special_case(name, dtype_name, shape, dst_type, scale_alg, *,
                       round_mode="rint", dual_axis_flag=True,
                       global_out_values=SPECIAL_OUT_INF,
                       local_out_values=None,
                       global_gate_values=SPECIAL_FINITE,
                       local_gate_values=None):
    """Build one generated case whose tensors are filled from special pools."""
    if local_out_values is None:
        local_out_values = global_out_values
    if local_gate_values is None:
        local_gate_values = global_gate_values
    t, n, d = shape
    return {
        "name": f"Special_{name}",
        "input_dtype": dtype_name,
        "global_out_shape": (t, n, d),
        "local_out_shape": (t, n, d),
        "global_gate_shape": (t, n),
        "local_gate_shape": (t, n),
        "dst_type": dst_type,
        "scale_alg": scale_alg,
        "round_mode": round_mode,
        "dual_axis_flag": dual_axis_flag,
        # Kept for compatibility/logging; the special-input branch below
        # ignores these bounds and uses `special_inputs` instead.
        "ranges": [(-2, 2), (-2, 2), (-8, 8), (-8, 8)],
        "special_inputs": {
            "global_out": tuple(global_out_values),
            "local_out": tuple(local_out_values),
            "global_gate": tuple(global_gate_values),
            "local_gate": tuple(local_gate_values),
        },
    }


def _make_special_value_cases():
    """Generated +/-Inf, NaN and signed-zero coverage.

    The finite TTK ranges cannot reach the special-value scale branches, so a
    compact set is appended to every run.  Both dual-axis and single-axis
    modes, both input dtypes, FP8/FP4 outputs, both scale algorithms and
    several rounding modes are represented.
    """
    specs = (
        dict(name="OutNanInf_Bf16_E4M3_Alg1_Dual",
             dtype_name="bfloat16", shape=(2, 8, 128), dst_type=36,
             scale_alg=1, round_mode="rint", dual_axis_flag=True,
             global_out_values=SPECIAL_OUT_NAN, local_out_values=SPECIAL_OUT_NAN,
             global_gate_values=SPECIAL_FINITE, local_gate_values=SPECIAL_FINITE),
        dict(name="OutNanInf_Fp16_E4M3_Alg0_Single",
             dtype_name="float16", shape=(2, 4, 128), dst_type=36,
             scale_alg=0, round_mode="rint", dual_axis_flag=False,
             global_out_values=SPECIAL_OUT_NAN, local_out_values=SPECIAL_OUT_NAN,
             global_gate_values=SPECIAL_FINITE, local_gate_values=SPECIAL_FINITE),
        dict(name="GatePosNegInf_Fp16_E4M3_Alg0_Dual",
             dtype_name="float16", shape=(3, 4, 128), dst_type=36,
             scale_alg=0, round_mode="rint", dual_axis_flag=True,
             global_out_values=SPECIAL_FINITE, local_out_values=SPECIAL_FINITE,
             global_gate_values=SPECIAL_GATE_INF, local_gate_values=SPECIAL_GATE_INF),
        dict(name="GatePosNegInf_Bf16_E4M3_Alg0_Single",
             dtype_name="bfloat16", shape=(2, 4, 256), dst_type=36,
             scale_alg=0, round_mode="rint", dual_axis_flag=False,
             global_out_values=SPECIAL_FINITE, local_out_values=SPECIAL_FINITE,
             global_gate_values=SPECIAL_GATE_INF, local_gate_values=SPECIAL_GATE_INF),
        dict(name="ZeroNegZero_Bf16_E2M1_Alg0_Dual",
             dtype_name="bfloat16", shape=(2, 4, 128), dst_type=40,
             scale_alg=0, round_mode="rint", dual_axis_flag=True,
             global_out_values=SPECIAL_ZERO, local_out_values=SPECIAL_ZERO,
             global_gate_values=SPECIAL_FINITE, local_gate_values=SPECIAL_FINITE),
    )
    return [_make_special_case(**spec) for spec in specs]


def _make_inf_variants(case):
    """Return +Inf and -Inf variants of one loaded TTK case.

    The shape, dtype, dst_type, scale_alg, round_mode and dual_axis_flag are
    preserved.  The output tensors are set to a constant infinity while the
    gates stay finite, so the merged value is exactly +/-Inf rather than
    `Inf * 0 = NaN`; gate +/-Inf is covered by the generated gate cases.
    """
    variants = []
    for tag, value in (("inf", float("inf")), ("neg_inf", float("-inf"))):
        variant = dict(case)
        variant["name"] = f"{case['name']}_{tag}"
        variant["special_inputs"] = {
            "global_out": (value,),
            "local_out": (value,),
            "global_gate": SPECIAL_FINITE,
            "local_gate": SPECIAL_FINITE,
        }
        variants.append(variant)
    return variants


def _make_case_inputs(case, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype_name = case["input_dtype"]
    if dtype_name == "bfloat16":
        dtype = torch.bfloat16
    elif dtype_name == "float16":
        dtype = torch.float16
    else:
        raise ValueError(f"unsupported TTK input dtype: {dtype_name}")

    special_inputs = case.get("special_inputs")
    if special_inputs:
        global_out = _special_tensor(
            case["global_out_shape"], special_inputs["global_out"], dtype)
        local_out = _special_tensor(
            case["local_out_shape"], special_inputs["local_out"], dtype)
        global_gate = _special_tensor(
            case["global_gate_shape"], special_inputs["global_gate"], dtype)
        local_gate = _special_tensor(
            case["local_gate_shape"], special_inputs["local_gate"], dtype)
        return global_out, local_out, global_gate, local_gate

    go_low, go_high = case["ranges"][0]
    lo_low, lo_high = case["ranges"][1]
    gg_low, gg_high = case["ranges"][2]
    lg_low, lg_high = case["ranges"][3]

    global_out = _rand_tensor(gen, case["global_out_shape"], go_low, go_high, dtype)
    local_out = _rand_tensor(gen, case["local_out_shape"], lo_low, lo_high, dtype)
    global_gate = _rand_tensor(gen, case["global_gate_shape"], gg_low, gg_high, dtype)
    local_gate = _rand_tensor(gen, case["local_gate_shape"], lg_low, lg_high, dtype)
    return global_out, local_out, global_gate, local_gate


def _tensor_bytes(tensor):
    return tensor.detach().cpu().view(torch.uint8).numpy().tobytes()


def _outputs_match(actual, golden, max_preview=5):
    names = ("row_data", "row_scale", "col_data", "col_scale")
    mismatches = {}
    for name, actual_t, golden_t in zip(names, actual, golden):
        if actual_t.shape != golden_t.shape:
            mismatches[name] = {
                "shape": (tuple(actual_t.shape), tuple(golden_t.shape)),
            }
            continue

        actual_bytes = _tensor_bytes(actual_t)
        golden_bytes = _tensor_bytes(golden_t)
        if actual_bytes == golden_bytes:
            continue

        actual_arr = np.frombuffer(actual_bytes, dtype=np.uint8).reshape(actual_t.shape)
        golden_arr = np.frombuffer(golden_bytes, dtype=np.uint8).reshape(golden_t.shape)
        diff = actual_arr != golden_arr
        mismatch_count = int(np.sum(diff))
        total = int(actual_arr.size)
        first_indices = np.flatnonzero(diff.ravel())[:max_preview]
        first = []
        for flat in first_indices:
            index = tuple(int(x) for x in np.unravel_index(int(flat), actual_arr.shape))
            first.append({
                "index": index,
                "actual": int(actual_arr[index]),
                "golden": int(golden_arr[index]),
            })
        mismatches[name] = {
            "count": mismatch_count,
            "total": total,
            "rate": mismatch_count / total,
            "first": first,
        }
    return mismatches


def _format_mismatch_detail(detail):
    if isinstance(detail, str):
        return detail
    if "shape" in detail:
        actual_shape, golden_shape = detail["shape"]
        return f"shape {actual_shape} != {golden_shape}"
    parts = [f"count={detail['count']}/{detail['total']}", f"rate={detail['rate']:.6%}"]
    if detail["first"]:
        samples = []
        for item in detail["first"]:
            samples.append(
                f"@{item['index']} actual=0x{item['actual']:02x} golden=0x{item['golden']:02x}"
            )
        parts.append("first=" + " | ".join(samples))
    return " ".join(parts)


def main():
    default_case_file = str(
        Path(__file__).resolve().parents[1] / "arch35/ttk_kernel_cla_gate_quant_general.csv"
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "all"), default="all",
                        help="filter by input dtype; default runs both bf16 and fp16")
    parser.add_argument("--scale-alg", type=int, choices=(0, 1), default=None,
                        help="filter by scale_alg; default follows the TTK CSV")
    parser.add_argument("--case-file", default=default_case_file,
                        help="TTK kernel CSV used as the case list")
    parser.add_argument("--limit", type=int, default=0,
                        help="limit number of final cases after special-value expansion (0 means all)")
    parser.add_argument("--device", type=int, default=6, help="NPU device id")
    parser.add_argument("--seed", type=int, default=20260905, help="random seed base")
    parser.add_argument("--no-csv-cases", action="store_true",
                        help="skip the TTK CSV cases and run generated special-value cases only")
    parser.add_argument("--no-special-cases", action="store_true",
                        help="do not append generated +/-Inf/NaN/zero special-value cases")
    args = parser.parse_args()

    base_cases = [] if args.no_csv_cases else _load_ttk_cases(args.case_file)
    cases = []
    for case in base_cases:
        cases.append(case)
        if not args.no_special_cases:
            cases.extend(_make_inf_variants(case))
    if not args.no_special_cases:
        cases.extend(_make_special_value_cases())
    if args.dtype != "all":
        dtype_map = {"bf16": "bfloat16", "fp16": "float16"}
        cases = [c for c in cases if c["input_dtype"] == dtype_map[args.dtype]]
    if args.scale_alg is not None:
        cases = [c for c in cases if c["scale_alg"] == args.scale_alg]
    if args.limit > 0:
        cases = cases[:args.limit]
    if not cases:
        parser.error("No case matched the current filters")

    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    failures = []
    total = 0
    print("=" * 100)
    print("CLA gate MX quant precision test (TTK-aligned cases)")
    print(f"device      : {device}")
    print(f"case file   : {args.case_file}")
    print(f"total cases : {len(cases)}")
    print("=" * 100)

    for case_idx, case in enumerate(cases):
        total += 1
        seed = args.seed + case_idx * 1000
        global_out, local_out, global_gate, local_gate = _make_case_inputs(case, seed)

        go = global_out.to(device)
        lo = local_out.to(device)
        gg = global_gate.to(device)
        lg = local_gate.to(device)

        try:
            fused = cann_ops_nn.cla_gate_quant(
                go, lo, gg, lg,
                round_mode=case["round_mode"],
                scale_alg=case["scale_alg"],
                dst_type=_dst_scalar_type(case["dst_type"]),
                input_attn_layout="TND",
                dual_axis_flag=case["dual_axis_flag"],
            )
            golden = _small_op(
                go, lo, gg, lg,
                scale_alg=case["scale_alg"],
                dst_type=case["dst_type"],
                round_mode=case["round_mode"],
                quant_mode=int(case["dual_axis_flag"]),
            )
            torch.npu.synchronize()
        except Exception as exc:  # noqa: BLE001
            failures.append((case, f"exception: {exc}"))
            print(f"[FAIL] {case['name']}: {exc}")
            continue

        mismatches = _outputs_match(fused, golden, max_preview=10)
        if mismatches:
            failures.append((case, mismatches))
            names = ", ".join(mismatches.keys())
            print(f"[FAIL] {case['name']} mismatched_outputs={names}")
            for name, detail in mismatches.items():
                print(f"      {name}: {_format_mismatch_detail(detail)}")
        else:
            print(f"[PASS] {case['name']}")

    print("=" * 100)
    if failures:
        print(f"Failed {len(failures)}/{total} cases.")
        for case, reason in failures[:50]:
            if isinstance(reason, str):
                print(f"  - {case['name']}: {reason}")
            else:
                print(f"  - {case['name']}: mismatched_outputs={list(reason.keys())}")
        return 1
    print(f"All {total} cases passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
