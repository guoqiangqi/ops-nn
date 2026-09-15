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
Single-axis precision test for cla_gate_quant (dual_axis_flag=False).

By default it reads the same dual-axis general TTK case list used by
test_precision_more_cases.py and runs every shape with dual_axis_flag=False, so the
single-axis test coverage is the same as the dual-axis coverage.

For each case:
  1. call the transformer fused implementation with dual_axis_flag=False:
       cann_ops_nn.cla_gate_quant(..., dual_axis_flag=False)
  2. call the unfused NPU small-op reference:
       sigmoid(gate) -> broadcast mul/add -> reshape [T, -1]
       -> torch_npu.npu_dynamic_mx_quant_with_dual_axis(...)
     and keep only the row-axis outputs (row_data/row_scale).

The fused single-axis op returns empty col_data/col_scale, so the comparison also
checks that these outputs remain empty.

Besides the TTK shapes, a compact branch-coverage set is appended for the
single-axis-specific full/partial, D128/D256, cross-token, scale-algorithm,
input/output dtype and rounding paths. One generated UB-batch boundary case is
also appended
(disable with --boundary-tiles 0):
  [T, N, D] = [75, AIV, 256]  ->  totalTiles = T*N = 75*AIV
Host tiling computes coreHint = totalTiles / 16 >= AIV (= totalCoreNum) and
perCore = ceil(totalTiles / AIV) = 75, so every core owns exactly 75 1x256
tiles.  75 > 64 means the batch needs two FP32 sigmoid VFs while still fitting
into a single UB batch, i.e. host tiling keeps batchSize == maxTilesPerCore and
skips the sigmoid-quantum rounding.  Run it with the host log enabled to confirm
the selected tiling:
  ASCEND_GLOBAL_LOG_LEVEL=1 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
    python test_precision_more_cases_single_axis.py --no-csv-cases
and look for "ClaGateQuant tiling: ... batchCount=1, batchSize=75".

Examples:
  python test_precision_more_cases_single_axis.py
  python test_precision_more_cases_single_axis.py --dtype bf16
  python test_precision_more_cases_single_axis.py --dtype fp16 --scale-alg 0 --limit 3
  python test_precision_more_cases_single_axis.py --no-csv-cases --aiv-cores 64
"""

import argparse
import ast
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch_npu
import cann_ops_nn


# This shared-CSV case violates the operator's N <= 128 contract and is not a
# valid single-axis precision case. Keep it available to its original suite,
# but do not import it into this script.
EXCLUDED_SINGLE_AXIS_CASES = {
    "ClaGateQuant_bf16_T1024_N256_D128_e4m3fn_alg0_rint",
}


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

def _small_op_single_axis(global_out, local_out, global_gate_logits, local_gate_logits, *,
                          scale_alg=1, dst_type=36, round_mode="rint"):
    """Unfused NPU small-op row-axis reference for single-axis mode."""
    orig_dtype = global_out.dtype
    if global_gate_logits.dim() == global_out.dim():
        global_gate_logits = global_gate_logits.squeeze(-1)
        local_gate_logits = local_gate_logits.squeeze(-1)

    global_scale = torch.sigmoid(global_gate_logits.to(torch.float32)).unsqueeze(-1)
    local_scale = torch.sigmoid(local_gate_logits.to(torch.float32)).unsqueeze(-1)
    merged = (
        global_out.to(torch.float32) * global_scale
        + local_out.to(torch.float32) * local_scale
    ).to(orig_dtype)
    merged = merged.reshape(merged.shape[0], -1)

    # Single-axis mode: only row-wise quant is produced by the small-op golden.
    row_data, row_scale = torch_npu.npu_dynamic_mx_quant(
        merged,
        round_mode=round_mode,
        dst_type=_dst_torch_dtype(dst_type),
        scale_alg=scale_alg,
    )
    torch.npu.synchronize()

    # Single-axis fused op does not produce col_data/col_scale.
    col_data = torch.empty((0,), dtype=row_data.dtype, device=row_data.device)
    col_scale = torch.empty((0,), dtype=row_scale.dtype, device=row_scale.device)
    return row_data, row_scale, col_data, col_scale


def _rand_tensor(gen, shape, low, high, dtype):
    if low == high:
        return torch.full(shape, low, dtype=dtype)
    return (torch.rand(shape, generator=gen, dtype=torch.float32) * (high - low) + low).to(dtype)


def _load_ttk_single_axis_cases(case_file):
    with open(case_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cases = []
        for row in reader:
            if str(row.get("is_enabled", "True")).strip().lower() == "false":
                continue
            if row["testcase_name"] in EXCLUDED_SINGLE_AXIS_CASES:
                continue
            input_dtypes = ast.literal_eval(row["input_dtypes"])
            shapes = ast.literal_eval(row["input_ori_shapes"])
            attrs = ast.literal_eval(row["attributes"])
            ranges = ast.literal_eval(row["input_data_ranges"])
            # Force single-axis mode even if the source CSV was generated for
            # dual-axis. This lets the single-axis script reuse all dual-axis shapes.
            cases.append({
                "name": "SingleAxis_" + row["testcase_name"],
                "input_dtype": input_dtypes[0],
                "global_out_shape": tuple(shapes[0]),
                "local_out_shape": tuple(shapes[1]),
                "global_gate_shape": tuple(shapes[2]),
                "local_gate_shape": tuple(shapes[3]),
                "dst_type": int(attrs["dst_type"]),
                "scale_alg": int(attrs["scale_alg"]),
                "round_mode": attrs.get("round_mode", "rint"),
                "dual_axis_flag": False,
                "ranges": [tuple(r) for r in ranges],
            })
        return cases


def _make_branch_case(name, dtype_name, t, n, d, dst_type, scale_alg, round_mode="rint"):
    """Build one focused case for a single-axis kernel branch."""
    return {
        "name": f"SingleAxis_Branch_{name}",
        "input_dtype": dtype_name,
        "global_out_shape": (t, n, d),
        "local_out_shape": (t, n, d),
        "global_gate_shape": (t, n),
        "local_gate_shape": (t, n),
        "dst_type": dst_type,
        "scale_alg": scale_alg,
        "round_mode": round_mode,
        "dual_axis_flag": False,
        "ranges": [(-2, 2), (-2, 2), (-8, 8), (-8, 8)],
    }


def _make_branch_coverage_cases():
    """Minimal cases that make every meaningful single-axis path explicit."""
    specs = (
        # Only one global 128-element partial tile; cover both gate-copy forms,
        # both scale algorithms and FP8/FP4 partial copy-out.
        ("PartialOnly_Bf16_Alg1_E4M3", "bfloat16", 1, 1, 128, 36, 1, "rint"),
        ("PartialOnly_Fp16_Alg0_E5M2", "float16", 1, 1, 128, 35, 0, "rint"),
        ("PartialOnly_Bf16_Alg0_E2M1", "bfloat16", 1, 1, 128, 40, 0, "rint"),

        # A full D128 tile followed by the global partial tile. This directly
        # covers the alg1 non-compact tail that previously failed at offset 256.
        ("FullAndPartial_Bf16_Alg1_E4M3", "bfloat16", 1, 3, 128, 36, 1, "rint"),

        # Odd N forces a 256 tile to pair the last head of one token with the
        # first head of the next. Cover no-tail and final-tail variants.
        ("CrossTokenNoTail_Bf16_Alg1_E4M3", "bfloat16", 2, 3, 128, 36, 1, "rint"),
        ("CrossTokenNoTail_Fp16_Alg0_E4M3", "float16", 2, 3, 128, 36, 0, "rint"),
        ("CrossTokenWithTail_Fp16_Alg0_E5M2", "float16", 3, 3, 128, 35, 0, "rint"),

        # Full D128 FP4 paths cover both packed formats and non-rint modes.
        ("FullD128_Bf16_E2M1_Floor", "bfloat16", 1, 2, 128, 40, 0, "floor"),
        ("FullD128_Fp16_E1M2_Round", "float16", 1, 2, 128, 41, 0, "round"),

        # D256 has one gate per tile; cover both scale algorithms and FP8 types.
        ("FullD256_Bf16_Alg0_E4M3", "bfloat16", 2, 1, 256, 36, 0, "rint"),
        ("FullD256_Fp16_Alg1_E5M2", "float16", 2, 1, 256, 35, 1, "rint"),
    )
    return [_make_branch_case(*spec) for spec in specs]


# Tiles per core targeted by the generated boundary case.  75 is deliberately
# above the 64 gate scalars handled by one FP32 sigmoid VF, so the batch spans
# two VFs while a single UB batch still holds the whole per-core workload.
BOUNDARY_TILES = 75
# Ascend950 reference configuration (same numbers as the host tiling UT mock in
# tests/ut/op_host/arch35/test_cla_gate_quant_tiling.cpp), only used when the
# device properties cannot report the vector core count.
DEFAULT_AIV_CORES = 64


def _detect_aiv_core_num(device_index):
    """Best-effort query of the AIV (vector core) count: (count, source)."""
    try:
        props = torch_npu.npu.get_device_properties(device_index)
    except Exception as exc:  # noqa: BLE001
        return None, f"get_device_properties failed ({exc})"
    for attr in ("vector_core_num", "num_vector_core", "aiv_num", "ailite_core_num"):
        value = getattr(props, attr, None)
        if value is None:
            continue
        try:
            cores = int(value)
        except (TypeError, ValueError):
            continue
        if cores > 0:
            return cores, f"device_properties.{attr}"
    available = [name for name in dir(props) if not name.startswith("_")]
    return None, f"device properties expose no vector core count (fields: {available})"


def _make_batch_boundary_case(tiles_per_core, aiv_cores, dtype_name, dst_type, scale_alg, round_mode="rint"):
    """Shape whose per-core tile count equals `tiles_per_core` exactly.

    Host tiling (`CalcTailAxisTiling`) uses
        coreHint    = T*K*sizeof(x) / 4096 / 2 = totalTiles / 16
        usedCoreNum = min(AIV, coreHint)
        perCore     = ceil(totalTiles / usedCoreNum)
    Choosing D=256 (one head per 1x256 tile) and
        T = tiles_per_core, N = AIV   ->  totalTiles = tiles_per_core * AIV
    gives coreHint = tiles_per_core*AIV/16 >= AIV, so usedCoreNum == AIV and
    perCore == tiles_per_core.  K = N*D is a multiple of the 256 column block,
    hence there is no column tail and the per-core run is one contiguous
    full-width run that host tiling never splits unless UB forces it.
    """
    rows = tiles_per_core
    heads = aiv_cores
    head_dim = 256
    if heads > 128:
        # N is limited to 128 by the op; keep the same total tile count with a
        # single head column instead (75*AIV rows of one 1x256 tile).
        rows = tiles_per_core * aiv_cores
        heads = 1
    return {
        "name": f"SingleAxis_BatchBoundary_T{rows}_N{heads}_D{head_dim}_tiles{tiles_per_core}",
        "input_dtype": dtype_name,
        "global_out_shape": (rows, heads, head_dim),
        "local_out_shape": (rows, heads, head_dim),
        "global_gate_shape": (rows, heads),
        "local_gate_shape": (rows, heads),
        "dst_type": dst_type,
        "scale_alg": scale_alg,
        "round_mode": round_mode,
        "dual_axis_flag": False,
        "ranges": [(-2, 2), (-2, 2), (-8, 8), (-8, 8)],
    }


def _make_case_inputs(case, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype_name = case["input_dtype"]
    if dtype_name == "bfloat16":
        dtype = torch.bfloat16
    elif dtype_name == "float16":
        dtype = torch.float16
    else:
        raise ValueError(f"unsupported TTK input dtype: {dtype_name}")

    global_out = _rand_tensor(gen, case["global_out_shape"], case["ranges"][0][0], case["ranges"][0][1], dtype)
    local_out = _rand_tensor(gen, case["local_out_shape"], case["ranges"][1][0], case["ranges"][1][1], dtype)
    global_gate = _rand_tensor(gen, case["global_gate_shape"], case["ranges"][2][0], case["ranges"][2][1], dtype)
    local_gate = _rand_tensor(gen, case["local_gate_shape"], case["ranges"][3][0], case["ranges"][3][1], dtype)
    return global_out, local_out, global_gate, local_gate


def _tensor_bytes(tensor):
    return tensor.detach().cpu().view(torch.uint8).numpy().tobytes()


def _outputs_match(actual, golden, max_preview=5):
    names = ("row_data", "row_scale", "col_data", "col_scale")
    mismatches = {}
    for name, actual_t, golden_t in zip(names, actual, golden):
        if actual_t.shape != golden_t.shape:
            mismatches[name] = {"shape": (tuple(actual_t.shape), tuple(golden_t.shape))}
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
                        help="TTK CSV used as the source shape list; dual_axis_flag is forced to False")
    parser.add_argument("--limit", type=int, default=0,
                        help="limit number of cases (0 means all)")
    parser.add_argument("--device", type=int, default=6, help="NPU device id")
    parser.add_argument("--seed", type=int, default=20260905, help="random seed base")
    parser.add_argument("--aiv-cores", type=int, default=0,
                        help="AIV core count used to build the generated boundary case; "
                             "0 queries the device properties")
    parser.add_argument("--boundary-tiles", type=int, default=BOUNDARY_TILES,
                        help=f"tiles per core targeted by the generated boundary case "
                             f"(default {BOUNDARY_TILES}; 0 disables the extra case)")
    parser.add_argument("--no-csv-cases", action="store_true",
                        help="skip the TTK CSV cases and run branch-coverage/generated cases only")
    args = parser.parse_args()

    cases = [] if args.no_csv_cases else _load_ttk_single_axis_cases(args.case_file)
    cases.extend(_make_branch_coverage_cases())
    if args.dtype != "all":
        dtype_map = {"bf16": "bfloat16", "fp16": "float16"}
        cases = [c for c in cases if c["input_dtype"] == dtype_map[args.dtype]]
    if args.scale_alg is not None:
        cases = [c for c in cases if c["scale_alg"] == args.scale_alg]
    if args.limit > 0:
        cases = cases[:args.limit]
    if not cases and args.boundary_tiles <= 0:
        parser.error("No TTK single-axis case matched the current filters")

    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    # Generated UB-batch boundary case: exactly `--boundary-tiles` 1x256 tiles
    # per core, so host tiling selects batchSize == maxTilesPerCore and keeps the
    # whole per-core workload in one batch (no sigmoid-quantum rounding).
    boundary_note = "disabled"
    if args.boundary_tiles > 0:
        if args.aiv_cores > 0:
            aiv_cores, source = args.aiv_cores, "--aiv-cores"
        else:
            aiv_cores, source = _detect_aiv_core_num(args.device)
            if not aiv_cores:
                print(f"[WARN] {source}; falling back to AIV={DEFAULT_AIV_CORES} for the "
                      f"boundary case, pass --aiv-cores to override")
                aiv_cores, source = DEFAULT_AIV_CORES, f"default AIV={DEFAULT_AIV_CORES}"
        if aiv_cores < 1:
            boundary_note = f"skipped (invalid AIV core count {aiv_cores} from {source})"
            print(f"[WARN] boundary case skipped: invalid AIV core count from {source}")
        else:
            dtype_name = {"bf16": "bfloat16", "fp16": "float16", "all": "bfloat16"}[args.dtype]
            scale_alg = 0 if args.scale_alg is None else args.scale_alg
            boundary_case = _make_batch_boundary_case(args.boundary_tiles, aiv_cores, dtype_name, 36, scale_alg)
            cases.append(boundary_case)
            t, n, d = boundary_case["global_out_shape"]
            boundary_note = (f"{boundary_case['name']} (T={t}, N={n}, D={d}, K={n * d}, "
                             f"dst_type=36, scale_alg={scale_alg}, "
                             f"{args.boundary_tiles} tiles/core with AIV={aiv_cores} from {source})")

    failures = []
    total = 0
    print("=" * 100)
    print("CLA gate single-axis MX quant precision test (TTK-aligned cases)")
    print(f"device      : {device}")
    print(f"case file   : {args.case_file}")
    print(f"total cases : {len(cases)}")
    print(f"boundary    : {boundary_note}")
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
                dual_axis_flag=False,
            )
            golden = _small_op_single_axis(
                go, lo, gg, lg,
                scale_alg=case["scale_alg"],
                dst_type=case["dst_type"],
                round_mode=case["round_mode"],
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
