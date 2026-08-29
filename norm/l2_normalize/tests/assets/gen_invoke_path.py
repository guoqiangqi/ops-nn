#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
#
# Generate the L2Normalize GEIR-pathway case set (invoke_path deliverable).
#
# GEIR reuses the kernel CSV schema and the same golden assets; only the CLI subcommand differs
# (`python3 -m ttk geir -i <csv> --plugin tests/assets`). This set is deliberately separate from the
# functional generalization set: it must cover the GEIR pathway's whole declared support surface on
# its own (dtype x rank x axis form x template mode x boundary), plus DFX, in >= 50 cases.
#
# Support surface covered (public REG_OP + l2_normalize_def.cpp + README.md):
#   dtype      : float16 / float32
#   format     : ND
#   rank       : 1D - 8D
#   axis       : last / negative / first / middle / adjacent-multi / non-adjacent-multi /
#                all-axes / empty(no reduction) / unsorted-unique / length-1-only
#   eps        : default 1e-4 plus the sqrt(eps) floor branch
#   mode       : 1 full-load, 2 split-D, 3 strided, 4 elementwise
#   DFX        : exact NaN / +/-Inf / +/-0 injection with contract-valid shapes/attrs
#
# The process requires the 100-case finite cross-check batch to run before DFX.
# This generator therefore writes two files:
#   python3 gen_invoke_path.py [crosscheck_out.csv] [dfx_out.csv] [non_contract_out.csv]

import ast
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_generalization import HDR, DTYPES, TAG, MODE_NAMES, classify  # noqa: E402

OP_NAME = "l2_normalize"
DEFAULT_EPS = 0.0001
RANGE_NORMAL = [-1, 1]
RANGE_TINY = [-0.0005, 0.0005]


def make_row(
    name,
    dtype,
    shape,
    axis,
    eps,
    rng_range,
    remark,
    axis_present=True,
    eps_present=True,
):
    rtol, atol = DTYPES[dtype]
    shp = tuple(int(s) for s in shape)
    attributes = {}
    if axis_present:
        attributes["axis"] = [int(a) for a in axis]
    if eps_present:
        attributes["eps"] = eps
    row = {
        "testcase_name": name,
        "network_name": "UNKNOWN",
        "op_name": OP_NAME,
        "input_shapes": repr((shp,)),
        "input_dtypes": repr((dtype,)),
        "input_formats": repr(("ND",)),
        "output_shapes": repr((shp,)),
        "output_dtypes": repr((dtype,)),
        "output_formats": repr(("ND",)),
        "input_ori_shapes": repr((shp,)),
        "input_ori_formats": repr(("ND",)),
        "output_ori_shapes": "",
        "output_ori_formats": "",
        "attributes": repr(attributes),
        "input_data_ranges": repr([list(rng_range)]),
        "precision_tolerances": repr(((rtol, rtol),)),
        "absolute_precision": atol,
        "output_inplace_indexes": "()",
        "output_shape_unknown_indexes": "()",
        "is_enabled": "1",
        "remark": remark,
        "soc_series": "",
        "priority": "",
        "dump_file_prefix": "",
        "manual_input_binaries": "()",
        "manual_golden_binaries": "()",
    }
    return [row[c] for c in HDR]


def add(
    rows,
    seen,
    dtype,
    shape,
    axis,
    tag,
    eps=DEFAULT_EPS,
    rng_range=RANGE_NORMAL,
    *,
    axis_present=True,
    eps_present=True,
):
    mode, outer, dlen, inner, run_num = classify(shape, axis)
    shp_s = "x".join(str(s) for s in shape)
    base = f"{OP_NAME}_geir_{tag}_{TAG[dtype]}_m{mode}_{shp_s}"
    name = base
    n = 1
    while name in seen:
        n += 1
        name = f"{base}_{n}"
    seen.add(name)
    remark = (
        f"mode{mode}({MODE_NAMES[mode]}) {dtype} shape[{shp_s}] "
        f"axis={'<default []>' if not axis_present else list(axis)} "
        f"eps={'<default 1e-4>' if not eps_present else eps} "
        f"outer={outer} D={dlen} inner={inner} runNum={run_num}"
    )
    rows.append(
        make_row(
            name,
            dtype,
            shape,
            axis,
            eps,
            rng_range,
            remark,
            axis_present,
            eps_present,
        )
    )


def build(rows, seen):
    both = list(DTYPES)

    # --- mode 1 full-load: rank / alignment / core-count sweep -----------------------------
    for dt in both:
        add(rows, seen, dt, (1, 1), [1], "full_min")
        add(rows, seen, dt, (1, 128), [1], "full_1row_aligned")
        add(rows, seen, dt, (7, 17), [1], "full_tail_misalign")
        add(rows, seen, dt, (64, 256), [-1], "full_negaxis")
        add(rows, seen, dt, (512, 511), [1], "full_multicore_odd")
        add(rows, seen, dt, (2048, 32), [1], "full_deep_multicore")
        add(rows, seen, dt, (13, 6144), [1], "full_at_threshold")
        add(rows, seen, dt, (1024,), [0], "full_rank1")
        add(rows, seen, dt, (3, 4, 5), [2], "full_rank3_lastaxis")
        add(rows, seen, dt, (2, 3, 4, 5), [-1], "full_rank4_negaxis")
        add(rows, seen, dt, (2, 2, 2, 2, 2, 8), [5], "full_rank6")
        add(rows, seen, dt, (2, 2, 2, 2, 2, 2, 2, 8), [7], "full_rank8")

    # --- mode 2 split-D -------------------------------------------------------------------
    for dt in both:
        add(rows, seen, dt, (1, 6145), [1], "split_threshold_plus1")
        add(rows, seen, dt, (8, 8192), [1], "split_pow2")
        add(rows, seen, dt, (3, 9973), [-1], "split_prime")
        add(rows, seen, dt, (16, 12288), [1], "split_multicore")

    # --- mode 3 strided -------------------------------------------------------------------
    for dt in both:
        add(rows, seen, dt, (4, 8, 16, 16), [1], "strided_nchw")
        add(rows, seen, dt, (2, 64, 7, 7), [1], "strided_inner_odd")
        add(rows, seen, dt, (32, 512), [0], "strided_first_axis")
        add(rows, seen, dt, (3, 5, 8, 9), [2], "strided_middle_axis")
        add(rows, seen, dt, (2, 3, 4, 5), [-2], "strided_neg_middle")
        add(rows, seen, dt, (2, 20000, 8), [1], "strided_large_d_split")

    # --- multi-axis (adjacent merges / non-adjacent runNum>1 / all / unique negatives) ----
    for dt in both:
        add(rows, seen, dt, (4, 8, 16), [1, 2], "multi_adjacent")
        add(rows, seen, dt, (4, 8, 16), [0, 2], "multi_nonadjacent")
        add(rows, seen, dt, (2, 3, 4, 5), [1, 3], "multi_nonadjacent_r4")
        add(rows, seen, dt, (2, 2, 2, 2, 2, 2), [0, 2, 4], "multi_three_segments")
        add(rows, seen, dt, (32, 64), [0, 1], "multi_all_axes")
        add(rows, seen, dt, (8, 9, 10), [-2, 0], "multi_negative_unsorted")
        add(rows, seen, dt, (4, 1, 8), [0, 2], "multi_len1_dropped")

    # --- mode 4 elementwise (empty axis == no reduction) ----------------------------------
    for dt in both:
        add(rows, seen, dt, (37,), [], "elemwise_rank1_odd", axis_present=False)
        add(rows, seen, dt, (64, 128), [], "elemwise_2d", eps_present=False)
        add(rows, seen, dt, (4, 1, 8), [1], "elemwise_len1_axis_only")

    # --- eps semantics: sqrt(max(sum, eps)) floor branch ----------------------------------
    for dt in both:
        add(rows, seen, dt, (8, 16), [1], "epsfloor_full", rng_range=RANGE_TINY)
        add(rows, seen, dt, (4, 8, 16), [1], "epsfloor_strided", rng_range=RANGE_TINY)
        add(rows, seen, dt, (64, 128), [], "epsfloor_elemwise", rng_range=RANGE_TINY)
        add(rows, seen, dt, (32, 64), [1], "eps_large", eps=1.0)
        add(rows, seen, dt, (32, 64), [1], "eps_tiny", eps=1e-12)

    # Additional finite cases make the independent GEIR cross-check batch exactly 100 cases.
    supplemental_specs = [
        ((31, 6143), [1], "supp_full_threshold_minus1", DEFAULT_EPS, RANGE_NORMAL),
        ((17, 257), [-1], "supp_full_prime_tail", DEFAULT_EPS, RANGE_NORMAL),
        ((4, 6400), [1], "supp_split_near_threshold", DEFAULT_EPS, RANGE_NORMAL),
        ((2, 16384), [-1], "supp_split_large", DEFAULT_EPS, RANGE_NORMAL),
        ((1, 3, 224, 224), [1], "supp_strided_large_inner", DEFAULT_EPS, RANGE_NORMAL),
        ((2, 33, 257), [1], "supp_strided_odd_tiles", DEFAULT_EPS, RANGE_NORMAL),
        ((2, 2, 2, 2, 17), [4], "supp_rank5", DEFAULT_EPS, RANGE_NORMAL),
        ((2, 2, 2, 2, 2, 2, 8), [6], "supp_rank7", DEFAULT_EPS, RANGE_NORMAL),
        ((2, 3, 4, 5, 6), [1, 3], "supp_multi_rank5", DEFAULT_EPS, RANGE_NORMAL),
        ((3, 5, 7, 9), [], "supp_elementwise_rank4", DEFAULT_EPS, RANGE_NORMAL),
        ((8, 9, 10), [2, 0], "supp_unsorted_axes", DEFAULT_EPS, RANGE_NORMAL),
        ((8, 9, 10), [-1, -3], "supp_negative_unsorted", DEFAULT_EPS, RANGE_NORMAL),
        ((4, 1, 8), [1], "supp_len1_reduce_identity", DEFAULT_EPS, RANGE_TINY),
    ]
    for dt in both:
        for shape, axis, tag, eps, rng_range in supplemental_specs:
            add(
                rows,
                seen,
                dt,
                shape,
                axis,
                tag,
                eps=eps,
                rng_range=rng_range,
                axis_present=tag != "supp_elementwise_rank4",
                eps_present=tag != "supp_elementwise_rank4",
            )

    # --- DFX: deterministic IEEE-754 inputs injected by golden.py customize_inputs --------
    for dt in both:
        add(rows, seen, dt, (16, 64), [1], "dfx_special_nan_inf_full")
        add(rows, seen, dt, (4, 8, 16), [1], "dfx_special_nan_inf_strided")
        add(rows, seen, dt, (256,), [], "dfx_special_signed_zero_elementwise")
        add(rows, seen, dt, (32, 64), [1], "dfx_special_zero_eps0", eps=0.0)
        add(rows, seen, dt, (32, 64), [1], "dfx_special_zero_eps_negative", eps=-1.0)

    # --- DFX: empty tensor, covering zero dimensions at the front/middle/end and rank 1 ---
    for dt in both:
        add(rows, seen, dt, (0, 4), [1], "dfx_empty_axis0")
        add(rows, seen, dt, (4, 0), [1], "dfx_empty_axis1")
        add(rows, seen, dt, (0, 0), [1], "dfx_empty_both")
        add(rows, seen, dt, (0,), [0], "dfx_empty_rank1")
        add(rows, seen, dt, (2, 0, 4), [2], "dfx_empty_middle")


def main():
    out = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "invoke_path_geir.csv"
        )
    )
    dfx_out = (
        sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(out)[0] + "_dfx.csv"
    )
    non_contract_out = (
        sys.argv[3]
        if len(sys.argv) > 3
        else os.path.splitext(out)[0] + "_non_contract.csv"
    )
    rows, seen = [], set()
    build(rows, seen)
    crosscheck_rows = [r for r in rows if "_dfx_" not in r[0]]
    dfx_rows = [r for r in rows if "_dfx_special_" in r[0] and "zero_eps" not in r[0]]
    non_contract_rows = [r for r in rows if "_dfx_empty_" in r[0] or "zero_eps" in r[0]]
    if len(crosscheck_rows) != 100:
        raise RuntimeError(
            f"expected exactly 100 finite GEIR cross-check cases, got {len(crosscheck_rows)}"
        )
    if len(dfx_rows) != 6:
        raise RuntimeError(
            f"expected exactly 6 contract GEIR DFX cases, got {len(dfx_rows)}"
        )
    if len(non_contract_rows) != 14:
        raise RuntimeError(
            f"expected exactly 14 non-contract GEIR regression cases, got {len(non_contract_rows)}"
        )

    for row in crosscheck_rows + dfx_rows:
        case = dict(zip(HDR, row))
        shape = ast.literal_eval(case["input_shapes"])[0]
        attrs = ast.literal_eval(case["attributes"])
        axis = attrs.get("axis", [])
        normalized = [value + len(shape) if value < 0 else value for value in axis]
        if any(length == 0 for length in shape):
            raise RuntimeError(
                f"formal GEIR case contains zero-sized tensor: {case['testcase_name']}"
            )
        if len(normalized) != len(set(normalized)):
            raise RuntimeError(
                f"formal GEIR case contains duplicate axes: {case['testcase_name']}"
            )
        if float(attrs.get("eps", DEFAULT_EPS)) <= 0:
            raise RuntimeError(
                f"formal GEIR case contains non-positive eps: {case['testcase_name']}"
            )

    for path, batch in (
        (out, crosscheck_rows),
        (dfx_out, dfx_rows),
        (non_contract_out, non_contract_rows),
    ):
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
            w.writerow(HDR)
            w.writerows(batch)

    from collections import Counter

    mode_c, dt_c, rank_c = Counter(), Counter(), Counter()
    for r in crosscheck_rows:
        d = dict(zip(HDR, r))
        shape = ast.literal_eval(d["output_shapes"])[0]
        axis = ast.literal_eval(d["attributes"]).get("axis", [])
        mode = classify(shape, axis)[0]
        mode_c[f"{mode}:{MODE_NAMES[mode]}"] += 1
        dt_c[ast.literal_eval(d["input_dtypes"])[0]] += 1
        rank_c[len(shape)] += 1
    print(f"generated {len(crosscheck_rows)} finite GEIR cross-check cases -> {out}")
    print("  by template mode:", dict(sorted(mode_c.items())))
    print("  by dtype    :", dict(sorted(dt_c.items())))
    print("  by rank     :", dict(sorted(rank_c.items())))
    print(f"generated {len(dfx_rows)} contract GEIR DFX cases -> {dfx_out}")
    print(
        f"generated {len(non_contract_rows)} internal non-contract GEIR cases "
        f"-> {non_contract_out}"
    )


if __name__ == "__main__":
    main()
