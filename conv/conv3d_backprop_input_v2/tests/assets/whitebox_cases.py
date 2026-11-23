#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""White-box supplementary cases for the round-2 核间切K changes.

Black-box coverage (61 ST cases) already hits the main U/T geometry, the
non-aligned last slice (C-U4), the K-too-small reverts (C-T1/C-T4) and the
non-split controls.  The four rows below cover branches that the black-box table
cannot reach or cannot distinguish:

  WB-04  T class + groups>1  -> enableSplitK forced 0 (M-6) on the *tail* phase.
                             Only the U-class splitK=0 path had a case (C-G1).
  WB-06  T class with r x kSplit = 30 < 36 -> six idle lanes (t>=r) that must not
                             compute but must still run every mode0 barrier.
                             The plan's L2-16 no longer splits after round 2
                             (totalCnt=370 -> r=10, estGain 5.7%).
  WB-07  NDHWC y/dy with core-K split -> CoreKSplitYIsNdhwc()==true, i.e. the
                             [m][n] slice store/read path and the y m-stride = cin.
  WB-13  kValue threshold pair with C-U1: Cout=3584 -> kValue=32256 <= 32768 ->
                             tiling template 99 (small_shape) takes over and the
                             core-K decision is never evaluated (enable=0).

All expectations were measured offline with the arch35 host UT (CoresplitWbMeasure.
onboard_whitebox_shapes) before being written here.

Usage: python3 whitebox_cases.py --emit | --check
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import streamk_cases as sc  # noqa: E402

CSV_HEADER = sc.CSV_HEADER
RANGE = ((0, 0.25), (0, 0.25), (0, 0.25))
PAD1 = [1, 1, 1, 1, 1, 1]


def _case(case_id, y, f, dy, *, pads=None, groups=1, data_format="NCDHW",
          input_formats=None, output_formats=None, y_phys=None, dy_phys=None,
          ranges=RANGE):
    return dict(id=case_id, dtype="float16", y=list(y), f=list(f), dy=list(dy),
                y_phys=list(y_phys) if y_phys else list(y),
                dy_phys=list(dy_phys) if dy_phys else list(dy),
                pads=list(pads if pads is not None else PAD1),
                strides=[1, 1, 1, 1, 1], dilations=[1, 1, 1, 1, 1], groups=groups,
                data_format=data_format,
                input_formats=tuple(input_formats or ("ND", "NCDHW", "NCDHW")),
                output_formats=tuple(output_formats or
                                     (("NDHWC",) if data_format == "NDHWC" else ("NCDHW",))),
                input_size=(list(y) if data_format == "NCDHW"
                            else [y[0], y[2], y[3], y[4], y[1]]),
                input_size_dtype="int32", ranges=ranges,
                rtol=1e-3, ptol=1e-3, atol=1e-8)


#: (case dict, branch ids, purpose, expected, driver)
WB_CASES = [
    (_case("WB-04", (1, 256, 3, 56, 56), (8192, 128, 3, 3, 3), (1, 8192, 3, 56, 56),
           groups=2),
     ["K-TAIL", "K-SPLITK0", "M-6"],
     "T 类 + groups>1：尾轮切片相且 enableSplitK 被 groups 强制为 0",
     "enable=0（ai-gate/d5p 后的 D0 默认；T 类由 D5' 拒，reject=d5p）；wspK=0、workspace=基线",
     "ttk 待上板（D0/基线逐字节）"),
    (_case("WB-06", (37, 16, 1, 20, 128), (256, 16, 3, 12, 12), (37, 256, 1, 21, 129),
           pads=[1, 1, 6, 6, 6, 6]),
     ["K-IDLE", "K-BARRIER", "K-TAIL"],
     "T 类 r=5、kSplit=6 → r×kSplit=30<36：6 个 t>=r 空闲 lane 不搬不算但仍跑 1 次 barrier（v1.4 单轮）",
     "enable=0（T 类 D5' 拒，reject=d5p）；8 字段 D0 默认、wspK=0",
     "ttk 待上板"),
    (_case("WB-07", (1, 64, 1, 32, 32), (4096, 64, 3, 3, 3), (1, 4096, 1, 32, 32),
           data_format="NDHWC", input_formats=("ND", "NCDHW", "NDHWC"),
           output_formats=("NDHWC",), y_phys=(1, 1, 32, 32, 64),
           dy_phys=(1, 1, 32, 32, 4096)),
     ["K-NDHWC", "K-STORE-M", "K-READ-SEG"],
     "NDHWC y/dy + 切K：CoreKSplitYIsNdhwc 为真，切片 [m][n] 布局与 y 的 m 步长 = cin",
     "enable=0（U 类 AI<282 拒，reject=ai-gate）；8 字段 D0 默认、wspK=0",
     "ttk 待上板"),
    (_case("WB-13", (1, 64, 1, 32, 32), (3584, 64, 3, 3, 3), (1, 3584, 1, 32, 32)),
     ["TK-99", "D0"],
     "kValue=32256<=32768 → 模板 99 接管，切K 判定不执行（与 C-U1 的 kValue=36864 成阈值对）",
     "enable=0（模板 99，reject=not_101）；8 字段全默认",
     "ttk 待上板"),
]


def to_row(c):
    attrs = {"input_size": c["input_size"], "strides": c["strides"], "pads": c["pads"],
             "dilations": c["dilations"], "groups": c["groups"],
             "data_format": c["data_format"]}
    ori_in = [list((5,)), list(c["f"]), list(c["dy_phys"])]
    return {
        "testcase_name": c["id"],
        "op_name": "conv3d_backprop_input_v2",
        "input_dtypes": sc._tuple_str(("int32", "float16", "float16")),
        "input_ori_shapes": sc._tuple_str(ori_in),
        "output_ori_shapes": sc._tuple_str([list(c["y_phys"])]),
        "input_ori_formats": sc._tuple_str(c["input_formats"]),
        "output_ori_formats": sc._tuple_str(c["output_formats"]),
        "attributes": sc._tuple_str(attrs),
        "input_shapes": sc._tuple_str(ori_in),
        "output_dtypes": sc._tuple_str(["float16"]),
        "output_shapes": sc._tuple_str([list(c["y_phys"])]),
        "input_formats": sc._tuple_str(c["input_formats"]),
        "output_formats": sc._tuple_str(c["output_formats"]),
        "input_data_ranges": sc._tuple_str([list(r) for r in c["ranges"]]),
        "precision_tolerances": sc._tuple_str([(c["rtol"], c["ptol"])]),
        "absolute_precision": f"{c['atol']:.2e}",
        "soc_series": "ascend950",
    }


def emit():
    st_dir = os.path.join(os.path.dirname(HERE), "st", "arch35")
    wb_dir = os.path.join(os.path.dirname(HERE), "whitebox_cases")
    os.makedirs(st_dir, exist_ok=True)
    os.makedirs(wb_dir, exist_ok=True)
    path = os.path.join(st_dir, "ttk_kernel_conv3d_backprop_input_v2_whitebox.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        for c, _, _, _, _ in WB_CASES:
            w.writerow(to_row(c))
    # documentation table
    doc = os.path.join(wb_dir, "whitebox_cases.csv")
    with open(doc, "w", newline="", encoding="utf-8") as fh:
        cols = ["case", "branches", "purpose", "expected", "driver"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c, branches, purpose, expected, driver in WB_CASES:
            w.writerow({"case": c["id"], "branches": ";".join(branches),
                        "purpose": purpose, "expected": expected, "driver": driver})
    return path, doc


def check():
    errs = []
    ids = [c["id"] for c, *_ in WB_CASES]
    if len(ids) != len(set(ids)):
        errs.append("duplicate white-box case ids")
    for c, branches, purpose, expected, _ in WB_CASES:
        if not branches or not purpose or not expected:
            errs.append(f"{c['id']}: missing metadata")
        if len(c["pads"]) != 6 or len(c["strides"]) != 5:
            errs.append(f"{c['id']}: attr length")
        row = to_row(c)
        if set(row) != set(CSV_HEADER):
            errs.append(f"{c['id']}: column set")
        try:
            import ast
            ast.literal_eval(row["attributes"])
            ast.literal_eval(row["input_ori_shapes"])
            ast.literal_eval(row["precision_tolerances"])
        except (ValueError, SyntaxError) as exc:
            errs.append(f"{c['id']}: field not parseable ({exc})")
    if len(WB_CASES) != 4:
        errs.append(f"expected 4 white-box cases, got {len(WB_CASES)}")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    errs = check()
    if errs:
        for e in errs:
            print("CHECK FAILED: " + e, file=sys.stderr)
        return 1
    if args.emit:
        p1, p2 = emit()
        print(f"emitted {p1}")
        print(f"emitted {p2}")
    if not args.emit:
        print(f"check OK: {len(WB_CASES)} white-box cases "
              f"({', '.join(c['id'] for c, *_ in WB_CASES)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
