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
"""Single source of truth for the conv3d_backprop_input_v2 核间切K / 确定性 test assets.

Authority: ``2.1-测试方案设计.md`` v1.9
          (§3.3.4 candidates, §5.1/§5.2/§5.3 cases, §7.1 perf shapes).

This module is *data only*; it emits:

  * ``st/arch35/ttk_kernel_conv3d_backprop_input_v2_streamk.csv``  (positive ttk rows)
  * ``st/arch35/negative/ttk_kernel_conv3d_backprop_input_v2_streamk_negative.csv``
  * ``st/arch35/case_table_streamk.csv`` / ``.md``  (full 61-case table, incl. the 16 existing regressions)
  * ``st/arch35/determinism/cases.json``            (7-buffer determinism scenarios)
  * ``perf/perf_cases.jsonl``                       (8 performance shapes)

The 16 existing regression rows are read back from the pre-existing CSV and are never
re-authored here (2.1 §0.2 "沿用、不重写").

Usage::

    python3 streamk_cases.py --emit            # regenerate every generated artifact
    python3 streamk_cases.py --check           # validate counts / schema only
    python3 streamk_cases.py --stdout ttk      # print one artifact
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OP_ROOT = os.path.dirname(os.path.dirname(HERE))  # .../conv/conv3d_backprop_input_v2
LEGACY_CSV = os.path.join(OP_ROOT, "tests", "st", "arch35", "ttk_kernel_conv3d_backprop_input_v2.csv")
ST_DIR = os.path.join(OP_ROOT, "tests", "st", "arch35")
PERF_DIR = os.path.join(OP_ROOT, "tests", "perf")

MB = 1024 * 1024
FP16 = "float16"
BF16 = "bfloat16"
FP32 = "float32"

#: 2.1 §2.3 P2 (max|a-g|) upper bounds, per output dtype.
P2_MAX_ABS = {FP16: 1e-1, BF16: 1.0, FP32: 1e-2}
#: 2.1 §2.3 CSV discipline: fp16/bf16 (rtol, ptol) = (1e-3, 1e-3); fp32 #10 = (1e-4, 1e-4)
TOL = {FP16: (1e-3, 1e-3), BF16: (1e-3, 1e-3), FP32: (1e-4, 1e-4)}
#: #13 (hf32 fp32 row) uses (1e-3, 1e-3); resolved per-row from the CSV, see golden_metrics.py.
ATOL = 1e-8

CSV_HEADER = [
    "testcase_name", "op_name", "input_dtypes", "input_ori_shapes", "output_ori_shapes",
    "input_ori_formats", "output_ori_formats", "attributes", "input_shapes", "output_dtypes",
    "output_shapes", "input_formats", "output_formats", "input_data_ranges",
    "precision_tolerances", "absolute_precision", "soc_series",
]

U1 = dict(y=(1, 64, 1, 32, 32), f=(4096, 64, 3, 3, 3), dy=(1, 4096, 1, 32, 32))
U1D2 = dict(y=(1, 64, 2, 32, 32), f=(4096, 64, 3, 3, 3), dy=(1, 4096, 2, 32, 32))
U2 = dict(y=(1, 256, 1, 32, 32), f=(4096, 256, 3, 3, 3), dy=(1, 4096, 1, 32, 32))
U3 = dict(y=(2, 64, 3, 32, 32), f=(4096, 64, 3, 3, 3), dy=(2, 4096, 3, 32, 32))
U4 = dict(y=(1, 64, 1, 45, 56), f=(4096, 64, 3, 3, 3), dy=(1, 4096, 1, 45, 56))
B1 = dict(y=(3, 256, 3, 32, 32), f=(4096, 256, 3, 3, 3), dy=(3, 4096, 3, 32, 32))
T1P = dict(y=(1, 256, 13, 56, 56), f=(4096, 256, 3, 3, 3), dy=(1, 4096, 13, 56, 56))
T2P = dict(y=(1, 256, 8, 56, 56), f=(4096, 256, 3, 3, 3), dy=(1, 4096, 8, 56, 56))
T3P = dict(y=(1, 384, 7, 56, 56), f=(4096, 384, 3, 3, 3), dy=(1, 4096, 7, 56, 56))
T4 = dict(y=(1, 256, 9, 56, 56), f=(256, 256, 3, 3, 3), dy=(1, 256, 9, 56, 56))
N1 = dict(y=(1, 256, 7, 56, 56), f=(256, 256, 3, 3, 3), dy=(1, 256, 7, 56, 56))
G1 = dict(y=(1, 128, 1, 32, 32), f=(8192, 64, 3, 3, 3), dy=(1, 8192, 1, 32, 32))
MIN = dict(y=(1, 1, 1, 1, 1), f=(1, 1, 1, 1, 1), dy=(1, 1, 1, 1, 1))

PAD1 = [1, 1, 1, 1, 1, 1]
PAD0 = [0, 0, 0, 0, 0, 0]
STR1 = [1, 1, 1, 1, 1]
DIL1 = [1, 1, 1, 1, 1]
RANGE_SMALL = ((0, 0.25), (0, 0.25), (0, 0.25))
RANGE_UNIT = ((0, 1), (0, 1), (0, 1))


def _case(case_id, level, title, shape, dtype, *, pads=None, strides=None, dilations=None,
          groups=1, data_format="NCDHW", input_formats=None, output_formats=None,
          input_size_dtype="int32", dy_dtype=None, ranges=None, kind="ttk",
          expect=None, assertions=None, reference=None, notes="", perf=False,
          supplementary=False, filter_ndhwc=False, filter_dhwcn=False,
          y_phys=None, dy_phys=None, enable_hf32=False):
    """Build one case descriptor.

    ``expect`` keys mirror the eight ``coreKSplit*`` tiling fields plus ``est_gain``:
      enable, mode, ksplit, rounds, used_core, tail_blocks, slice_cout, wsp_bytes, est_gain
    ``rounds`` is always 1 (v1.4 single-round row-segment reduction; the old
    ``CeilLog2`` formula was removed).  ``None`` values are "recorded by
    collect_path.py but not hard-asserted (I-7)".
    """
    y = list(shape["y"])          # logical NCDHW order (N, C, D, H, W)
    f = list(shape["f"])          # physical filter shape as written in the CSV
    dy = list(shape["dy"])        # physical out_backprop shape as written in the CSV
    if y_phys is None:
        y_phys = (list(y) if data_format == "NCDHW"
                  else [y[0], y[2], y[3], y[4], y[1]])
    if dy_phys is None:
        dy_phys = (list(dy) if data_format == "NCDHW"
                   else [dy[0], dy[2], dy[3], dy[4], dy[1]])
    pads = list(pads if pads is not None else PAD1)
    strides = list(strides if strides is not None else STR1)
    dilations = list(dilations if dilations is not None else DIL1)
    if input_formats is None:
        input_formats = ("ND", "DHWCN", "NDHWC") if filter_dhwcn else (
            ("ND", "NDHWC", "NCDHW") if filter_ndhwc else ("ND", "NCDHW", "NCDHW"))
    if output_formats is None:
        output_formats = ("NDHWC",) if data_format == "NDHWC" else ("NCDHW",)
    input_size = list(y) if data_format == "NCDHW" else [y[0], y[2], y[3], y[4], y[1]]
    rtol, ptol = TOL[dtype]
    reject = REJECT.get(case_id)
    if expect is not None and expect.get("enable") == 1:
        # v1.8: all product paths are gated; normalize to D0 + reject reason
        expect = dict(enable=0, reject=reject or "ai-gate")
    elif expect is not None:
        expect = dict(expect)
        expect["enable"] = 0
        if reject:
            expect["reject"] = reject
    if expect is not None and expect.get("enable") == 0:
        # v1.8: P4 and the T-class structure assertions are injection-set only.
        drop = ("P4", "T-S1", "T-S2", "T-S3", "idle-lane", "nSlices", "handoff",
                "O7:", "D7:", "D6:wspK", "D6:workspace", "decode:", "tail-slice:")
        assertions = [a for a in assertions if not a.startswith(drop)]
        assertions.append("P0")
        if reject:
            assertions.append(f"reject:{reject}")
        assertions = list(dict.fromkeys(assertions))
    return dict(
        id=case_id, level=level, title=title, kind=kind, dtype=dtype,
        y=y, f=f, dy=dy, y_phys=list(y_phys), dy_phys=list(dy_phys),
        pads=pads, strides=strides, dilations=dilations, groups=groups, enable_hf32=enable_hf32,
        data_format=data_format, input_formats=tuple(input_formats),
        output_formats=tuple(output_formats), input_size=input_size,
        input_size_dtype=input_size_dtype, dy_dtype=dy_dtype or dtype,
        ranges=ranges or RANGE_SMALL, rtol=rtol, ptol=ptol, atol=ATOL,
        expect=expect or {}, assertions=list(assertions or []), reference=reference,
        notes=notes, perf=perf, supplementary=supplementary,
        filter_ndhwc=filter_ndhwc, filter_dhwcn=filter_dhwcn,
    )


# ---------------------------------------------------------------------------
REJECT = {}
for _cid in ("L0-N-01", "L0-N-02", "L0-N-03", "L0-N-08",
             "L1-A-01", "L1-A-02", "L1-A-03", "L1-B-03", "L1-B-04",
             "L1-D-01", "L1-D-02", "L1-D-03",
             "L1-E-01", "L1-E-02", "L1-E-03", "L1-E-04",
             "L2-03", "L2-04", "L2-10", "L2-12"):
    REJECT[_cid] = "ai-gate"
for _cid in ("L0-N-04", "L0-N-05", "L1-A-04", "L1-B-05a", "L1-D-07", "L2-16"):
    REJECT[_cid] = "d5p"
for _cid in ("L1-A-05", "L2-05"):
    REJECT[_cid] = "D6"
for _cid in ("L0-N-06", "L1-D-04", "L1-D-05", "L1-D-06", "L1-B-05b"):
    REJECT[_cid] = "D4"
for _cid in (["L0-R-%02d" % i for i in range(1, 17)] +
             ["L0-N-07", "L1-B-01", "L1-B-02",
              "L2-01", "L2-02", "L2-06", "L2-07", "L2-08", "L2-09",
              "L2-11", "L2-13", "L2-14", "L2-15"]):
    REJECT[_cid] = "not_101"

# 61 ST cases (L0 24 + L1 21 + L2 16).  L1-B-05 is one case with two rows.
# ---------------------------------------------------------------------------
CASES = [
    # ---------------- L0-N: new gate cases (8) ----------------
    _case("L0-N-01", "L0", "U 类切K fp16 最小集", U1, FP16,
          expect=dict(enable=1, mode=1, ksplit=32, rounds=1, used_core=32, tail_blocks=1,
                      slice_cout=128, wsp_bytes=8 * MB, est_gain=0.892),
          assertions=["P1", "P2", "P3", "P4"], reference="C-U1"),
    _case("L0-N-02", "L0", "U 类切K bf16", U1, BF16,
          expect=dict(enable=1, mode=1, ksplit=32, rounds=1, used_core=32, tail_blocks=1,
                      slice_cout=128, wsp_bytes=8 * MB, est_gain=0.892),
          assertions=["P1", "P2", "P3", "P4"], reference="C-U5"),
    _case("L0-N-03", "L0", "U 类切K fp32 (c0=8)", U1, FP32,
          expect=dict(enable=1, mode=1, ksplit=35, rounds=1, used_core=35, tail_blocks=1,
                      slice_cout=120, wsp_bytes=int(8.75 * MB), est_gain=0.926),
          assertions=["P1", "P2", "P3", "P4"], reference="C-U6"),
    _case("L0-N-04", "L0", "T 类切K fp16", T2P, FP16,
          expect=dict(enable=1, mode=2, ksplit=9, rounds=1, used_core=36, tail_blocks=4,
                      slice_cout=464, wsp_bytes=9289728, est_gain=0.207),
          assertions=["P1", "P2", "P3", "P4", "T-S1", "T-S2", "T-S3"], reference="C-T2'"),
    _case("L0-N-05", "L0", "T 类切K bf16", T1P, BF16,
          expect=dict(enable=1, mode=2, ksplit=18, rounds=1, used_core=36, tail_blocks=2,
                      slice_cout=240, wsp_bytes=9289728, est_gain=0.145),
          assertions=["P1", "P2", "P3", "P4", "T-S1", "T-S2", "T-S3"], reference="C-T1'"),
    _case("L0-N-06", "L0", "D4 边界 totalCnt==coreNum_ (r=0) → 不切", B1, FP16,
          expect=dict(enable=0), assertions=["P0", "P1", "P2", "P3"], reference="C-B1"),
    _case("L0-N-07", "L0", "最小 shape 1x1x1x1x1", MIN, FP16, pads=PAD0,
          expect=dict(enable=0), assertions=["P0", "P1", "P2", "P3", "manual:y=dy*W"],
          reference="min-shape"),
    _case("L0-N-08", "L0", "确定性 smoke（同 context 3 次，C-U1 fp16）", U1, FP16,
          kind="det", expect=dict(enable=1, mode=1, ksplit=32, rounds=1, used_core=32,
                                 tail_blocks=1, slice_cout=128, wsp_bytes=8 * MB),
          assertions=["P5", "P1", "P2", "P3", "prefill:0x7F", "meta:8fields"],
          reference="C-U1"),

    # ---------------- L1-A: target class (5) ----------------
    _case("L1-A-01", "L1", "U 类 totalCnt=4", U2, FP16,
          expect=dict(enable=1, mode=1, ksplit=9, rounds=1, used_core=36, tail_blocks=4,
                      slice_cout=464, wsp_bytes=9 * MB, est_gain=0.826),
          assertions=["P1", "P2", "P3", "P4"], reference="C-U2"),
    _case("L1-A-02", "L1", "U 类 totalCnt=6 (batch2 x Din3)", U3, FP16,
          expect=dict(enable=1, mode=1, ksplit=6, rounds=1, used_core=36, tail_blocks=6,
                      slice_cout=688, wsp_bytes=9 * MB, est_gain=0.785),
          assertions=["P1", "P2", "P3", "P4", "decode:(b,kIdx)"], reference="C-U3"),
    _case("L1-A-03", "L1", "U 类 totalCnt=3，末片非整除 4096=11x352+224", U4, FP16,
          expect=dict(enable=1, mode=1, ksplit=12, rounds=1, used_core=36, tail_blocks=3,
                      slice_cout=352, wsp_bytes=7741440, est_gain=0.854),
          assertions=["P1", "P2", "P3", "P4", "tail-slice:break_len=224"], reference="C-U4"),
    _case("L1-A-04", "L1", "T 类 r=3, Cin=384, Din=7", T3P, FP16,
          expect=dict(enable=1, mode=2, ksplit=12, rounds=1, used_core=36, tail_blocks=3,
                      slice_cout=352, wsp_bytes=9289728, est_gain=0.171),
          assertions=["P1", "P2", "P3", "P4", "T-S1", "T-S2", "T-S3"], reference="C-T3'"),
    _case("L1-A-05", "L1", "T 类 r=18: D4 过 / D6 不过 → 确定不切", T4, FP16,
          expect=dict(enable=0), assertions=["P0", "P1", "P2", "P3"],
          reference="C-T4", notes="estGain=+0.042 < 0.13; GetWorkspaceSize 回基线"),

    # ---------------- L1-B: exclusive / additive (5 cases, 6 rows) ----------------
    _case("L1-B-01", "L1", "M-1 98 kernel_split 与切K互斥（记录 enableVecTransFlag）",
          dict(y=(1, 192, 2, 120, 120), f=(64, 192, 1, 16, 16), dy=(1, 64, 2, 14, 14)), BF16,
          pads=PAD0, strides=[1, 1, 1, 8, 8],
          expect=dict(enable=0), assertions=["P0", "P1", "P2", "P3", "record:enableVecTransFlag",
                                             "record:kSUseWorkSpace", "record:kSCoutFullLoad"],
          reference="L0-R-05 同参", notes="M-4 的 ST 证据为实测值 X；X=0 时由 UT-U2① mock 承担"),
    _case("L1-B-02", "L1", "M-2 100 fullLoad 与切K互斥",
          dict(y=(1, 64, 1, 384, 256), f=(32, 64, 1, 1, 1), dy=(1, 32, 1, 384, 256)), FP16,
          pads=PAD0, expect=dict(enable=0),
          assertions=["P0", "P1", "P2", "P3", "record:path"],
          notes="主证据为 UT-U2① mock；ST 若被 99/96 接管不得判失败（100 无 ST 可达）"),
    _case("L1-B-03", "L1", "M-5 核内 splitK + 核间切K 叠加（C-U1 Din=2）", U1D2, FP16,
          expect=dict(enable=1, mode=1, ksplit=18, rounds=1, used_core=36, tail_blocks=2,
                      slice_cout=240, wsp_bytes=9 * MB, est_gain=0.868),
          assertions=["P1", "P2", "P3", "P4", "M-5:enableSplitK=1",
                      "M-5:kSegment/kSegmentTail/kValueSegment == baseline"], reference="C-U1-Din2"),
    _case("L1-B-04", "L1", "M-6 groups=2：splitK 强制关闭，切K 独立成立", G1, FP16, groups=2,
          expect=dict(enable=1, mode=1, ksplit=18, rounds=1, used_core=36, tail_blocks=2,
                      slice_cout=240, wsp_bytes=9 * MB, est_gain=0.868),
          assertions=["P1", "P2", "P3", "P4", "M-6:enableSplitK=0"], reference="C-G1"),
    _case("L1-B-05a", "L1", "M-8 Din=13 外层循环与 T 类切K 共存", T1P, FP16,
          expect=dict(enable=1, mode=2, ksplit=18, rounds=1, used_core=36, tail_blocks=2,
                      slice_cout=240, wsp_bytes=9289728, est_gain=0.145),
          assertions=["P1", "P2", "P3", "P4", "T-S1", "T-S2", "T-S3"], reference="C-T1'"),
    _case("L1-B-05b", "L1", "非切K 对照锚点 r=26（36/26<2）", N1, FP16,
          expect=dict(enable=0), assertions=["P0", "P1", "P2", "P3"],
          reference="C-N1", notes="L1-B-05 的第二行；(b) 与 L1-D-04 同 shape 不同判定层"),

    # ---------------- L1-D: determinism (7) ----------------
    _case("L1-D-01", "L1", "确定性：切K(U) fp16, usedCore=32", U1, FP16, kind="det",
          expect=dict(enable=1, mode=1, ksplit=32, used_core=32, tail_blocks=1, slice_cout=128,
                      wsp_bytes=8 * MB),
          assertions=["P5", "P1", "P2", "P3", "prefill:0x7F", "meta:8fields"], reference="C-U1"),
    _case("L1-D-02", "L1", "确定性：切K(U) bf16", U1, BF16, kind="det",
          expect=dict(enable=1, mode=1, ksplit=32, used_core=32, tail_blocks=1, slice_cout=128,
                      wsp_bytes=8 * MB),
          assertions=["P5", "P1", "P2", "P3", "prefill:0x7F", "meta:8fields"], reference="C-U5"),
    _case("L1-D-03", "L1", "确定性：切K(U) fp32, usedCore=35", U1, FP32, kind="det",
          expect=dict(enable=1, mode=1, ksplit=35, used_core=35, tail_blocks=1, slice_cout=120,
                      wsp_bytes=int(8.75 * MB)),
          assertions=["P5", "P1", "P2", "P3", "prefill:0x7F", "meta:8fields"], reference="C-U6"),
    _case("L1-D-04", "L1", "确定性：未切 fp16 (r=26)", N1, FP16, kind="det",
          expect=dict(enable=0), assertions=["P5", "P0", "P1", "P2", "P3", "prefill:0x7F"],
          reference="C-N1"),
    _case("L1-D-05", "L1", "确定性：未切 bf16 (r=26)", N1, BF16, kind="det",
          expect=dict(enable=0), assertions=["P5", "P0", "P1", "P2", "P3", "prefill:0x7F"],
          reference="C-N1"),
    _case("L1-D-06", "L1", "确定性：未切 fp32 (r=26, splitK=1)", N1, FP32, kind="det",
          expect=dict(enable=0), assertions=["P5", "P0", "P1", "P2", "P3", "prefill:0x7F",
                                             "record:enableSplitK"],
          reference="C-N1", notes="kValue=2304 >= MAX_K_VALUE_FP32_DN=2048"),
    _case("L1-D-07", "L1", "确定性：切K(T) 主轮整K + 尾轮K切片", T2P, FP16, kind="det",
          expect=dict(enable=1, mode=2, ksplit=9, rounds=1, used_core=36, tail_blocks=4,
                      slice_cout=464, wsp_bytes=9289728),
          assertions=["P5", "P1", "P2", "P3", "prefill:0x7F", "meta:8fields", "T-S1"],
          reference="C-T2'"),

    # ---------------- L1-E: workspace / lifecycle (4) ----------------
    _case("L1-E-01", "L1", "脏输出 + 交替 launch：C-U1 -> C-T2' -> C-U1", U1, FP16, kind="det",
          expect=dict(enable=1, mode=1, ksplit=32, used_core=32, tail_blocks=1, slice_cout=128,
                      wsp_bytes=8 * MB),
          assertions=["P5", "P1", "P2", "T-S1", "prefill:0x7F", "O7:no-prezero"],
          reference="scenario A->T->A"),
    _case("L1-E-02", "L1", "非参与核 + 内存检查 (C-U1, usedCore=32)", U1, FP16, kind="det",
          expect=dict(enable=1, mode=1, ksplit=32, used_core=32, tail_blocks=1, slice_cout=128,
                      wsp_bytes=8 * MB),
          assertions=["P1", "P2", "memcheck", "barrier:32-lanes"], reference="C-U1"),
    _case("L1-E-03", "L1", "多次 launch 稳定性 (C-U1 x5)", U1, FP16, kind="det",
          expect=dict(enable=1, mode=1, ksplit=32, used_core=32, tail_blocks=1, slice_cout=128,
                      wsp_bytes=8 * MB),
          assertions=["P5", "P1", "P2", "plog:no-flag-overflow"], reference="C-U1"),
    _case("L1-E-04", "L1", "并发流干扰 (C-U1 x3, 第2次第二路 stream)", U1, FP16, kind="det",
          expect=dict(enable=1, mode=1, ksplit=32, used_core=32, tail_blocks=1, slice_cout=128,
                      wsp_bytes=8 * MB),
          assertions=["P5", "P1", "P2"], reference="C-U1"),

    # ---------------- L2: exception / boundary (16) ----------------
    _case("L2-01", "L2", "空 tensor Di=0（首次执行后冻结行为）",
          dict(y=(1, 64, 0, 32, 32), f=(64, 64, 3, 3, 3), dy=(1, 64, 0, 32, 32)), FP16,
          kind="negative", expect={}, assertions=["E-5:freeze-behavior"],
          notes="允许明确错误码或空输出；不崩溃、不越界"),
    _case("L2-02", "L2", "最小 shape 重复执行（稳定性）", MIN, FP16, pads=PAD0,
          expect=dict(enable=0), assertions=["P1", "P2", "P3"]),
    _case("L2-03", "L2", "非对齐尾块（Cin=67, Wi=37；切K被 AI 门拒绝）",
          dict(y=(1, 67, 1, 37, 37), f=(4096, 67, 3, 3, 3), dy=(1, 4096, 1, 37, 37)), FP16,
          expect=dict(enable=0),
          assertions=["P1", "P2", "P3"],
          notes="硬断言 enable=0（8 字段 D0 默认、wspK=0、reject=ai-gate）+ P1/P2；P4/对齐类不适用"),
    _case("L2-04", "L2", "workspace D7 正向不变量 (C-U3)",
          dict(y=(2, 64, 3, 32, 32), f=(4096, 64, 3, 3, 3), dy=(2, 4096, 3, 32, 32)), FP16,
          expect=dict(enable=1, mode=1, ksplit=6, rounds=1, used_core=36, tail_blocks=6,
                      slice_cout=688, wsp_bytes=9 * MB),
          assertions=["P1", "P2", "P3", "P4", "D7:wspK==9437184", "D7:total<=64MB"],
          reference="C-U3"),
    _case("L2-05", "L2", "D6 门槛不达 (C-T1, estGain=-1.04%) → 确定不切", T1P, FP16,
          expect=dict(enable=0),
          assertions=["P0", "P1", "P2", "P3", "D6:wspK==0", "D6:workspace==baseline"],
          reference="C-T1", notes="kSplitReq=18 -> sliceCout=16 -> 实际 kSplit=16；不切"),
    _case("L2-06", "L2", "非法 groups=3 不整除 Cin=64", dict(y=(1, 64, 1, 32, 32),
          f=(64, 64, 3, 3, 3), dy=(1, 64, 1, 32, 32)), FP16, kind="negative", groups=3,
          expect={}, assertions=["reject:groups", "no-crash"]),
    _case("L2-07", "L2", "非法 strides N 维=2", U1, FP16, kind="negative",
          strides=[2, 1, 1, 1, 1], expect={}, assertions=["reject:strides", "no-crash"]),
    _case("L2-08", "L2", "非法负 pads", U1, FP16, kind="negative", pads=[-1, 0, 0, 0, 0, 0],
          expect={}, assertions=["reject:pads", "no-crash"]),
    _case("L2-09", "L2", "混合 dtype (filter fp16 / dy bf16)", U1, FP16, kind="negative",
          dy_dtype=BF16, expect={}, assertions=["reject:dtype", "no-crash"]),
    _case("L2-10", "L2", "format: filter NDHWC + U 类目标 (C-U1 几何)",
          dict(y=(1, 64, 1, 32, 32), f=(4096, 1, 3, 3, 64), dy=(1, 4096, 1, 32, 32)), FP16,
          filter_ndhwc=True, pads=[0, 0, 1, 1, 1, 1],
          expect=dict(enable=1, mode=1, ksplit=32, rounds=1, used_core=32, tail_blocks=1,
                      slice_cout=128, wsp_bytes=8 * MB),
          assertions=["P1", "P2", "P3", "P4", "record:enableVecTransFlag=0"],
          notes="2.1 §5.3 未显式给 pads；Kd=1 时 pad_d 必须为 0（pad1 -> Do=-1 不可构造），"
                "故取 [0,0,1,1,1,1]，待上游回刷。KB 未命中前提见 I-10；若命中按 D1 不切并回刷"),
    _case("L2-11", "L2", "format: filter DHWCN + dy/y NDHWC", dict(y=(1, 64, 1, 32, 32),
          f=(3, 3, 3, 64, 64), dy=(1, 1, 32, 32, 64)), BF16, data_format="NDHWC",
          y_phys=(1, 1, 32, 32, 64), dy_phys=(1, 1, 32, 32, 64),
          filter_dhwcn=True, expect=dict(enable=0),
          assertions=["P0", "P1", "P2", "P3"]),
    _case("L2-12", "L2", "input_size INT64 + 切K (C-U1)", U1, FP16, input_size_dtype="int64",
          expect=dict(enable=1, mode=1, ksplit=32, rounds=1, used_core=32, tail_blocks=1,
                      slice_cout=128, wsp_bytes=8 * MB),
          assertions=["P1", "P2", "P3", "P4", "cross:int32-vs-int64-P4"],
          reference="C-U1"),
    _case("L2-13", "L2", "大 kernel 5^3（99 唯一接管）",
          dict(y=(1, 256, 1, 32, 32), f=(256, 256, 5, 5, 5), dy=(1, 256, 1, 32, 32)), FP16,
          pads=[2, 2, 2, 2, 2, 2], expect=dict(enable=0),
          assertions=["P0", "P1", "P2", "P3", "record:path=99"]),
    _case("L2-14", "L2", "D 轴有洞 + initOutput 协同",
          dict(y=(1, 64, 9, 32, 32), f=(64, 64, 1, 3, 3), dy=(1, 64, 3, 30, 30)), FP16,
          pads=PAD0, strides=[1, 1, 3, 1, 1], expect=dict(enable=0),
          assertions=["P0", "P1", "P2", "P3", "hole:zero-init"]),
    _case("L2-15", "L2", "大 dilation D/H/W=4",
          dict(y=(1, 64, 12, 32, 32), f=(64, 64, 3, 3, 3), dy=(1, 64, 4, 24, 24)), FP16,
          pads=PAD0, dilations=[1, 1, 4, 4, 4], expect=dict(enable=0),
          assertions=["P0", "P1", "P2", "P3"],
          notes="v1.9 一致化：dilations=[1,1,4,4,4]，Ho=(32-1)-4*(3-1)+1=24，与 dy Ho=24 自洽"),
    _case("L2-16", "L2", "T 类 r x kSplit < coreNum_ (r=5, kSplit=6, nSlices=30<36)",
          dict(y=(37, 16, 1, 10, 256), f=(256, 16, 3, 12, 12), dy=(37, 256, 1, 11, 257)), FP16,
          pads=[1, 1, 6, 6, 6, 6],
          expect=dict(enable=1, mode=2, ksplit=6, rounds=1, used_core=36, tail_blocks=5,
                      slice_cout=48, wsp_bytes=983040, est_gain=0.1308),
          assertions=["P1", "P2", "P3"]),  # reject=d5p: P4/切K专用断言不适用
]

#: 2.1 v1.8 §5.4: final code rejects every online shape at the AI gate (KSPLIT_AI_MIN=282).
#: Every ST case is therefore enable=0 + D0 defaults; the reject reason is recorded here
#: verbatim from the plan grouping (ai-gate 20 / d5p 6 / D6 2 / D4 4 / not_101 29).
#: I-7 first-round measurement (2026-11-16, UT-U1/U2 on the arch35 host UT, fabric:
#: 36 cores / L0C 256KB / ASCEND950).  Geometry (totalCnt / r) matches 2.1 §3.3.4
#: exactly for every entry below, yet the implementation does not enable the split.
#: Recorded here so the case table and CP3 can reconcile without silently editing the
#: authoritative expectations.
MEASURED_DEVIATIONS = {
    # 2.1 v1.6/v1.7: L2-16 uses y=(37,16,1,10,256)/dy=(37,256,1,11,257); measured
    # en=1 mode=2 kSplit=6 rounds=1 used=36 tail=5 slice=48 wspK=983,040
    # wspOffset=5,898,240 -- matches the table, so no deviation is recorded.
}

#: Supplementary scenario rows that are *not* part of the 61 count (2.1 §4.4 S-1).
SUPPLEMENTARY = [
    _case("S-1", "L1", "零输入 (dy=0) 切K 路径全 0", U1, FP16, kind="ttk",
          ranges=((0, 0), (0, 0), (0, 0)),
          expect=dict(enable=1, mode=1, ksplit=32, used_core=32, tail_blocks=1, slice_cout=128,
                      wsp_bytes=8 * MB),
          assertions=["P1", "P2", "P3", "zero:all-zero-output"], reference="C-U1",
          supplementary=True),
]

#: The 16 pre-existing regression rows, in 2.1 §5.1.1 / §6.6 order.
LEGACY_IDS = [
    ("L0-R-01", 0), ("L0-R-02", 1), ("L0-R-03", 2), ("L0-R-04", 3), ("L0-R-05", 4),
    ("L0-R-06", 5), ("L0-R-07", 6), ("L0-R-08", 7), ("L0-R-09", 8), ("L0-R-10", 9),
    ("L0-R-11", 10), ("L0-R-12", 11), ("L0-R-13", 12), ("L0-R-14", 13), ("L0-R-15", 14),
    ("L0-R-16", 15),
]
LEGACY_META = {
    "L0-R-01": dict(path=99, note="kValue=144, expCnt=1"),
    "L0-R-02": dict(path=99, note="expCnt=12"),
    "L0-R-03": dict(path=98, note="stride=2, Kh=7; 98 优先于 101"),
    "L0-R-04": dict(path=99, note="expCnt=64; 99 优先于 100"),
    "L0-R-05": dict(path=98, note="stride=8, Kh=16"),
    "L0-R-06": dict(path=99, note="expCnt=2"),
    "L0-R-07": dict(path=99, note="expCnt=12"),
    "L0-R-08": dict(path=101, note="totalCnt=170 r=26; 36/26<2"),
    "L0-R-09": dict(path=99, note="expCnt=40"),
    "L0-R-10": dict(path=101, note="totalCnt=128 r=20; splitK=1"),
    "L0-R-11": dict(path=99, note="expCnt=40"),
    "L0-R-12": dict(path=98, note="stride=2"),
    "L0-R-13": dict(path=99, note="expCnt=32; fp32+hf32"),
    "L0-R-14": dict(path=98, note="stride=2; groups=128"),
    "L0-R-15": dict(path=98, note="stride=2; groups=64"),
    "L0-R-16": dict(path=99, note="expCnt=4"),
}

#: 2.1 §7.1 — 8 performance shapes.
PERF_SHAPES = [
    ("C-U1", "U", U1, FP16, 0.892, "参与 10% 门槛（estGain 89.2%）"),
    ("C-U2", "U", U2, FP16, 0.826, "参与 10% 门槛（estGain 82.6%）"),
    ("C-U4", "U", U4, FP16, 0.854, "参与 10% 门槛（estGain 85.4%）"),
    ("C-T1'", "T", T1P, FP16, 0.145, "仅要求不退化 <=3%"),
    ("C-T2'", "T", T2P, FP16, 0.207, "仅要求不退化 <=3%"),
    ("C-T3'", "T", T3P, FP16, 0.171, "仅要求不退化 <=3%"),
    ("L2-16", "T", dict(y=(37, 16, 1, 10, 256), f=(256, 16, 3, 12, 12),
                        dy=(37, 256, 1, 11, 257)), FP16, 0.1308,
     "边界补充（r x kSplit=30<36），仅不退化"),
    ("C-N1", "CTRL", N1, FP16, 0.0, "不切对照（要求不退化 <=3%）"),
]
PERF_ATTRS = {
    "L2-16": dict(pads=[1, 1, 6, 6, 6, 6]),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _tuple_str(v):
    """Render a python tuple/list in the CSV style used by the legacy file."""
    if isinstance(v, dict):
        return "{" + ", ".join(f"'{k}': {_repr_val(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(_tuple_str(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    return _repr_val(v)


def _repr_val(v):
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, str):
        return f"'{v}'"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _to_ttk_row(c):
    attrs = {
        "input_size": c["input_size"],
        "strides": c["strides"],
        "pads": c["pads"],
        "dilations": c["dilations"],
        "groups": c["groups"],
        "data_format": c["data_format"],
    }
    if c["input_size_dtype"] == "int64":
        pass
    # enable_hf32 is only written for the hf32 row (L0-R-13); new rows are all False.
    in_dt = (c["input_size_dtype"], c["dtype"], c["dy_dtype"])
    ranges = c["ranges"]
    ori_in = [list((5,)), list(c["f"]), list(c["dy_phys"])]
    row = {
        "testcase_name": c["id"],
        "op_name": "conv3d_backprop_input_v2",
        "input_dtypes": _tuple_str(in_dt),
        "input_ori_shapes": _tuple_str(ori_in),
        "output_ori_shapes": _tuple_str([list(c["y_phys"])]),
        "input_ori_formats": _tuple_str(c["input_formats"]),
        "output_ori_formats": _tuple_str(c["output_formats"]),
        "attributes": _tuple_str(attrs),
        "input_shapes": _tuple_str(ori_in),
        "output_dtypes": _tuple_str([c["dtype"]]),
        "output_shapes": _tuple_str([list(c["y_phys"])]),
        "input_formats": _tuple_str(c["input_formats"]),
        "output_formats": _tuple_str(c["output_formats"]),
        "input_data_ranges": _tuple_str([list(r) for r in ranges]),
        "precision_tolerances": _tuple_str([(c["rtol"], c["ptol"])]),
        "absolute_precision": f"{c['atol']:.2e}",
        "soc_series": "ascend950",
    }
    return row


def ttk_cases():
    return [c for c in CASES if c["kind"] == "ttk"] + [c for c in SUPPLEMENTARY if c["kind"] == "ttk"]


def negative_cases():
    return [c for c in CASES if c["kind"] == "negative"]


def det_cases():
    return [c for c in CASES if c["kind"] == "det"]


def legacy_rows():
    with open(LEGACY_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 16, f"legacy CSV row count drift: {len(rows)}"
    return rows


def _md_escape(s):
    return str(s).replace("|", "\\|")


def _expect_str(expect):
    if not expect:
        return "—"
    if expect.get("enable") == 0:
        rej = expect.get("reject", "")
        return ("不切（enable=0，8 字段 D0 默认，wspK=0，workspace=基线"
                + (f"，reject={rej}" if rej else "") + "）")
    fields = ["enable", "mode", "ksplit", "rounds", "used_core", "tail_blocks",
              "slice_cout", "wsp_bytes", "est_gain"]
    parts = []
    for k in fields:
        if k in expect and expect[k] is not None:
            v = expect[k]
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def build_case_table_rows():
    rows = []
    legacy = legacy_rows()
    for cid, idx in LEGACY_IDS:
        r = legacy[idx]
        shapes = r.get("output_ori_shapes", "")
        rows.append(dict(
            case_id=cid, level="L0", kind="ttk(legacy)", ttk_case=r["testcase_name"],
            dtype="(CSV 列为准)", y_shape=shapes, filter_shape="", dy_shape="",
            attrs=r.get("attributes", ""),
            expected="不切（enable=0，8 字段 D0 默认，wspK=0，workspace=基线，reject=not_101）",
            assertions="P0,P1,P2,P3,R-A3',R-A4", notes=LEGACY_META[cid]["note"],
            path=LEGACY_META[cid]["path"],
            source="tests/st/arch35/ttk_kernel_conv3d_backprop_input_v2.csv",
        ))
    for c in list(CASES) + list(SUPPLEMENTARY):
        dev = MEASURED_DEVIATIONS.get(c["id"]) or MEASURED_DEVIATIONS.get(c["reference"] or "")
        extra = ""
        if dev is not None:
            extra = f" [I-7 measured: {dev['measured']} vs plan {dev['plan']} — upstream refresh required]"
        rows.append(dict(
            case_id=c["id"], level=c["level"], kind=c["kind"],
            ttk_case=(c["id"] if c["kind"] == "ttk" else "—"),
            dtype=c["dtype"], y_shape=str(tuple(c["y"])), filter_shape=str(tuple(c["f"])),
            dy_shape=str(tuple(c["dy"])), attrs=str(dict(
                strides=c["strides"], pads=c["pads"], dilations=c["dilations"],
                groups=c["groups"], data_format=c["data_format"],
                input_size=c["input_size"])),
            expected=_expect_str(c["expect"]), assertions=",".join(c["assertions"]),
            notes=(" ".join(filter(None, [c["reference"] or "", c["notes"]])).strip()
                   + extra
                   + (" [supplementary，不计入 61]" if c["supplementary"] else "")),
            path="—" if c["kind"] != "ttk" else ("101(target)" if c["expect"].get("enable") else "record"),
            source="streamk_cases.py",
        ))
    return rows


def build_det_cases():
    out = []
    for c in det_cases():
        out.append(dict(
            id=c["id"], dtype=c["dtype"], y=c["y"], filter=c["f"],
            out_backprop=c["dy_phys"],
            filter_format="NCDHW", dy_format="NCDHW", y_format="NCDHW",
            strides=c["strides"][2:], pads=c["pads"], dilations=c["dilations"][2:],
            groups=c["groups"], data_format=c["data_format"],
            input_size=c["input_size"], input_size_dtype=c["input_size_dtype"],
            ranges=[list(x) for x in c["ranges"]],
            expect=c["expect"], assertions=c["assertions"],
        ))
    return dict(
        schema="conv3d_backprop_input_v2.determinism.v1",
        description="2.1 §2.4: 同 context 3 次 + 2 进程 x 2 次 = 7 份缓冲，逐字节相等；launch 前 aclrtMemset(0x7F)",
        buffers_required=7,
        same_process_launches=3,
        cross_processes=2,
        launches_per_process=2,
        prefill_byte="0x7F",
        compare="all-pairs byte equality, n_diff_bytes == 0",
        scenarios=[
            dict(id="L0-N-08", case="L0-N-08", launches=3, processes=1, prefill="0x7F",
                 assertions=["P5"]),
            dict(id="L1-E-01", sequence=["L0-N-01", "L0-N-04", "L0-N-01"], prefill="0x7F",
                 assertions=["P5", "first==third", "T-S1", "O7:no-prezero"]),
            dict(id="L1-E-02", case="L0-N-01", launches=1, memory_check=True,
                 assertions=["memcheck", "no-deadlock", "barrier:32"]),
            dict(id="L1-E-03", case="L0-N-01", launches=5, prefill="0x7F",
                 assertions=["P5", "plog:no-flag-overflow"]),
            dict(id="L1-E-04", case="L0-N-01", launches=3, prefill="0x7F",
                 concurrent_stream_on=2, assertions=["P5"]),
        ],
        cases=out,
    )


def build_perf_cases():
    out = []
    for name, cls, shape, dtype, est, note in PERF_SHAPES:
        attrs = dict(strides=STR1, pads=PAD1, dilations=DIL1, groups=1, data_format="NCDHW")
        attrs.update(PERF_ATTRS.get(name, {}))
        out.append(dict(
            case=name, cls=cls, dtype=dtype, y=list(shape["y"]),
            filter=list(shape["f"]), out_backprop=list(shape["dy"]),
            input_size=list(shape["y"]), attributes=attrs,
            model_est_gain=est,
            note=note + " | v1.8: 产品路径全部门控关闭，仅作不退化(<=3%)对照",
            threshold_pct=3.0,
            gate_pct=None,
            rounds_min=3,
        ))
    return out


def emit():
    os.makedirs(ST_DIR, exist_ok=True)
    os.makedirs(os.path.join(ST_DIR, "negative"), exist_ok=True)
    os.makedirs(os.path.join(ST_DIR, "determinism"), exist_ok=True)
    os.makedirs(PERF_DIR, exist_ok=True)

    # 1) positive ttk CSV
    path = os.path.join(ST_DIR, "ttk_kernel_conv3d_backprop_input_v2_streamk.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        for c in ttk_cases():
            w.writerow(_to_ttk_row(c))

    # 2) negative / edge CSV
    path = os.path.join(ST_DIR, "negative",
                        "ttk_kernel_conv3d_backprop_input_v2_streamk_negative.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        for c in negative_cases():
            w.writerow(_to_ttk_row(c))

    # 3) determinism cases
    path = os.path.join(ST_DIR, "determinism", "cases.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(build_det_cases(), fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    # 4) perf cases
    path = os.path.join(PERF_DIR, "perf_cases.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        meta = dict(kind="perf_cases", op="conv3d_backprop_input_v2",
                    soc="ascend950", rounds_min=3,
                    bottleneck_dims=["compute", "load_in", "store_out", "scalar"],
                    cases=build_perf_cases())
        fh.write(json.dumps(meta, ensure_ascii=False) + "\n")

    # 5) full 61-case table (csv + md)
    rows = build_case_table_rows()
    path = os.path.join(ST_DIR, "case_table_streamk.csv")
    cols = ["case_id", "level", "kind", "ttk_case", "dtype", "y_shape", "filter_shape",
            "dy_shape", "attrs", "expected", "assertions", "notes", "path", "source"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})

    md = ["# conv3d_backprop_input_v2 核间切K / 确定性 ST 用例表（2.1 v2.1）", "",
          "- 61 用例 / 62 组（L1-B-05 拆 a/b 两行）：L0 24（L0-R 16 + L0-N 8）、L1 21、L2 16",
          "- 期望 tiling 字段：`[CoreKSplit]` 8 字段 + estGain；`—` / 省略字段表示仅记录、不硬断言（I-7）",
          "- 判定层：P0 基线逐字节 / P1 `1-precision<=ptol` / P2 `max_abs` / P3 无 NaN+Inf / P4 差异分布 / P5 确定性 7 缓冲",
          "", "| 用例 | 级别 | 类型 | ttk 用例 | dtype | y | filter | dy | 期望 tiling | 断言 | 备注 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["case_id"], r["level"], r["kind"], _md_escape(r["ttk_case"]),
            _md_escape(r["dtype"]), _md_escape(r["y_shape"]), _md_escape(r["filter_shape"]),
            _md_escape(r["dy_shape"]), _md_escape(r["expected"]),
            _md_escape(r["assertions"]), _md_escape(r["notes"])))
    path = os.path.join(ST_DIR, "case_table_streamk.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    return dict(ttk=len(ttk_cases()), negative=len(negative_cases()), det=len(det_cases()),
                supplementary=len(SUPPLEMENTARY), legacy=len(LEGACY_IDS),
                primary=len(CASES), perf=len(PERF_SHAPES))


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def check():
    errs = []
    # case counting: 61 primary cases; L1-B-05 is one case with a/b rows
    ids = [c["id"] for c in CASES]
    if len(ids) != len(set(ids)):
        errs.append("duplicate case ids")
    l0 = [c for c in CASES if c["level"] == "L0"]
    l1 = [c for c in CASES if c["level"] == "L1"]
    l2 = [c for c in CASES if c["level"] == "L2"]
    # The 61-case budget = 16 legacy regressions (L0-R) + the rows below; L1-B-05 is
    # one logical case materialised as two executable rows (a/b).
    b05 = [c for c in CASES if c["id"].startswith("L1-B-05")]
    if len(b05) != 2:
        errs.append("L1-B-05 must have a/b rows")
    legacy_n = len(LEGACY_IDS)
    total_cases = legacy_n + len(CASES) - (len(b05) - 1)
    if total_cases != 61:
        errs.append(f"total ST cases {total_cases} != 61")
    if len(l0) + legacy_n != 24:
        errs.append(f"L0 total {len(l0) + legacy_n} != 24")
    if len(l1) - (len(b05) - 1) != 21:
        errs.append(f"L1 total {len(l1) - (len(b05) - 1)} != 21")
    if len(l2) != 16:
        errs.append(f"L2 total {len(l2)} != 16")
    # every case must have at least one assertion
    for c in CASES:
        if not c["assertions"]:
            errs.append(f"{c['id']}: no assertions")
    # config sanity
    for c in CASES:
        if len(c["pads"]) != 6 or len(c["strides"]) != 5 or len(c["dilations"]) != 5:
            errs.append(f"{c['id']}: attr length")
        if c["data_format"] == "NCDHW" and len(c["input_size"]) != 5:
            errs.append(f"{c['id']}: input_size")
        if c["data_format"] == "NDHWC" and c["input_size"] != [c["y"][0], c["y"][2], c["y"][3],
                                                              c["y"][4], c["y"][1]]:
            errs.append(f"{c['id']}: NDHWC input_size order")
        if c["kind"] not in ("ttk", "det", "negative"):
            errs.append(f"{c['id']}: bad kind")
    # v1.8 §5.4: every ST case enable=0, reject reason present; counts 20/6/2/4/29
    from collections import Counter
    rej_counter = Counter()
    for c in CASES:
        if c["expect"].get("enable") != 0:
            errs.append(f"{c['id']}: v1.8 expects enable=0")
        if c["expect"].get("reject") not in ("ai-gate", "d5p", "D6", "D4", "not_101"):
            errs.append(f"{c['id']}: missing/invalid reject reason")
        if any(k in c["expect"] for k in ("ksplit", "rounds", "used_core", "tail_blocks",
                                          "slice_cout", "wsp_bytes", "est_gain")):
            errs.append(f"{c['id']}: split fields must be removed in v1.8")
        rej_counter[c["expect"].get("reject")] += 1
    rej_counter["not_101"] += len(LEGACY_IDS)   # the 16 legacy regressions
    expected_counts = {"ai-gate": 20, "d5p": 6, "D6": 2, "D4": 5, "not_101": 16 + 13}
    for k, v in expected_counts.items():
        if rej_counter[k] != v:
            errs.append(f"reject count {k}={rej_counter[k]} != {v}")
    # 62 rows = 61 cases + the L1-B-05 a/b split (the plan counts it as one case)
    if sum(rej_counter.values()) != 62:
        errs.append(f"reject row total {sum(rej_counter.values())} != 62")
    # perf shapes
    if len(PERF_SHAPES) != 8:
        errs.append(f"perf shapes {len(PERF_SHAPES)} != 8")
    # legacy drifts
    try:
        legacy_rows()
    except AssertionError as exc:
        errs.append(str(exc))
    # generated artifacts must round-trip through ast (ttk parses them)
    try:
        for c in ttk_cases():
            row = _to_ttk_row(c)
            ast.literal_eval(row["attributes"])
            ast.literal_eval(row["input_dtypes"])
            ast.literal_eval(row["input_data_ranges"])
            ast.literal_eval(row["precision_tolerances"])
            if set(row) != set(CSV_HEADER) or len(row) != 17:
                errs.append(f"{c['id']}: column set")
    except (ValueError, SyntaxError) as exc:
        errs.append(f"CSV field not parseable: {exc}")
    # expected value arithmetic self-consistency (2.1 §3.3.4)
    def wsp(n_slices, slice_bytes):
        return n_slices * slice_bytes
    checks = {
        "L0-N-01": wsp(1 * 32, 262144) == 8 * MB,
        "L0-N-03": wsp(1 * 35, 262144) == int(8.75 * MB),
        "L1-A-01": wsp(4 * 9, 262144) == 9 * MB,
        "L1-A-02": wsp(6 * 6, 262144) == 9 * MB,
        "L1-A-03": wsp(3 * 12, 215040) == 7741440,
        "L2-16": wsp(5 * 6, 65536) == 1966080,
        "L0-N-04": wsp(4 * 9, 258048) == 9289728,
    }
    for cid, ok in checks.items():
        if not ok:
            errs.append(f"{cid}: wspK arithmetic mismatch")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit", action="store_true", help="regenerate every generated artifact")
    ap.add_argument("--check", action="store_true", help="validate counts/schema/arithmetic")
    ap.add_argument("--stdout", choices=["ttk", "negative", "det", "perf", "table"])
    args = ap.parse_args(argv)

    errs = check()
    if args.check or errs:
        if errs:
            print("CHECK FAILED:", file=sys.stderr)
            for e in errs:
                print(" - " + e, file=sys.stderr)
            return 1
        print("check OK: 61 primary ST cases (L0 24 / L1 21 / L2 16), "
              f"{len(ttk_cases())} ttk rows, {len(negative_cases())} negative/edge rows, "
              f"{len(det_cases())} determinism cases, {len(PERF_SHAPES)} perf shapes")
        if not args.emit and not args.stdout:
            return 0
    if args.emit:
        stats = emit()
        print("emitted:", json.dumps(stats, ensure_ascii=False))
        return 0
    if args.stdout == "ttk":
        w = csv.DictWriter(sys.stdout, fieldnames=CSV_HEADER)
        w.writeheader()
        for c in ttk_cases():
            w.writerow(_to_ttk_row(c))
        return 0
    if args.stdout == "negative":
        w = csv.DictWriter(sys.stdout, fieldnames=CSV_HEADER)
        w.writeheader()
        for c in negative_cases():
            w.writerow(_to_ttk_row(c))
        return 0
    if args.stdout == "det":
        print(json.dumps(build_det_cases(), indent=2, ensure_ascii=False))
        return 0
    if args.stdout == "perf":
        print(json.dumps(build_perf_cases(), indent=2, ensure_ascii=False))
        return 0
    if args.stdout == "table":
        for r in build_case_table_rows():
            print(" | ".join(str(r[k]) for k in ("case_id", "level", "kind", "expected")))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
