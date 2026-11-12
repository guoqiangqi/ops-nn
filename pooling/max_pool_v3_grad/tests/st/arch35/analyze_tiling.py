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

"""Classify executed kernel branches from real TTK binary tiling data.

These are source-condition witnesses, not instrumented device line coverage.
"""

import ast
import itertools
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
source = (
    ROOT / "pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_struct.h"
).read_text()
base = re.search(
    r"struct MaxPoolV3GradSpatialTilingData \{(.*?)\n\};", source, re.S
).group(1)
ext = re.search(r"struct MaxPoolV3GradNHWCTilingData \{(.*?)\n\};", source, re.S).group(
    1
)
FIELDS = re.findall(r"int64_t (\w+)\s*=", base) + [
    "cDim",
    "cOutputInner",
    "cOutputTail",
    "cOutputOuter",
    "outerBigKernel",
]


def decode(row):
    words = ast.literal_eval(row["bin_tiling_data"])
    values = [
        (words[i] & 0xFFFFFFFF) | ((words[i + 1] & 0xFFFFFFFF) << 32)
        for i in range(0, len(words), 2)
    ]
    assert len(values) == len(FIELDS), (row["testcase_name"], len(values), len(FIELDS))
    return dict(zip(FIELDS, values))


def axis_states(inner, tail, outer, pad, k, stride, pooled):
    result = set()
    for i in range(outer):
        size = tail if i == outer - 1 else inner
        origin = i * inner
        start = 0 if origin + pad < k else (origin + pad - k) // stride + 1
        end = min((origin + size - 1 + pad) // stride + 1, pooled)
        result.add((size, end - start))
    return result


def clipped_sizes(total, pooled, k, stride, pad):
    return {
        min(i * stride - pad + k, total) - max(i * stride - pad, 0)
        for i in range(pooled)
    }


def classify(row):
    key = int(row["bin_tiling_key"].split()[0])
    dtype = ast.literal_eval(row["input_dtypes"])[0]
    if key not in (275, 787):
        assert key in (2, 18, 258, 274), (row["testcase_name"], key)
        return {
            "simt_" + dtype,
            "simt_nhwc" if key in (18, 274) else "simt_nchw",
            "indices64" if key in (2, 18) else "indices32",
        }, {}
    d = decode(row)
    b = 4 if dtype == "float32" else 2
    labels = {"nhwc_check" if key == 787 else "nhwc_no_check", "dtype_" + dtype}
    labels.add(
        "padded"
        if any(d[x] for x in ["padH", "padW", "padHBack", "padWBack"])
        else "unpadded"
    )
    if d["normalCoreProcessNum"] > 1:
        labels.add("multiple_core_iterations")
    if d["tailCoreProcessNum"] != d["normalCoreProcessNum"]:
        labels.add("tail_core")
    for x in ["highAxis", "hOutput", "wOutput", "cOutput"]:
        if d[x + "Outer"] > 1:
            labels.add("split_" + x)
        if d[x + "Tail"] != d[x + "Inner"]:
            labels.add("tail_" + x)
    ns = {d["highAxisInner"], d["highAxisTail"]}
    cs = {d["cOutputInner"], d["cOutputTail"]}
    hs = axis_states(
        d["hOutputInner"],
        d["hOutputTail"],
        d["hOutputOuter"],
        d["padH"],
        d["hKernel"],
        d["hStride"],
        d["hArgmax"],
    )
    ws = axis_states(
        d["wOutputInner"],
        d["wOutputTail"],
        d["wOutputOuter"],
        d["padW"],
        d["wKernel"],
        d["wStride"],
        d["wArgmax"],
    )
    witnesses = {}
    for n, c, (h, ha), (w, wa) in itertools.product(ns, cs, hs, ws):
        state = {"n": n, "c": c, "h": h, "w": w, "ha": ha, "wa": wa}
        if ha == 0 or wa == 0:
            tag = "big_no_argmax" if d["outerBigKernel"] else "small_no_argmax"
            labels.add(tag)
            witnesses.setdefault(tag, state)
            continue
        if d["outerBigKernel"]:
            labels.add("big_kernel")
        elif d["cDim"] * b > 128:
            labels.add("chunk_c")
            if c % 64 == 0:
                labels.add("chunk_c_full")
            else:
                labels.add("chunk_c_tail")
        elif ha * wa * c <= 64:
            tag = "multi_nc"
            labels.add(tag)
            batch = 64 // (ha * wa * c)
            labels.add(tag + ("_full" if n % batch == 0 else "_tail"))
            if n // batch > 1 or (n // batch == 1 and n % batch > 0):
                labels.add(tag + "_main_loop")
        elif wa * c <= 64:
            tag = "multi_row"
            labels.add(tag)
            batch = 64 // (wa * c)
            labels.add(tag + ("_full" if ha % batch == 0 else "_tail"))
            if ha // batch > 1 or (ha // batch == 1 and ha % batch > 0):
                labels.add(tag + "_main_loop")
        else:
            tag = "single_row"
            labels.add(tag)
            batch = 64 // c
            labels.add(tag + ("_full" if wa % batch == 0 else "_tail"))
            if wa // batch > 1 or (wa // batch == 1 and wa % batch > 0):
                labels.add(tag + "_main_loop")
        if dtype != "float32":
            tag = "single_line_" + dtype
        elif d["outerBigKernel"] and d["hProBatchSize"] * d["wProBatchSize"] >= 16:
            tag = "compensated"
        else:
            wc = wa // min(d["wProBatchSize"], wa)
            hc = ha // min(d["hProBatchSize"], ha)
            conc = 64 // c
            fit = 0 < c <= 64
            fit_hw = fit and wc * c <= 64
            fill_w = fit and wc >= conc and wc > 0
            fill_h = fill_w and hc >= (conc // wc if fill_w else 0) and hc > 0
            if conc <= 1 or wc * 8 > 256 or not fit or not fill_w:
                tag = "single_line_float32"
            elif wc * hc * 8 > 256 or not fit_hw or not fill_h:
                tag = "multiple_line_w"
            else:
                tag = "multiple_line_hw"
        labels.add(tag)
        witnesses.setdefault(tag, state)
    if d["outerBigKernel"]:
        khs = clipped_sizes(
            d["hOutput"], d["hArgmax"], d["hKernel"], d["hStride"], d["padH"]
        )
        kws = clipped_sizes(
            d["wOutput"], d["wArgmax"], d["wKernel"], d["wStride"], d["padW"]
        )
        cap = d["inputBufferSize"] // b
        for c, kh, kw in itertools.product(cs, khs, kws):
            if min(kh, kw) <= 0:
                continue
            aligned = (c + (32 // b) - 1) // (32 // b) * (32 // b)
            if kh * kw * aligned <= cap:
                labels.add("big_no_split")
            elif kw * aligned <= cap:
                labels.add("big_split_h")
            else:
                labels.add("big_split_w")
    return labels, witnesses
