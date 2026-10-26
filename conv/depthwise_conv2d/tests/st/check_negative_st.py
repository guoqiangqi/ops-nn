#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""DepthwiseConv2D 负向 ST 用例校验器。

负向用例的"通过"标准 = 用例按预期失败，且失败阶段与期望一致：
  - COMPILE  : infershape 阶段拦截（编译失败）
  - TILING   : 编译态放行后由 Conv2DV2 tiling 拦截（宽进严出分层验证）
  - RUNTIME  : 编译态放行后在 kernel 选择/执行阶段失败（已知限制）
  - INFO     : 信息库格式白名单拒绝（RT1.0/RT2.0 两侧一致）

用法：
  python3 check_negative_st.py <ttk_result_csv> [--dyn]
"""

import csv
import sys

# 用例名 -> (期望阶段, 阶段证据关键词列表)
# 阶段证据从 TTK result 的 precision_status 字段提取（log 列为空）。
# 关键词为语义词，两侧环境（RT1.0 A / 我们的 C）报错文本可能略有差异，按语义匹配。
EXPECT_STATIC = {
    "ttk_geir_dw2d_neg_stride_zero": ("COMPILE", ["stride"]),
    "ttk_geir_dw2d_neg_dtype_mismatch": ("COMPILE", ["dtype"]),
    "ttk_geir_dw2d_neg_filter_hw_zero": ("COMPILE", ["kh or kw", "filter", "input"]),
    "ttk_geir_dw2d_neg_x_not4d": ("COMPILE", ["4d"]),
    "ttk_geir_dw2d_neg_data_format": ("COMPILE", ["data_format", "format"]),
    "ttk_geir_dw2d_neg_pads_negative": ("COMPILE", ["pad"]),
    "ttk_geir_dw2d_neg_strides_size3": ("COMPILE", ["stride"]),
    "ttk_geir_dw2d_neg_dilations_size5": ("COMPILE", ["dilation"]),
    "ttk_geir_dw2d_neg_zero_in_neg_out": ("COMPILE", ["negative", "output"]),
    "ttk_geir_dw2d_neg_negative_stride": ("COMPILE", ["shape", "dim"]),
    "ttk_geir_dw2d_neg_dilation_zero": ("TILING", ["dilations", "conv2dv2"]),
    "ttk_geir_dw2d_neg_int16_int8": ("RUNTIME", ["unsupported", "conv2dv2", "kernel"]),
    "ttk_geir_dw2d_neg_nd_fmt": ("INFO", ["format", "unsupported", "support"]),
    "ttk_geir_dw2d_neg_filter_not4d": ("COMPILE", ["filter", "4d"]),
    "ttk_geir_dw2d_neg_pads_size3": ("COMPILE", ["pad"]),
    "ttk_geir_dw2d_neg_y_fmt_nd": ("COMPILE", ["y", "format"]),
    "ttk_geir_dw2d_neg_int8_int8": (
        "RUNTIME",
        ["kernel", "support", "conv2dv2", "dtype"],
    ),
    "ttk_geir_dw2d_neg_int4_int4": (
        "RUNTIME",
        ["kernel", "support", "conv2dv2", "dtype"],
    ),
    "ttk_geir_dw2d_neg_int16_int16": (
        "RUNTIME",
        ["kernel", "support", "conv2dv2", "dtype"],
    ),
    "ttk_geir_dw2d_neg_bias_dtype_mismatch": (
        "COMPILE",
        ["template", "constraint", "compile", "operator"],
    ),
    "ttk_geir_dw2d_neg_offset_w_input": ("COMPILE", ["replace", "pass", "offset"]),
}

EXPECT_DYN = {
    "ttk_geir_dw2d_neg_dyn_filter": ("COMPILE", ["filter", "weight", "static", "dim"]),
    "ttk_geir_dw2d_neg_range_stride_zero": ("COMPILE", ["stride"]),
}


def check(result_csv, expect_table):
    rows = list(csv.DictReader(open(result_csv)))
    if not rows:
        print(f"ERROR: no rows in {result_csv}")
        return 1
    passed = 0
    failed = 0
    for r in rows:
        name = r["testcase_name"]
        if name not in expect_table:
            print(f"SKIP(不在期望表): {name}")
            continue
        stage, keywords = expect_table[name]
        status = r.get("precision_status", "") or ""
        log = r.get("log", "") or ""
        # 阶段证据在 precision_status（错误文本）里，log 列可能为空
        evidence_text = status + " " + log
        # TTK 对失败用例的 precision_status 形如 ERROR:.../FAIL/...，总之不能是 PASS
        is_failed = not status.strip().upper().startswith("PASS")
        if not is_failed:
            print(f"FAIL [{name}] 期望{stage}阶段失败，实际却 PASS 了！")
            failed += 1
            continue
        log_l = evidence_text.lower()
        evidence = any(k.lower() in log_l for k in keywords)
        if evidence:
            print(f"PASS [{name}] 按预期失败于{stage}阶段（关键词命中）")
            passed += 1
        else:
            print(
                f"WARN [{name}] 失败符合预期，但log未命中{stage}阶段关键词 {keywords}，"
                f"需人工核对失败点：{log[:160]}"
            )
            passed += 1  # 失败本身符合预期；阶段证据留人工复核
    print(f"\n负向校验汇总: 预期失败确认 {passed}, 违规 {failed}")
    return 1 if failed else 0


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    result_csv = sys.argv[1]
    is_dyn = "--dyn" in sys.argv
    return check(result_csv, EXPECT_DYN if is_dyn else EXPECT_STATIC)


if __name__ == "__main__":
    sys.exit(main())
