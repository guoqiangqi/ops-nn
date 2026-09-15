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
专门复现 cla_gate_quant 问题用例：

    ClaGateQuant_single_bfloat16_e5m2_alg0_rint_T129_N17_D128

旧全量逻辑的 seed 计算方式：

    seed = base_seed + case_index * 1000

其中：

    base_seed = 20260905

如果按该 shape 的 40 条通路全量展开，目标用例在本 shape 内排第 21 条：

    seed = 20260905 + 21 * 1000 = 20281905

本脚本默认使用：

    --shape-file 泛化shape.csv
    --case-name ClaGateQuant_single_bfloat16_e5m2_alg0_rint_T129_N17_D128
    --case-seed 20281905
    --path-mode full

因此会以固定随机种子 20281905 只跑这一条用例。

如果之前是 816 shapes × 40 paths 的整体全量矩阵，旧顺序下目标用例排第
981 条，对应：

    seed = 20260905 + 981 * 1000 = 21241905

可以手动覆盖：

    python test_repro_T129_N17_D128.py --case-seed 21241905

用法：

    python test_repro_T129_N17_D128.py
    python test_repro_T129_N17_D128.py --dry-run
    python test_repro_T129_N17_D128.py --case-seed 21241905
    python test_repro_T129_N17_D128.py --dump-dir ./dump_T129_N17_D128
"""

import sys
from pathlib import Path

import test_precision_typical_shapes as typical

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SHAPE_FILE = SCRIPT_DIR / "泛化shape.csv"
DEFAULT_CASE_NAME = "ClaGateQuant_single_bfloat16_e5m2_alg0_rint_T129_N17_D128"
DEFAULT_CASE_SEED = 20281905


def _has_option(argv, option):
    return any(arg == option or arg.startswith(option + "=") for arg in argv)


def main():
    argv = sys.argv[1:]

    if not _has_option(argv, "--shape-file"):
        argv = ["--shape-file", str(DEFAULT_SHAPE_FILE)] + argv

    has_case_name = _has_option(argv, "--case-name")
    if not has_case_name:
        argv = ["--case-name", DEFAULT_CASE_NAME] + argv
        if not _has_option(argv, "--case-seed"):
            argv = ["--case-seed", str(DEFAULT_CASE_SEED)] + argv

    if not _has_option(argv, "--path-mode"):
        argv = ["--path-mode", "full"] + argv

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0]] + argv
        return typical.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    sys.exit(main())
