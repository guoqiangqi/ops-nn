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
cla_gate_quant 精度测试 —— 泛化 shape 全场景。

本脚本复用同目录 test_precision_typical_shapes.py 的用例展开和精度比较逻辑，
只把默认 shape 文件换成人类可读的 `泛化shape.csv`，字段为：

    T,N,D,size_MB,类别,range_name,out_low,out_high,gate_low,gate_high,备注

合法通路：

    axis         : dual(双轴)   / single(单轴)
    quant        : fp8(35=e5m2, 36=e4m3fn) / fp4(40=e2m1, 41=e1m2)
    input dtype  : bfloat16 / float16
    scale_alg    : fp8 -> {0,1};   fp4 -> {0}
    round_mode   : fp8 -> {rint};  fp4 -> {rint, floor, round}

默认使用“交叉轮转”而不是每个 shape 全通路展开：

    --path-mode rotate
    --paths-per-shape 4

即每个 shape 只跑 4 条通路，参数在不同 shape 间轮转，全部 shape 合并后
仍覆盖全部 40 条合法通路。默认 816 个泛化 shape 约 3264 个用例。

需要每个 shape 都跑全部通路时：

    --path-mode full

用法与 test_precision_typical_shapes.py 完全一致，例如：

  # 查看泛化 shape 会展开多少用例，不执行
  python test_precision_generalized_shapes.py --dry-run

  # 先取前 10 个 shape 试跑
  python test_precision_generalized_shapes.py --shape-limit 10 --limit 50

  # 只跑双轴 + FP8 + bf16
  python test_precision_generalized_shapes.py --axis dual --quant fp8 --input-dtype bf16

  # 只跑 rint 取整
  python test_precision_generalized_shapes.py --round-mode rint

  # 只跑某个 shape 类别
  python test_precision_generalized_shapes.py --category N全量
  python test_precision_generalized_shapes.py --category T上界

  # 只跑某个输入 range
  python test_precision_generalized_shapes.py --range-name tiny
  python test_precision_generalized_shapes.py --range-name positive,negative

  # 默认每个 shape 交叉跑 4 条通路
  python test_precision_generalized_shapes.py --paths-per-shape 4

  # 每个 shape 跑全部 40 条合法通路（用例数会变多）
  python test_precision_generalized_shapes.py --path-mode full

  # 只跑一个指定 case
  python test_precision_generalized_shapes.py \
    --case-name ClaGateQuant_dual_bfloat16_e5m2_alg0_rint_T129_N1_D128

  # 也可以手动指定其他泛化 shape 文件
  python test_precision_generalized_shapes.py --shape-file my_shapes.csv

测试结束后默认生成带时间戳的结果 CSV：
  cla_gate_quant_precision_泛化shape_<YYYYmmdd_HHMMSS>.csv
"""

import sys
from pathlib import Path

import test_precision_typical_shapes as typical

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SHAPE_FILE = SCRIPT_DIR / "泛化shape.csv"


def _has_option(argv, option):
    return any(arg == option or arg.startswith(option + "=") for arg in argv)


def main():
    argv = sys.argv[1:]
    if not _has_option(argv, "--shape-file"):
        argv = ["--shape-file", str(DEFAULT_SHAPE_FILE)] + argv

    old_argv = sys.argv
    try:
        sys.argv = [sys.argv[0]] + argv
        return typical.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    sys.exit(main())
