#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
l2_normalize AR_FULLLOAD 直调联调驱动（ST fixture × 主线 kernel，cannsim 仿真）。

流程：
  1. 读 ST fixture manifest（tests/st/build-mock/fixtures/manifest.tsv，
     由 tests/st/scripts/gen_l2n_fixture.py 从 L0 CSV 真值源生成）。
  2. 合轴判定复刻（主线 CollapseDims 的 python 镜像）：负轴转正 -> 标记 R ->
     消 size-1 A 维 -> 合并相邻同型；segCount==1 且 a0Size==1 -> AR 候选
     （FULLLOAD/SPLIT_D 阈值由 host 侧运行时判定，exit 2 -> SKIP）。
  3. 逐用例：env 注入 shape/eps/fixture 路径 -> 运行 cannsim 版 l2n_arfullload
     -> 输出与 FP64 golden 混合容差比对（spec numerical_tolerance FLOAT16:
     rtol=atol=2^-9, matched_ratio>=0.99, max_abs_error<=0.1）。

用法（在 cannsim 环境下，见 run.sh）：
  python3 scripts/run_st_arfullload.py [--binary build/l2n_arfullload] [--fixtures ../build-mock/fixtures]
"""

import argparse
import os
import subprocess
import sys

import numpy as np

# spec numerical_tolerance.per_dtype[FLOAT16]（L0_CASES.md §3 真值源）
FP16_RTOL = 0.001953125  # 2^-9
FP16_ATOL = 0.001953125  # 2^-9
FP16_RATIO_GATE = 0.99
FP16_MAX_ABS_LIMIT = 0.1


def collapse_dims(dims, axis_list, rank):
    """主线 CollapseDims 的 python 镜像（op_host/arch35/l2_normalize_tiling.cpp:168-247）。

    返回 (seg_count, a1_size, r_size, a0_size, total_num, dim_num, shape, strides)。
    """
    is_reduce = [False] * rank
    for a in axis_list:
        if a < 0:
            a += rank  # 负轴转正（调用方已转正，防御性重复）
        is_reduce[a] = True

    total_num = 1
    for d in dims:
        total_num *= d

    # Pass 1: drop size-1 A dims (keep every R dim)
    kept = []
    for i in range(rank):
        if (not is_reduce[i]) and dims[i] == 1:
            continue
        kept.append((dims[i], is_reduce[i]))

    # Pass 2: merge adjacent same-type dims
    merged = []
    for size, red in kept:
        if merged and merged[-1][1] == red:
            merged[-1] = (merged[-1][0] * size, red)
        else:
            merged.append((size, red))

    # Pass 3: strides + segment accounting
    dim_num = len(merged)
    shape = [m[0] for m in merged]
    strides = [1] * dim_num
    stride = 1
    for i in range(dim_num - 1, -1, -1):
        strides[i] = stride
        stride *= shape[i]

    seg_count = 0
    a1_size = 1
    r_size = 0
    a0_size = 1
    r_seg_seen = 0
    for i in range(dim_num):
        red = merged[i][1]
        if red:
            if r_seg_seen == 0:
                r_size = shape[i]
            r_seg_seen += 1
            if i == 0 or not merged[i - 1][1]:
                seg_count += 1
        else:
            if r_seg_seen == 0:
                a1_size *= shape[i]
            else:
                a0_size *= shape[i]
    return seg_count, a1_size, r_size, a0_size, total_num, dim_num, shape, strides


def load_manifest(fixture_dir):
    """读 manifest.tsv -> [{name, dtype, rank, dims, axis, eps, ...}]。"""
    cases = []
    with open(os.path.join(fixture_dir, "manifest.tsv"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 9:
                continue
            name, dtype, rank, dims, axis, eps, _lo, _hi, numel = fields[:9]
            cases.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "rank": int(rank),
                    "dims": [int(d) for d in dims.split(",")],
                    "axis": [int(a) for a in axis.split(",")] if axis else [],
                    "eps": float(eps),
                    "numel": int(numel),
                }
            )
    return cases


def run_case(binary, fixture_dir, work_dir, case, a1_size, r_size):
    """运行单条用例（cannsim 环境 env 由外层 run.sh 注入并继承）。"""
    input_path = os.path.join(fixture_dir, case["name"] + ".input.f16.bin")
    golden_path = os.path.join(fixture_dir, case["name"] + ".golden.f64.bin")
    output_path = os.path.join(work_dir, "output", case["name"] + ".output.f16.bin")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if not os.path.exists(input_path) or not os.path.exists(golden_path):
        return {"status": "MISS", "detail": "fixture 文件缺失"}

    env = os.environ.copy()
    env["L2N_A1"] = str(a1_size)
    env["L2N_R"] = str(r_size)
    env["L2N_EPS"] = repr(case["eps"])
    env["L2N_INPUT"] = input_path
    env["L2N_OUTPUT"] = output_path

    proc = subprocess.run(
        [binary], env=env, capture_output=True, text=True, timeout=1800
    )
    # exit 134 (SIGABRT) 为 camodel 清理阶段已知问题，输出已落盘则可接受（对齐 probe run.sh 口径）
    if proc.returncode not in (0, 134):
        if proc.returncode == 2:
            return {
                "status": "SKIP",
                "detail": "host 判定非 FULLLOAD（超 UB 阈值 -> SPLIT_D territory）",
            }
        return {
            "status": "RUN_FAIL",
            "detail": "exit=%d, stderr 尾: %s" % (proc.returncode, proc.stderr[-300:]),
        }
    if not os.path.exists(output_path):
        return {
            "status": "RUN_FAIL",
            "detail": "exit=%d 但输出未落盘" % proc.returncode,
        }

    actual = np.fromfile(output_path, dtype=np.float16).astype(np.float64)
    golden = np.fromfile(golden_path, dtype=np.float64)
    if actual.size != golden.size:
        return {
            "status": "FAIL",
            "detail": "size mismatch: out=%d golden=%d" % (actual.size, golden.size),
        }

    err = np.abs(actual - golden)
    tol = FP16_ATOL + FP16_RTOL * np.abs(golden)
    matched = float(np.count_nonzero(err <= tol)) / golden.size
    max_abs = float(err.max())
    ok = (matched >= FP16_RATIO_GATE) and (max_abs <= FP16_MAX_ABS_LIMIT)
    return {
        "status": "PASS" if ok else "FAIL",
        "matched_ratio": matched,
        "max_abs_error": max_abs,
        "detail": "ratio=%.6f, maxAbs=%.6e (gates: ratio>=%.2f, maxAbs<=%g)"
        % (matched, max_abs, FP16_RATIO_GATE, FP16_MAX_ABS_LIMIT),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="build/l2n_arfullload")
    ap.add_argument("--fixtures", default="../build-mock/fixtures")
    ap.add_argument(
        "--dtype",
        default="float16",
        help="只跑该 dtype 的 fixture（默认 float16，迭代一子集口径）",
    )
    args = ap.parse_args()

    binary = os.path.abspath(args.binary)
    fixture_dir = os.path.abspath(args.fixtures)
    if not os.path.exists(binary):
        print("[ERROR] binary 不存在: %s（先编译：见 run.sh）" % binary)
        return 1

    cases = load_manifest(fixture_dir)
    work_dir = os.getcwd()

    results = []
    ar_count = 0
    for case in cases:
        if case["dtype"] != args.dtype:
            continue
        rank = case["rank"]
        axis = [
            a + rank if a < 0 else a for a in case["axis"]
        ]  # 负轴转正（ResolveAttrs 语义）
        seg, a1, r_size, a0, total, _dn, _sh, _st = collapse_dims(
            case["dims"], axis, rank
        )

        # 判定表镜像（主线 L2NormalizeTilingFunc 优先级 1-4 的结构性部分）
        if total == 0:
            route = "EMPTY"
        elif len(axis) == 0:
            route = "ELEWISE"
        elif seg == 1 and a0 == 1:
            route = "AR"  # FULLLOAD/SPLIT_D 由 host 运行时阈值判定
            ar_count += 1
        elif seg == 1:
            route = "ARA_STRIDED"
        else:
            route = "MULTI_SEG"

        if route != "AR":
            print(
                "[skip] %-38s -> %s（非 AR 路由，本直调工程不覆盖）"
                % (case["name"], route)
            )
            continue

        print(
            "[run ] %-38s dims=%s axis=%s -> a1Size=%d, rSize=%d, eps=%g"
            % (case["name"], case["dims"], case["axis"], a1, r_size, case["eps"])
        )
        res = run_case(binary, fixture_dir, work_dir, case, a1, r_size)
        res["name"] = case["name"]
        results.append(res)
        tag = {
            "PASS": "PASS",
            "FAIL": "FAIL",
            "SKIP": "SKIP",
            "MISS": "MISS",
            "RUN_FAIL": "RUN_FAIL",
        }[res["status"]]
        print("       -> %s: %s" % (tag, res["detail"]))

    # ---- 汇总 ----
    n_pass = sum(1 for r in results if r["status"] == "PASS")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_skip = sum(1 for r in results if r["status"] in ("SKIP", "MISS", "RUN_FAIL"))
    print("")
    print("=" * 72)
    print(
        "AR_FULLLOAD 直调联调汇总（dtype=%s）: AR 路由用例 %d 条, 执行 %d 条"
        % (args.dtype, ar_count, len(results))
    )
    print("  PASS=%d  FAIL=%d  SKIP/ERR=%d" % (n_pass, n_fail, n_skip))
    if results:
        print(
            "  max_abs_error 分布: %s"
            % ", ".join("%.6e" % r.get("max_abs_error", float("nan")) for r in results)
        )
        print(
            "  matched_ratio  分布: %s"
            % ", ".join("%.6f" % r.get("matched_ratio", float("nan")) for r in results)
        )
    print("=" * 72)
    return 0 if (n_fail == 0 and n_skip == 0 and n_pass > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
