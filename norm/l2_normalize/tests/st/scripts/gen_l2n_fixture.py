#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
生成 L2Normalize CPU golden 对拍 fixture（迭代二：L0+L1 全 dtype）。

数据流（TEST.md §6.2 / §9）：
    真值源 CSV（tests/st/testcases/l2_normalize_{l0,l1}_test_cases.csv）
      → 筛选（dtype ∈ --dtypes；--levels 选择分级；L1 子集 --subset curated|all）
      → 逐用例：
          seed   = sha256(testcase_name) 前 8 字节（固定，与用例顺序无关，可复现）
          input  = PCG64(seed).uniform(lo, hi, shape) → round-to-nearest-even → 输入 dtype
          golden = compute_golden_fp64(input, axis, eps)     # 独立参考实现（tests/assets/golden.py）
      → 输出：
          <out>/<name>.input.f16.bin / .input.f32.bin   测试输入（小端，按 dtype）
          <out>/<name>.golden.f64.bin                   float64（小端）FP64 golden 真值
          <out>/manifest.tsv                            元数据（供 C++ 侧核对，防两侧用例表漂移）

dyn_*（GEIR 动态维，is_enabled=0）：fixture 按 remark 的 typical=(...) 典型 shape 生成
（Mock/golden 链路与 golden 交叉验证口径；GEIR 动态模式执行由 TTK GEIR 承担）。

manifest.tsv 列（TAB 分隔，首行注释以 # 开头，与迭代一格式一致）：
    name  dtype  rank  dims  axis  eps  lo  hi  numel  seed
    * dims / axis 为逗号分隔整数；axis 为空字符串 = 空 axis（不归约）
    * eps / lo / hi 以 %.17g 输出（IEEE 双精度可往返解析）
    * attributes 省略的用例写解析后的默认值（axis 空、eps 1e-4）
"""

import argparse
import csv
import hashlib
import os
import re
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ASSETS_DIR = os.path.join(_SCRIPT_DIR, "..", "..", "assets")
sys.path.insert(0, _ASSETS_DIR)

from golden import compute_golden_fp64  # noqa: E402 (独立参考实现，路径注入在前)

_TC_DIR = os.path.join(_SCRIPT_DIR, "..", "testcases")

# L1 curated 子集（迭代二默认对拍口径）：spec boundary/extreme/determinism 全量 +
# fn_* 结构代表（rank 1/8、多轴/乱序/负边界、全轴、eps 档位、非对齐、SPLIT_D/ARA rowsplit、
# 1 元素、5D/8D 多段）——覆盖全部结构变体，作为 C++ golden vs numpy golden 的交叉验证锚点。
_L1_CURATED_EXACT = {
    "l2_normalize_L1_fn_rank1_7_ax0_fp32",
    "l2_normalize_L1_fn_rank8_all2_ax7_fp16",
    "l2_normalize_L1_fn_rank8_all2_axneg8",
    "l2_normalize_L1_fn_rank8_multiseg_ax1357",
    "l2_normalize_L1_fn_ax_all_2x3x4",
    "l2_normalize_L1_fn_ax_unordered_20_2x3x4",
    "l2_normalize_L1_fn_ax_neg_multi_2x3x4",
    "l2_normalize_L1_fn_ax_contig_01_4x6x8",
    "l2_normalize_L1_fn_ax_neg2_2x3x4",
    "l2_normalize_L1_fn_eps_1_16x64",
    "l2_normalize_L1_fn_eps_1e6_16x64",
    "l2_normalize_L1_fn_mseg_5d_ax024",
    "l2_normalize_L1_fn_rank4_1x24x1x256_ax0123",
    "l2_normalize_L1_fn_elewise_min_1",
    "l2_normalize_L1_fn_ar_misalign_100x33",
    "l2_normalize_L1_fn_ara_col_100x33",
    "l2_normalize_L1_fn_ara_rowsplit_4x4096x128_fp32",
    "l2_normalize_L1_fn_ar_split_16x32768_fp16",
}
_L1_CURATED_PREFIX = (
    "l2_normalize_L1_spec_bc",
    "l2_normalize_L1_spec_xt",
    "l2_normalize_L1_det_",
    "l2_normalize_L1_dyn_",
)

_TYPICAL_RE = re.compile(r"typical=\(([^)]*)\)")


def _seed_from_name(name):
    """用例名派生固定种子（sha256 前 8 字节，big-endian），与 CSV 行序无关。"""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")


def _safe_eval(expr):
    """受限 eval：probe/L2 行的值域含裸 nan/inf/Infinity 名字节点。"""
    return eval(
        expr,
        {"__builtins__": {}},
        {
            "nan": float("nan"),
            "NaN": float("nan"),
            "inf": float("inf"),
            "Infinity": float("inf"),
        },
    )  # noqa: S307 (受控输入：本仓 ascendc-st-design 交付 CSV)


def _parse_row(row):
    """解析一行正向 CSV（L0/L1）→ 用例字典；不满足筛选条件返回 None。"""
    if row.get("api_name") != "l2_normalize":
        return None
    shapes = _safe_eval(row["tensor_view_shapes"])
    shape = tuple(int(d) for d in shapes[0])
    dtypes = _safe_eval(row["tensor_dtypes"])
    dtype = dtypes[0]
    ranges = _safe_eval(row["input_data_ranges"])
    lo, hi = float(ranges[0][0]), float(ranges[0][1])
    attr_raw = row.get("attributes", "").strip()
    if attr_raw:
        attrs = _safe_eval(attr_raw)
        axis = tuple(int(a) for a in attrs.get("axis", []))
        eps = float(attrs.get("eps", 1e-4))
    else:  # 属性整体省略 → REG_OP 默认 axis={}/eps=1e-4
        axis, eps = (), 1e-4
    remark = row.get("remark", "")

    # dyn_* 行：CSV dims 含 -1 动态维 → fixture/typical 口径使用 remark 的典型 shape
    typical = None
    if any(d < 0 for d in shape):
        m = _TYPICAL_RE.search(remark)
        if not m:
            raise SystemExit(
                "ERROR: 动态维用例缺少 typical=(...): %s" % row["testcase_name"]
            )
        typical = tuple(int(t.strip()) for t in m.group(1).split(",") if t.strip())

    return {
        "name": row["testcase_name"],
        "dtype": dtype,
        "shape": typical if typical is not None else shape,
        "csv_shape": shape,
        "dynamic": typical is not None,
        "axis": axis,
        "eps": eps,
        "lo": lo,
        "hi": hi,
        "enabled": str(row.get("is_enabled", "0")).strip() == "1",
        "remark": remark,
    }


def _curated(case):
    if any(case["name"].startswith(p) for p in _L1_CURATED_PREFIX):
        return True
    return case["name"] in _L1_CURATED_EXACT


def load_cases(csv_path, dtypes, subset):
    level = os.path.basename(csv_path).split("_")[2]  # l0 / l1
    selected = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            case = _parse_row(row)
            if case is None or case["dtype"] not in dtypes:
                continue
            if level == "l1":
                if subset == "curated" and not _curated(case):
                    continue
            selected.append(case)
    return selected


def generate(csv_paths, out_dir, dtypes, subset):
    os.makedirs(out_dir, exist_ok=True)
    selected = []
    for path in csv_paths:
        selected.extend(load_cases(path, dtypes, subset))

    if not selected:
        raise SystemExit(
            "ERROR: 没有满足筛选条件的用例（dtypes=%s, subset=%s）"
            % (",".join(dtypes), subset)
        )

    manifest_path = os.path.join(out_dir, "manifest.tsv")
    total_bytes = 0
    n_dyn = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        mf.write("# name\tdtype\trank\tdims\taxis\teps\tlo\thi\tnumel\tseed\n")
        for case in selected:
            seed = _seed_from_name(case["name"])
            rng = np.random.default_rng(seed)
            numel = int(np.prod(case["shape"])) if case["shape"] else 1
            raw = rng.uniform(case["lo"], case["hi"], size=case["shape"])
            if case["dtype"] == "float16":
                inp = raw.astype(
                    np.float16
                )  # round-to-nearest-even → 输入即 fp16 可表示值
            else:
                inp = raw.astype(np.float32)
            gold = compute_golden_fp64(
                inp.astype(np.float64), axis=case["axis"], eps=case["eps"]
            )
            assert gold.shape == inp.shape, "golden shape 不一致: %s" % case["name"]
            if not np.all(np.isfinite(gold)):
                raise SystemExit(
                    "ERROR: golden 含非有限值（越出锁定 Golden 域）: %s" % case["name"]
                )

            suffix = "f16" if case["dtype"] == "float16" else "f32"
            inp_bin = os.path.join(out_dir, "%s.input.%s.bin" % (case["name"], suffix))
            gold_bin = os.path.join(out_dir, "%s.golden.f64.bin" % case["name"])
            inp.astype("<f2" if case["dtype"] == "float16" else "<f4").tofile(inp_bin)
            gold.astype("<f8").tofile(gold_bin)
            es = 2 if case["dtype"] == "float16" else 4
            total_bytes += numel * es + numel * 8
            if case["dynamic"]:
                n_dyn += 1

            dims_str = ",".join(str(d) for d in case["shape"])
            axis_str = ",".join(str(a) for a in case["axis"])
            mf.write(
                "\t".join(
                    [
                        case["name"],
                        case["dtype"],
                        str(len(case["shape"])),
                        dims_str,
                        axis_str,
                        "%.17g" % case["eps"],
                        "%.17g" % case["lo"],
                        "%.17g" % case["hi"],
                        str(numel),
                        str(seed),
                    ]
                )
                + "\n"
            )
            if case["dynamic"]:
                print(
                    "  [GEN] %-44s shape=%-22s (typical) axis=%-8s eps=%-10.6g numel=%-8d"
                    % (
                        case["name"],
                        str(case["shape"]),
                        str(list(case["axis"])),
                        case["eps"],
                        numel,
                    )
                )
            else:
                print(
                    "  [GEN] %-44s shape=%-22s axis=%-8s eps=%-10.6g numel=%-8d max|golden|=%.6g"
                    % (
                        case["name"],
                        str(case["shape"]),
                        str(list(case["axis"])),
                        case["eps"],
                        numel,
                        float(np.max(np.abs(gold))),
                    )
                )
    return selected, manifest_path, total_bytes, n_dyn


def main():
    parser = argparse.ArgumentParser(
        description="生成 L2Normalize CPU golden 对拍 fixture"
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="单 CSV 覆盖（兼容迭代一口径）；默认按 --levels 从 testcases/ 取",
    )
    parser.add_argument(
        "--levels",
        default="l0",
        help="分级，逗号分隔（默认 l0=迭代一口径；迭代二 l0,l1）",
    )
    parser.add_argument(
        "--dtypes",
        default="float16",
        help="筛选 dtype，逗号分隔（默认 float16；迭代二 float16,float32）",
    )
    parser.add_argument(
        "--subset",
        default="curated",
        choices=["curated", "all"],
        help="L1 子集：curated=结构代表（默认）；all=全量（含 dyn 典型 shape）",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(_SCRIPT_DIR, "..", "build-mock", "fixtures"),
        help="fixture 输出目录",
    )
    args = parser.parse_args()

    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]
    if args.csv:
        csv_paths = [args.csv]
    else:
        levels = [lv.strip() for lv in args.levels.split(",") if lv.strip()]
        csv_paths = [
            os.path.join(_TC_DIR, "l2_normalize_%s_test_cases.csv" % lv)
            for lv in levels
        ]

    print("=" * 78)
    print(
        "L2Normalize golden fixture 生成（独立参考实现: tests/assets/golden.py, numpy FP64）"
    )
    print(
        "CSV 真值源: %s" % ", ".join(os.path.relpath(p, _SCRIPT_DIR) for p in csv_paths)
    )
    print("筛选: dtype ∈ {%s}；L1 subset=%s" % (",".join(dtypes), args.subset))
    print("输出目录: %s" % os.path.abspath(args.out))
    print("=" * 78)
    selected, manifest_path, total_bytes, n_dyn = generate(
        csv_paths, args.out, dtypes, args.subset
    )
    print("-" * 78)
    print(
        "共生成 %d 条用例 fixture（dyn typical %d 条）；manifest: %s；数据总量 %.1f MB"
        % (
            len(selected),
            n_dyn,
            os.path.relpath(manifest_path, args.out),
            total_bytes / 1048576.0,
        )
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
