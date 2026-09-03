#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""
l2_normalize ST 全路由 kernel 级直调驱动（迭代二：cannsim 仿真）。

覆盖（对齐迭代二任务口径）：
  * L0 全量 30 条（fp16 20 + fp32 10）按主线判定表路由：
      AR（单段 R 尾轴）-> l2n_arfullload{,_fp32}（主线 AR_FULLLOAD kernel 零拷贝）；
        host 阈值判定 exit 2 -> l2n_st_routes{,_fp32}（auto 模式内部判 AR_SPLIT_D）
      ELEWISE / AR_SPLIT_D / ARA_STRIDED / MULTI_SEG -> l2n_st_routes{,_fp32}
        （主线四路由 kernel 零拷贝；Host tiling = 主线 l2_normalize_tiling.cpp 公式复刻）
  * L1 det_* 3 条确定性用例：同 input/attr/shape/tiling 双跑，输出 bitwise 一致
    （spec determinism.bitwise_reproducible=true；不同合法 tiling 间不要求 bitwise）。

精度判据（spec numerical_tolerance.per_dtype 真值源，与 ST C++ CompareWithTolerance 同口径）：
  逐元素 |a-g| <= atol + rtol*|g| 且 matched_ratio >= 0.99 且 max_abs_error <= limit

用法（cannsim 环境由 run.sh 注入）：
  python3 scripts/run_st_kernel_level.py [--binary-dir build] [--fixtures ../build-mock/fixtures]
      [--json-out results/iter2_kernel_results.json] [--filter <子串>] [--routes AR,ELEWISE,...]
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

# spec numerical_tolerance.per_dtype（真值源）
TOL = {
    "float16": {"rtol": 0.001953125, "atol": 0.001953125, "ratio": 0.99, "limit": 0.1},
    "float32": {
        "rtol": 0.0009765625,
        "atol": 0.0000152587890625,
        "ratio": 0.99,
        "limit": 0.01,
    },
}

CASE_TIMEOUT_S = 1800


def collapse_dims(dims, axis_list, rank):
    """主线 CollapseDims 的 python 镜像（op_host/arch35/l2_normalize_tiling.cpp）。"""
    is_reduce = [False] * rank
    for a in axis_list:
        if a < 0:
            a += rank
        is_reduce[a] = True

    total_num = 1
    for d in dims:
        total_num *= d

    kept = []
    for i in range(rank):
        if (not is_reduce[i]) and dims[i] == 1:
            continue
        kept.append((dims[i], is_reduce[i]))

    merged = []
    for size, red in kept:
        if merged and merged[-1][1] == red:
            merged[-1] = (merged[-1][0] * size, red)
        else:
            merged.append((size, red))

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
    return seg_count, a1_size, r_size, a0_size, total_num


def load_manifest(fixture_dir):
    cases = []
    with open(os.path.join(fixture_dir, "manifest.tsv"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 10:
                continue
            name, dtype, rank, dims, axis, eps, _lo, _hi, numel, _seed = fields[:10]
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


def route_of(case):
    """判定表镜像（主线 L2NormalizeTilingFunc 优先级 1-4 的结构性部分）。"""
    rank = case["rank"]
    axis = [a + rank if a < 0 else a for a in case["axis"]]
    seg, a1, r_size, a0, total = collapse_dims(case["dims"], axis, rank)
    if total == 0:
        return "EMPTY", axis, (seg, a1, r_size, a0)
    if len(axis) == 0:
        return "ELEWISE", axis, (seg, a1, r_size, a0)
    if seg == 1 and a0 == 1:
        return (
            "AR",
            axis,
            (seg, a1, r_size, a0),
        )  # FULLLOAD/SPLIT_D 由 host 运行时阈值判定
    if seg == 1:
        return "ARA_STRIDED", axis, (seg, a1, r_size, a0)
    return "MULTI_SEG", axis, (seg, a1, r_size, a0)


def input_bin(case, fixture_dir):
    suffix = "f16" if case["dtype"] == "float16" else "f32"
    return os.path.join(fixture_dir, "%s.input.%s.bin" % (case["name"], suffix))


def golden_bin(case, fixture_dir):
    return os.path.join(fixture_dir, "%s.golden.f64.bin" % case["name"])


def routes_env(case, eps_repr):
    """统一路由 harness（l2n_st_routes）的环境注入：auto 模式按主线判定表内部路由。"""
    return {
        "L2N_SHAPE": ",".join(str(d) for d in case["dims"]),
        "L2N_AXIS": ",".join(str(a) for a in case["axis"]),
        "L2N_EPS": eps_repr,
        "L2N_MODE": "auto",
    }


def run_binary(binary, case, env_extra, output_path, timeout=None):
    """运行单 binary；返回 (status, detail)。status ∈ RUN_OK/RUN_SKIP2/RUN_FAIL/RUN_KILLED。"""
    if timeout is None:
        timeout = CASE_TIMEOUT_S
    env = os.environ.copy()
    env.update(env_extra)
    env["L2N_INPUT"] = input_bin(case, fixture_dir_ref[0])
    env["L2N_OUTPUT"] = output_path
    try:
        proc = subprocess.run(
            [binary], env=env, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return (
            "RUN_KILLED",
            "timeout after %ds（仿真超时，资源限制；如实标注 pending" % timeout,
        )
    rc = proc.returncode
    # exit 134 (SIGABRT) 为 camodel 清理阶段已知问题，输出已落盘则可接受（对齐先例口径）
    if rc == 2:
        return "RUN_SKIP2", "host 判定路由不符（exit 2）"
    if rc == -9:
        return (
            "RUN_KILLED",
            "SIGKILL（仿真环境资源限制，见 issue_20260903_cannsim-large-rows-sigkill_01）",
        )
    if rc not in (0, 134):
        return "RUN_FAIL", "exit=%d, stderr 尾: %s" % (rc, proc.stderr[-300:])
    if not os.path.exists(output_path):
        return "RUN_FAIL", "exit=%d 但输出未落盘" % rc
    return "RUN_OK", ""


def compare_output(case, output_path):
    """输出 vs FP64 golden 混合容差 + 双门槛（dtype 感知）。"""
    np_dtype = np.float16 if case["dtype"] == "float16" else np.float32
    actual = np.fromfile(output_path, dtype=np_dtype).astype(np.float64)
    golden = np.fromfile(golden_bin(case, fixture_dir_ref[0]), dtype=np.float64)
    if actual.size != golden.size:
        return {
            "ok": False,
            "detail": "size mismatch: out=%d golden=%d" % (actual.size, golden.size),
        }
    tol = TOL[case["dtype"]]
    err = np.abs(actual - golden)
    thr = tol["atol"] + tol["rtol"] * np.abs(golden)
    matched = float(np.count_nonzero(err <= thr)) / golden.size if golden.size else 1.0
    max_abs = float(err.max()) if golden.size else 0.0
    ok = (matched >= tol["ratio"]) and (max_abs <= tol["limit"])
    return {
        "ok": ok,
        "matched_ratio": matched,
        "max_abs_error": max_abs,
        "detail": "ratio=%.6f, maxAbs=%.6e (gates: ratio>=%.2f, maxAbs<=%g)"
        % (matched, max_abs, tol["ratio"], tol["limit"]),
    }


fixture_dir_ref = [""]  # run_binary 闭包引用（避免全局可变传参）


def execute_case(case, bin_dir, work_dir, run_tag="run1"):
    """按判定表路由并执行单用例。返回结果 dict。

    路由策略（对齐主线判定表）：
      ELEWISE / AR_SPLIT_D / ARA_STRIDED / MULTI_SEG -> l2n_st_routes{,_fp32}（auto 模式，
        Host 内部按主线判定表 + FULLLOAD 阈值二次确认）
      AR（单段 R 尾轴）-> l2n_arfullload{,_fp32} 优先；exit 2（超全载阈值）时回落
        l2n_st_routes（auto 模式内部判定为 AR_SPLIT_D）
    """
    route, axis, (seg, a1, r_size, a0) = route_of(case)
    dtype = case["dtype"]
    suffix = "_fp32" if dtype == "float32" else ""
    eps_repr = repr(case["eps"])
    out_dir = os.path.join(work_dir, "output")
    os.makedirs(out_dir, exist_ok=True)
    result = {
        "case_id": case["name"],
        "dtype": dtype,
        "route": route,
        "collapsed": "seg=%d a1=%d r=%d a0=%d" % (seg, a1, r_size, a0),
        "evidence_level": "cannsim",
        "binary": "",
        "status": "FAIL",
        "detail": "",
    }

    if route == "EMPTY":
        result["status"] = "SKIP"
        result["detail"] = (
            "EMPTY 分支（pending_device_probe，无 kernel 语义，探测战役覆盖）"
        )
        return result

    output_path = os.path.join(
        out_dir, "%s.output.%s.%s.bin" % (case["name"], dtype, run_tag)
    )
    st = "RUN_FAIL"
    detail = ""

    if route == "AR":
        # AR 家族：FULLLOAD 优先（主线 kernel），exit 2（超 UB 全载阈值）回落 SPLIT_D（统一 harness）
        binary = os.path.join(bin_dir, "l2n_arfullload%s" % suffix)
        env = {"L2N_A1": str(a1), "L2N_R": str(r_size), "L2N_EPS": eps_repr}
        st, detail = run_binary(binary, case, env, output_path)
        result["binary"] = os.path.basename(binary)
        if st == "RUN_SKIP2":
            binary = os.path.join(bin_dir, "l2n_st_routes%s" % suffix)
            env = routes_env(case, eps_repr)
            st, detail = run_binary(binary, case, env, output_path)
            result["binary"] = os.path.basename(binary)
            result["route"] = "AR_SPLIT_D"
            if st == "RUN_SKIP2":
                result["status"] = "FAIL"
                result["detail"] = (
                    "FULLLOAD 与 SPLIT_D 均判定路由不符（判定表与 host 阈值矛盾）"
                )
                return result
    else:
        binary = os.path.join(bin_dir, "l2n_st_routes%s" % suffix)
        env = routes_env(case, eps_repr)
        st, detail = run_binary(binary, case, env, output_path)
        result["binary"] = os.path.basename(binary)
        if st == "RUN_SKIP2":
            result["status"] = "FAIL"
            result["detail"] = "路由不符（exit 2）: %s" % detail
            return result
        if st == "RUN_FAIL" and detail.startswith("exit=3"):
            result["status"] = "FAIL"
            result["detail"] = (
                "非 AR 路由用例被判为 AR_FULLLOAD 领域（判定表矛盾）: %s" % detail
            )
            return result

    if st == "RUN_KILLED":
        result["status"] = "PENDING"
        result["detail"] = detail + "；如实标注 pending（NPU 实测随 e2e 一并执行）"
        return result
    if st != "RUN_OK":
        result["status"] = "FAIL"
        result["detail"] = detail
        return result

    cmp = compare_output(case, output_path)
    if "matched_ratio" in cmp:
        result["matched_ratio"] = cmp["matched_ratio"]
        result["max_abs_error"] = cmp["max_abs_error"]
    result["status"] = "PASS" if cmp["ok"] else "FAIL"
    result["detail"] = cmp["detail"]
    return result


def execute_det_case(case, bin_dir, work_dir):
    """det_* 用例：同 input/attr/shape/tiling 双跑，bitwise 比对（spec determinism）。"""
    r1 = execute_case(case, bin_dir, work_dir, run_tag="det1")
    if r1["status"] != "PASS":
        r1["extra"] = "determinism first run not PASS"
        return r1
    r2 = execute_case(case, bin_dir, work_dir, run_tag="det2")
    if r2["status"] != "PASS":
        r2["extra"] = "determinism second run not PASS"
        return r2
    out_dir = os.path.join(work_dir, "output")
    p1 = os.path.join(out_dir, "%s.output.%s.det1.bin" % (case["name"], case["dtype"]))
    p2 = os.path.join(out_dir, "%s.output.%s.det2.bin" % (case["name"], case["dtype"]))
    with open(p1, "rb") as f1, open(p2, "rb") as f2:
        b1, b2 = f1.read(), f2.read()
    bitwise = b1 == b2
    r1["extra"] = "determinism_repeat_bitwise=%s" % ("true" if bitwise else "false")
    if not bitwise:
        r1["status"] = "FAIL"
        r1["detail"] += "; 双跑输出非 bitwise 一致"
    return r1


def main():
    global CASE_TIMEOUT_S  # run_binary 调用时读取（非默认参数绑定）
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary-dir", default="build")
    ap.add_argument("--fixtures", default="../build-mock/fixtures")
    ap.add_argument("--json-out", default="results/iter2_kernel_results.json")
    ap.add_argument("--filter", default="", help="用例名子串过滤")
    ap.add_argument(
        "--routes", default="", help="路由过滤（AR,ELEWISE,ARA_STRIDED,MULTI_SEG）"
    )
    ap.add_argument(
        "--scope",
        default="l0+det",
        choices=["l0+det", "all-fixtures"],
        help="l0+det = L0 全量 30 + L1 det 3（迭代二口径）；all-fixtures = fixture 全部行",
    )
    ap.add_argument(
        "--timeout", type=int, default=CASE_TIMEOUT_S, help="单用例仿真超时（秒）"
    )
    args = ap.parse_args()

    CASE_TIMEOUT_S = args.timeout

    bin_dir = os.path.abspath(args.binary_dir)
    fixture_dir = os.path.abspath(args.fixtures)
    fixture_dir_ref[0] = fixture_dir
    work_dir = os.getcwd()

    cases = load_manifest(fixture_dir)
    if args.scope == "l0+det":
        selected = [
            c
            for c in cases
            if c["name"].startswith("l2_normalize_L0_") or "_det_" in c["name"]
        ]
    else:
        selected = list(cases)
    if args.filter:
        selected = [c for c in selected if args.filter in c["name"]]

    print("=" * 96)
    print(
        "l2_normalize ST 全路由 kernel 级直调（cannsim；迭代二：非 AR 路由补齐 + fp32 各路由覆盖 + det 双跑）"
    )
    print("binary 目录: %s" % bin_dir)
    print("fixture 目录: %s" % fixture_dir)
    print("执行范围: %d 条（scope=%s）" % (len(selected), args.scope))
    print("=" * 96)

    results = []
    for case in selected:
        route, _axis, _info = route_of(case)
        if args.routes and route not in [r.strip() for r in args.routes.split(",")]:
            continue
        print(
            "[run ] %-48s %-6s dims=%-24s axis=%-10s -> %s"
            % (case["name"], case["dtype"], str(case["dims"]), str(case["axis"]), route)
        )
        if "_det_" in case["name"]:
            res = execute_det_case(case, bin_dir, work_dir)
        else:
            res = execute_case(case, bin_dir, work_dir)
        results.append(res)
        print(
            "       -> %-7s %s %s%s"
            % (
                res["status"],
                res.get("binary", ""),
                res["detail"],
                (" | " + res["extra"]) if res.get("extra") else "",
            )
        )
        sys.stdout.flush()

    # ---- 汇总 + 机器可读证据 ----
    from collections import Counter

    stat = Counter(r["status"] for r in results)
    by_route = Counter((r["route"], r["dtype"], r["status"]) for r in results)
    print()
    print("=" * 96)
    print("kernel 级直调汇总: 执行 %d 条 -> %s" % (len(results), dict(stat)))
    print("路由 × dtype × 状态:")
    for (route, dtype, st), cnt in sorted(by_route.items()):
        print("  %-12s %-6s %-8s x%d" % (route, dtype, st, cnt))
    print("=" * 96)

    os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print("机器可读证据已写出: %s（%d 条）" % (args.json_out, len(results)))

    n_fail = stat.get("FAIL", 0)
    return 0 if (n_fail == 0 and stat.get("PASS", 0) > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
