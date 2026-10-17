#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# =============================================================================
# 备跑：本环境无 NPU，上板后执行
#
# softmax_grad_ext ara 场景性能采集编排与分析（ara_full_load / ara_recompute
# 两条路由的代表性 shape/dtype，用例表见 ../st/arch35/ttk_kernel_softmax_grad_ext_perf.csv）。
#
# 采集口径：对齐 ops-profiling skill 的 msprof 标准采集模式——
#   1) 正式采集前 warm-up N 次（默认 3，规避 DVFS）；
#   2) 每轮按序采集 7 组 aic-metrics：
#      PipeUtilization / ArithmeticUtilization / Memory / MemoryL0 /
#      MemoryUB / L2Cache / ResourceConflictRatio；
#      命令行：msprof --output=<dir> --ai-core=on --aic-metrics=<M>
#              --task-time=on --ascendcl=on -- <app>
#   3) 每轮追加 1 组 sample-based（逐核负载分析用，aicore.db 保留在
#      PROF_Sample 下，可供 ops-profiling 的 msprof_perf_summary.py 深度分析）；
#   4) 多轮采集（默认 5 轮），每轮一个 PROF_GROUP_<ts> 目录；
#   5) 统计 Task Duration 的中位数与离散度（P90 / CV / 极差）；
#   6) 瓶颈维度分解：计算（Vector）/ 搬入（MTE2，GM→UB）/ 搬出（MTE3，
#      UB→GM）/ 标量（Scalar）各自耗时与占比；
#   7) 主 Bound 判定按 ops-profiling 优先级表：MTE2 > CUBE > VEC > FIXP >
#      MTE3 > SCALAR（单指标 >80% 成立；MTE2/CUBE 另有「占比最大且 >70%」分支）。
#
# 子命令：
#   cases    列出用例表中的采集用例（含合轴 (A1,R,A0) 与预期路由推导，无需 NPU）
#   collect  多轮 msprof 采集（需要 NPU + msprof；备跑入口）
#   analyze  解析采集产物：中位数/离散度 + 瓶颈维度分解 + Bound 判定
#   all      collect + analyze
#
# 用法示例（推荐经 run_perf_ara.sh 入口执行，见 README.md）：
#   python3 perf_ara.py cases
#   python3 perf_ara.py collect --runner 'ttk-run --csv {csv} --case {case}' \
#           --rounds 5 --warmup 3
#   python3 perf_ara.py analyze
# =============================================================================
"""备跑：本环境无 NPU，上板后执行。softmax_grad_ext ara 性能采集编排与分析。"""

import argparse
import ast
import csv
import fnmatch
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = (
    SCRIPT_DIR.parent / "st" / "arch35" / "ttk_kernel_softmax_grad_ext_perf.csv"
)
DEFAULT_OUTPUT = SCRIPT_DIR / "output"

# msprof 采集口径（ops-profiling skill 标准模式）：7 组 aic-metrics + 1 组 sample-based
AIC_METRICS = [
    "PipeUtilization",
    "ArithmeticUtilization",
    "Memory",
    "MemoryL0",
    "MemoryUB",
    "L2Cache",
    "ResourceConflictRatio",
]
QUICK_METRICS = ["PipeUtilization"]

# ext 侧 A5 分界（tiling 实现：3 输入 in-queue UB 计量）：
#   float32：full_load R<=119 / recompute R>=120
#   float16、bfloat16：full_load R<=95 / recompute R>=96
ROUTE_BOUNDARY = {"float32": 119, "float16": 95, "bfloat16": 95}
TILING_KEYS = {"ara_full_load": 10000, "ara_recompute": 20000}

# ---------------------------------------------------------------------------
# 用例表解析（ttk csv：元组字段与 attributes 字段均带双引号，
# 与既有 ttk_kernel_softmax_grad_ext_st.csv 逐字对齐，故用正则而非严格 csv 解析）
# ---------------------------------------------------------------------------
QUOTED_FIELD_RE = re.compile(r'"([^"]*)"')
# 带引号字段顺序（13 个）：
#   dtypes, in_ori_shapes, out_ori_shapes, in_ori_fmt, out_ori_fmt,
#   attributes, in_shapes, out_dtypes, out_shapes, in_fmt, out_fmt, ranges, tolerances
QUOTED_FIELD_ORDER = [
    "dtypes",
    "in_ori_shapes",
    "out_ori_shapes",
    "in_ori_fmt",
    "out_ori_fmt",
    "attributes",
    "in_shapes",
    "out_dtypes",
    "out_shapes",
    "in_fmt",
    "out_fmt",
    "ranges",
    "tolerances",
]


def parse_perf_csv(csv_path):
    """解析 perf 用例表，返回用例列表（含合轴与预期路由推导）。"""
    cases = []
    for raw in Path(csv_path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or not line.startswith("Perf_"):
            continue  # 跳过表头与空行
        name = line.split(",", 1)[0].strip()
        quoted = QUOTED_FIELD_RE.findall(line)
        if len(quoted) < 13:
            raise ValueError(
                "用例 [%s] 引号字段数不足（%d < 13），请检查 csv 格式"
                % (name, len(quoted))
            )
        fields = dict(zip(QUOTED_FIELD_ORDER, quoted))
        dtypes = ast.literal_eval(fields["dtypes"])
        shapes = ast.literal_eval(fields["in_ori_shapes"])
        attrs = ast.literal_eval(fields["attributes"])

        grad_shape = [int(d) for d in shapes[0]]
        x2_shape = [int(d) for d in shapes[2]] if len(shapes) > 2 else []
        ndim = len(grad_shape)
        axes = int(attrs.get("axes", -1))
        if axes < 0:
            axes_n = axes + ndim
        else:
            axes_n = axes
        if not 0 <= axes_n < ndim:
            raise ValueError("用例 [%s] axes=%d 越界（ndim=%d）" % (name, axes, ndim))

        # 合轴 (a1, r, a0)——与 kernel GetShapeAttrsInfo 语义一致
        r = grad_shape[axes_n]
        a1 = 1
        for d in grad_shape[:axes_n]:
            a1 *= d
        a0 = 1
        for d in grad_shape[axes_n + 1 :]:
            a0 *= d
        # r==1 退化：a0 吸收 a1（路由 ara 模板）
        if r == 1:
            a0 = a1 * a0
            a1 = 1

        dtype = str(dtypes[0])
        if dtype not in ROUTE_BOUNDARY:
            raise ValueError(
                "用例 [%s] dtype=%s 不在支持列表 %s"
                % (name, dtype, sorted(ROUTE_BOUNDARY))
            )
        bound = ROUTE_BOUNDARY[dtype]
        route = "ara_full_load" if r <= bound else "ara_recompute"

        cases.append(
            {
                "case": name,
                "dtype": dtype,
                "shape": grad_shape,
                "axes": axes,
                "x2_form": "scalar" if x2_shape == [1] else "same_shape",
                "a1": a1,
                "r": r,
                "a0": a0,
                "route": route,
                "tiling_key": TILING_KEYS[route],
            }
        )
    return cases


def select_cases(cases, patterns):
    """按逗号分隔的 glob 模式筛选用例；空模式 = 全选。"""
    if not patterns:
        return list(cases)
    pats = [p.strip() for p in patterns.split(",") if p.strip()]
    picked = [c for c in cases if any(fnmatch.fnmatch(c["case"], p) for p in pats)]
    if not picked:
        sys.exit(
            "[perf_ara] --cases=%s 未匹配到任何用例。可选用例：\n  %s"
            % (patterns, "\n  ".join(c["case"] for c in cases))
        )
    return picked


# ---------------------------------------------------------------------------
# 统计工具
# ---------------------------------------------------------------------------
def percentile(vals, q):
    s = sorted(vals)
    if not s:
        return None
    if len(s) == 1:
        return s[0]
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def stats_of(vals):
    """多轮统计：中位数 + 离散度（P90 / CV / 极差）。"""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    med = statistics.median(vals)
    mean = sum(vals) / len(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "rounds": len(vals),
        "median": round(med, 4),
        "mean": round(mean, 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "p90": round(percentile(vals, 0.9), 4),
        "cv_pct": round(std / mean * 100.0, 3) if mean else None,
        "spread_pct": round((max(vals) - min(vals)) / med * 100.0, 3) if med else None,
        "values": [round(v, 4) for v in vals],
    }


def to_percent(v):
    """ratio 归一化为百分数：<=1 视为小数（0.62 -> 62），>1 视为已是百分数。"""
    if v is None:
        return None
    return round(v * 100.0, 3) if v <= 1.0 else round(v, 3)


# ---------------------------------------------------------------------------
# op_summary 解析（列名做候选匹配，容忍表头差异）
# ---------------------------------------------------------------------------
OP_NAME_COLS = ["Op Name", "Name", "Kernel Name", "OP Name", "Opname", "Op Type"]
DURATION_COLS = ["Task Duration(us)", "Task Duration", "Duration(us)"]

# 逻辑名 -> (ratio 候选列, time 候选列)；本算子 AIV-only，正常取 aiv_* / aic_* 列
PIPE_FIELDS = {
    "vec": (["aiv_vec_ratio"], ["aiv_vec_time(us)", "aiv_vec_time"]),
    "mte2": (["aiv_mte2_ratio"], ["aiv_mte2_time(us)", "aiv_mte2_time"]),
    "mte3": (["aiv_mte3_ratio"], ["aiv_mte3_time(us)", "aiv_mte3_time"]),
    "scalar": (["aiv_scalar_ratio"], ["aiv_scalar_time(us)", "aiv_scalar_time"]),
    "cube": (["aic_cube_ratio"], ["aic_cube_time(us)", "aic_cube_time"]),
    "fixp": (
        ["aic_fixpipe_ratio", "aic_fixp_ratio"],
        ["aic_fixpipe_time(us)", "aic_fixpipe_time"],
    ),
    "mte1": (["aic_mte1_ratio"], ["aic_mte1_time(us)", "aic_mte1_time"]),
    "scalarldst": (
        ["aiv_scalarldst_ratio", "aiv_scalar_ldst_ratio", "ai_scalarldst_ratio"],
        ["aiv_scalarldst_time(us)", "aiv_scalarldst_time"],
    ),
}
MEMORY_FIELDS = {
    "gm_to_ub_bw_gbs": ["aiv_gm_to_ub_bw(GB/s)", "aiv_gm_to_ub_bw"],
    "ub_to_gm_bw_gbs": ["aiv_ub_to_gm_bw(GB/s)", "aiv_ub_to_gm_bw"],
    "gm_to_ub_kb": ["GM_to_UB_datas(KB)"],
    "ub_to_gm_kb": ["UB_to_GM_datas(KB)"],
    "read_main_kb": ["read_main_memory_datas(KB)"],
    "write_main_kb": ["write_main_memory_datas(KB)"],
}
CONFLICT_FIELDS = {
    "vec_total_cflt_pct": ["aiv_vec_total_cflt_ratio"],
    "vec_bankgroup_cflt_pct": ["aiv_vec_bankgroup_cflt_ratio"],
    "vec_bank_cflt_pct": ["aiv_vec_bank_cflt_ratio"],
}


def pick_col(header, candidates):
    hmap = {}
    for h in header:
        hmap.setdefault(h.strip(), h)
    for c in candidates:
        if c in hmap:
            return hmap[c]
    for h in header:
        hl = h.strip().lower()
        for c in candidates:
            if c.lower() in hl:
                return h
    return None


def parse_num(s):
    if s is None:
        return None
    s = str(s).strip()
    if not s or s in ("-", "N/A", "n/a", "NA", "None"):
        return None
    if s.endswith("%"):
        s = s[:-1]
    try:
        return float(s)
    except ValueError:
        return None


def read_op_summary(path):
    """读单个 op_summary csv，返回 (header, rows[dict])。"""
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return [], []
        rows = []
        for rec in reader:
            if not rec:
                continue
            rows.append(dict(zip(header, rec)))
        return header, rows


def group_metric_rows(group_dir, metric):
    """收集一个 PROF_GROUP 下指定 metric 的全部 op_summary 行。"""
    mdir = group_dir / ("PROF_%s" % metric)
    if not mdir.is_dir():
        return [], []
    header = []
    rows = []
    for f in sorted(mdir.rglob("op_summary_*.csv")):
        h, rs = read_op_summary(f)
        if h:
            header = header or h
            rows.extend(rs)
    return header, rows


def filter_by_op(header, rows, op_filter):
    """按算子名过滤行；无名字列时保留全部并提示。"""
    if not rows:
        return []
    name_col = pick_col(header, OP_NAME_COLS)
    if name_col is None:
        return list(rows)
    key = op_filter.lower()
    return [r for r in rows if key in str(r.get(name_col, "")).lower()]


def extract_field(header, rows, col_candidates):
    col = pick_col(header, col_candidates)
    if col is None:
        return []
    return [parse_num(r.get(col)) for r in rows]


# ---------------------------------------------------------------------------
# 主 Bound 判定（ops-profiling skill 优先级表，自上而下首条成立）
# ---------------------------------------------------------------------------
def classify_bound(pct):
    """pct: {pipe 小写名: 百分比中位数}，键为 vec/mte2/mte3/scalar/cube/fixp/mte1/scalarldst。"""
    order = ["mte2", "cube", "vec", "fixp", "mte3", "scalar", "scalarldst"]
    v = {k: float(pct.get(k) or 0.0) for k in order}
    mx = max(v.values())
    is_max = lambda k: v[k] == mx  # noqa: E731
    if v["mte2"] > 80.0 or (is_max("mte2") and v["mte2"] > 70.0):
        return "MTE2 BOUND"
    if v["cube"] > 80.0 or (is_max("cube") and v["cube"] > 70.0):
        return "CUBE BOUND"
    if v["vec"] > 80.0:
        return "VEC BOUND"
    if v["fixp"] > 80.0:
        return "FIXP BOUND"
    if v["mte3"] > 80.0:
        return "MTE3 BOUND"
    if v["scalar"] > 80.0 or v["scalarldst"] > 80.0:
        return "SCALAR BOUND"
    return "无 bound"


# ---------------------------------------------------------------------------
# 子命令：cases
# ---------------------------------------------------------------------------
def cmd_cases(args):
    cases = parse_perf_csv(args.csv)
    if not cases:
        sys.exit("[perf_ara] 用例表为空：%s" % args.csv)
    print("用例表: %s（共 %d 条）" % (args.csv, len(cases)))
    fmt = "%-46s %-16s %-6s %-10s %-24s %-5s %-11s %s"
    print(fmt % ("case", "route", "key", "dtype", "shape", "axes", "x2", "(a1,r,a0)"))
    warn = []
    for c in cases:
        print(
            fmt
            % (
                c["case"],
                c["route"],
                c["tiling_key"],
                c["dtype"],
                "x".join(str(d) for d in c["shape"]),
                c["axes"],
                c["x2_form"],
                "(%d,%d,%d)" % (c["a1"], c["r"], c["a0"]),
            )
        )
        if c["a0"] == 1 and c["r"] != 1:
            warn.append(
                "用例 [%s] 合轴 a0==1 且 r!=1 —— 不会路由 ara 模板（axes 指向需检查）"
                % c["case"]
            )
    bound_note = {
        "float32": "R<=119 full_load / R>=120 recompute",
        "float16": "R<=95 full_load / R>=96 recompute",
        "bfloat16": "R<=95 full_load / R>=96 recompute",
    }
    print(
        "\next 分界（A5，3 输入 in-queue UB 计量）：%s" % "；".join(bound_note.values())
    )
    if warn:
        print("\n[警告]")
        for w in warn:
            print("  " + w)
        sys.exit(1)


# ---------------------------------------------------------------------------
# 子命令：collect
# ---------------------------------------------------------------------------
def build_runner_cmd(template, case, csv_path):
    subs = {
        "case": case["case"],
        "csv": str(csv_path),
        "shape": ",".join(str(d) for d in case["shape"]),
        "axes": str(case["axes"]),
        "dtype": case["dtype"],
        "x2": case["x2_form"],
        "route": case["route"],
    }
    for k, v in subs.items():
        template = template.replace("{%s}" % k, v)
    return shlex.split(template)


def run_msprof(metric_dir, metric, app_cmd, env, timeout, sample=False):
    """单组 msprof 采集（口径对齐 ops-profiling skill 标准模式）。"""
    metric_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "msprof",
        "--output=%s" % metric_dir,
        "--ai-core=on",
        "--aic-metrics=%s" % metric,
        "--task-time=on",
        "--ascendcl=on",
    ]
    if sample:
        cmd += ["--aic-mode=sample-based", "--aic-freq=100"]
    cmd += app_cmd
    log = metric_dir / "msprof.log"
    with open(log, "w") as f:
        try:
            proc = subprocess.run(
                cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            f.write(
                "\n[perf_ara] msprof 超时（%ss）：cmd=%s\n" % (timeout, " ".join(cmd))
            )
            return False
        except OSError as e:
            f.write("\n[perf_ara] msprof 启动失败：%s\n" % e)
            return False


def cmd_collect(args, cases):
    if shutil.which("msprof") is None:
        sys.exit(
            "[perf_ara][备跑] 未找到 msprof，请先 source CANN 环境（set_env.sh / setenv.bash）"
        )
    csv_path = Path(args.csv).resolve()
    out_root = Path(args.output).resolve()
    selected = select_cases(cases, args.cases)
    metrics = QUICK_METRICS if args.quick else AIC_METRICS

    env = dict(os.environ)
    if args.device is not None:
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(args.device)

    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "note": "备跑：本环境无 NPU，上板后执行",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "csv": str(csv_path),
        "runner_template": args.runner,
        "rounds": args.rounds,
        "warmup": args.warmup,
        "quick": args.quick,
        "device": args.device,
        "metrics": metrics,
        "cases": [],
    }

    failed = []
    print("=== collect（备跑：上板执行）===")
    print("用例数   : %d" % len(selected))
    print("轮数     : %d（quick=%s）" % (args.rounds, args.quick))
    print("warm-up  : %d" % args.warmup)
    print("runner   : %s" % args.runner)
    print("输出目录 : %s" % out_root)

    for idx, case in enumerate(selected, 1):
        cname = case["case"]
        case_dir = out_root / cname
        if case_dir.exists():
            sys.exit(
                "[perf_ara] 用例目录已存在：%s\n请更换 --output 或先清理，避免混轮。"
                % case_dir
            )
        app_cmd = build_runner_cmd(args.runner, case, csv_path)
        print(
            "\n[%d/%d] %s（%s, key=%d, (a1,r,a0)=(%d,%d,%d), x2=%s）"
            % (
                idx,
                len(selected),
                cname,
                case["route"],
                case["tiling_key"],
                case["a1"],
                case["r"],
                case["a0"],
                case["x2_form"],
            )
        )

        # warm-up（不采集，规避 DVFS）；失败视为 runner/用例问题，跳过该用例
        warmup_ok = True
        for i in range(args.warmup):
            try:
                proc = subprocess.run(
                    app_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    env=env,
                    timeout=args.timeout,
                )
                if proc.returncode != 0:
                    sys.stderr.write(
                        "  [warm-up %d/%d 失败 rc=%d] %s\n"
                        % (
                            i + 1,
                            args.warmup,
                            proc.returncode,
                            proc.stderr.decode(errors="replace")[-500:],
                        )
                    )
                    warmup_ok = False
                    break
            except subprocess.TimeoutExpired:
                sys.stderr.write(
                    "  [warm-up %d/%d 超时（%ss）]\n"
                    % (i + 1, args.warmup, args.timeout)
                )
                warmup_ok = False
                break
        if not warmup_ok:
            failed.append(cname)
            print("  -> 跳过该用例（warm-up 失败；runner 接线或用例本身异常）")
            if not args.keep_going:
                sys.exit("[perf_ara] warm-up 失败中止（--keep-going 可跳过继续）")
            continue

        rounds_meta = []
        for rd in range(1, args.rounds + 1):
            ts = time.strftime("%Y%m%d_%H%M%S")
            group = case_dir / ("round_%03d" % rd) / ("PROF_GROUP_%s" % ts)
            rmeta = {"round": rd, "group": str(group), "metrics": {}}
            print("  round %d/%d -> %s" % (rd, args.rounds, group.name))
            for m in metrics:
                ok = run_msprof(group / ("PROF_%s" % m), m, app_cmd, env, args.timeout)
                rmeta["metrics"][m] = "ok" if ok else "FAILED"
                if not ok:
                    print(
                        "    [WARN] aic-metrics=%s 采集失败（详见该目录 msprof.log）"
                        % m
                    )
            if not args.quick:
                ok = run_msprof(
                    group / "PROF_Sample",
                    "PipeUtilization",
                    app_cmd,
                    env,
                    args.timeout,
                    sample=True,
                )
                rmeta["metrics"]["Sample"] = "ok" if ok else "FAILED"
                if not ok:
                    print("    [WARN] sample-based 采集失败，逐核分析数据缺失")
            rounds_meta.append(rmeta)

        entry = dict(case)
        entry["rounds"] = rounds_meta
        entry["runner_cmd"] = app_cmd
        manifest["cases"].append(entry)
        with open(case_dir / "collection_manifest.json", "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)

    with open(out_root / "collection_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\n=== collect 完成 ===")
    if failed:
        print("失败用例（未采集）: %s" % ", ".join(failed))
    print("下一步: python3 perf_ara.py analyze --output %s" % out_root)
    return 0 if not failed else 2


# ---------------------------------------------------------------------------
# 子命令：analyze
# ---------------------------------------------------------------------------
def analyze_case(case_dir, case_info, op_filter):
    """分析单用例的全部轮次，返回结构化结果。"""
    group_dirs = sorted(p for p in case_dir.glob("round_*/PROF_GROUP_*") if p.is_dir())
    result = {
        "case": case_info.get("case", case_dir.name),
        "route": case_info.get("route", "unknown"),
        "tiling_key": case_info.get("tiling_key"),
        "params": case_info,
        "rounds_found": len(group_dirs),
        "warnings": [],
    }
    if not group_dirs:
        result["warnings"].append("未发现 round_*/PROF_GROUP_* 采集数据")
        return result

    per_round = {"duration_us": []}
    for key in PIPE_FIELDS:
        per_round["%s_ratio" % key] = []
        per_round["%s_time" % key] = []
    for key in MEMORY_FIELDS:
        per_round["mem_%s" % key] = []
    for key in CONFLICT_FIELDS:
        per_round["cflt_%s" % key] = []
    per_round["launches"] = []

    for gdir in group_dirs:
        # Task Duration：优先 PipeUtilization，缺失时依次回退其它 metric 组
        dur_rows, dur_hdr = [], []
        for m in AIC_METRICS:
            h, rows = group_metric_rows(gdir, m)
            rows = filter_by_op(h, rows, op_filter)
            if rows:
                dur_hdr, dur_rows = h, rows
                break
        if not dur_rows:
            result["warnings"].append(
                "%s 无匹配算子行（op_filter=%s）" % (gdir.name, op_filter)
            )
        dcol = pick_col(dur_hdr, DURATION_COLS) if dur_hdr else None
        if dcol is not None:
            dvals = [parse_num(r.get(dcol)) for r in dur_rows]
            dvals = [d for d in dvals if d is not None]
            if dvals:
                per_round["duration_us"].append(statistics.median(dvals))
                per_round["launches"].append(len(dvals))

        # 各 pipe 维度（PipeUtilization）
        h, rows = group_metric_rows(gdir, "PipeUtilization")
        rows = filter_by_op(h, rows, op_filter)
        if rows:
            for key, (ratio_cols, time_cols) in PIPE_FIELDS.items():
                for col_candidates, bucket in (
                    (ratio_cols, "%s_ratio" % key),
                    (time_cols, "%s_time" % key),
                ):
                    vals = extract_field(h, rows, col_candidates)
                    vals = [v for v in vals if v is not None]
                    if vals:
                        per_round[bucket].append(statistics.median(vals))

        # 带宽 / 搬运量（Memory）
        h, rows = group_metric_rows(gdir, "Memory")
        rows = filter_by_op(h, rows, op_filter)
        if rows:
            for key, cols in MEMORY_FIELDS.items():
                vals = extract_field(h, rows, cols)
                vals = [v for v in vals if v is not None]
                if vals:
                    per_round["mem_%s" % key].append(statistics.median(vals))

        # bank conflict（ResourceConflictRatio）
        h, rows = group_metric_rows(gdir, "ResourceConflictRatio")
        rows = filter_by_op(h, rows, op_filter)
        if rows:
            for key, cols in CONFLICT_FIELDS.items():
                vals = extract_field(h, rows, cols)
                vals = [v for v in vals if v is not None]
                if vals:
                    per_round["cflt_%s" % key].append(statistics.median(vals))

    # 跨轮统计
    result["task_duration"] = stats_of(per_round["duration_us"])
    if result["task_duration"] is None:
        result["warnings"].append(
            "未提取到 Task Duration（检查 op_summary 列名 / op_filter）"
        )

    pipes = {}
    pct_for_bound = {}
    for key, (ratio_cols, time_cols) in PIPE_FIELDS.items():
        ratio_stats = stats_of([to_percent(v) for v in per_round["%s_ratio" % key]])
        time_stats = stats_of(per_round["%s_time" % key])
        pipes[key] = {"ratio_pct": ratio_stats, "time_us": time_stats}
        if ratio_stats is not None:
            pct_for_bound[key] = ratio_stats["median"]
    result["pipes"] = pipes
    result["bound"] = (
        classify_bound(pct_for_bound) if pct_for_bound else "未知（无 ratio 数据）"
    )

    # 任务要求的瓶颈维度分解：计算 / 搬入 / 搬出 / 标量
    result["breakdown"] = {
        "compute": pipes.get("vec"),
        "copy_in": pipes.get("mte2"),
        "copy_out": pipes.get("mte3"),
        "scalar": pipes.get("scalar"),
    }

    result["memory"] = {k: stats_of(per_round["mem_%s" % k]) for k in MEMORY_FIELDS}
    result["conflict"] = {
        k: stats_of(per_round["cflt_%s" % k]) for k in CONFLICT_FIELDS
    }
    launches = [n for n in per_round["launches"] if n]
    result["launches_per_round"] = launches

    if result["rounds_found"] < 3:
        result["warnings"].append(
            "轮数 %d < 3，中位数/离散度统计意义有限" % result["rounds_found"]
        )
    return result


def fmt_v(x, unit=""):
    if x is None:
        return "n/a"
    return "%s%s" % (x, unit)


def render_report(results, meta, out_root):
    """渲染 markdown 报告。"""
    lines = []
    ap = lines.append
    ap("# softmax_grad_ext ara 场景性能采集报告（备跑）")
    ap("")
    ap("> **备跑：本环境无 NPU，上板后执行**；本报告由上板采集数据生成。")
    ap("")
    ap("- 生成时间：%s" % time.strftime("%Y-%m-%d %H:%M:%S"))
    ap("- 输出目录：`%s`" % out_root)
    ap("- 采集参数：%s" % json.dumps(meta, ensure_ascii=False))
    ap(
        "- 采集口径：ops-profiling msprof 标准模式（7 组 aic-metrics + sample-based，warm-up 预热）"
    )
    ap(
        "- 瓶颈维度：计算=Vector（aiv_vec）/ 搬入=MTE2（GM→UB）/ 搬出=MTE3（UB→GM）/ 标量=Scalar"
    )
    ap("")
    ap("## 1. 汇总")
    ap("")
    ap(
        "| 用例 | 路由 | key | dtype | (a1,r,a0) | x2 | 轮数 | 中位数(us) | CV(%) | 极差/中位数(%) | 主导维度 | Bound 判定 |"
    )
    ap("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        d = r.get("task_duration")
        dom = "n/a"
        bd = dict(
            (k, v["ratio_pct"]["median"])
            for k, v in r.get("pipes", {}).items()
            if v.get("ratio_pct")
        )
        if bd:
            dom = max(bd, key=bd.get)
        p = r.get("params", {})
        ap(
            "| %s | %s | %s | %s | (%s,%s,%s) | %s | %s | %s | %s | %s | %s | %s |"
            % (
                r["case"],
                r.get("route") or "?",
                r.get("tiling_key") or "?",
                p.get("dtype", "?"),
                p.get("a1", "?"),
                p.get("r", "?"),
                p.get("a0", "?"),
                p.get("x2_form", "?"),
                r.get("rounds_found", 0),
                fmt_v(d and d["median"]),
                fmt_v(d and d["cv_pct"]),
                fmt_v(d and d["spread_pct"]),
                dom,
                r.get("bound", "?"),
            )
        )
    ap("")
    ap("## 2. 分用例详情")
    for r in results:
        ap("")
        ap("### %s" % r["case"])
        p = r.get("params", {})
        ap("")
        ap(
            "- 路由：`%s`（tilingKey=%s）；dtype=%s；shape=%s；axes=%s；x2=%s；合轴 (a1,r,a0)=(%s,%s,%s)"
            % (
                r.get("route") or "?",
                r.get("tiling_key") or "?",
                p.get("dtype", "?"),
                p.get("shape", "?"),
                p.get("axes", "?"),
                p.get("x2_form", "?"),
                p.get("a1", "?"),
                p.get("r", "?"),
                p.get("a0", "?"),
            )
        )
        ap("- 采集轮数：%d" % r.get("rounds_found", 0))
        d = r.get("task_duration")
        if d:
            ap("- Task Duration（us）：逐轮 %s" % d["values"])
            ap("")
            ap("  | 中位数 | 均值 | min | max | P90 | CV(%) | 极差/中位数(%) |")
            ap("  |---|---|---|---|---|---|---|")
            ap(
                "  | %s | %s | %s | %s | %s | %s | %s |"
                % (
                    d["median"],
                    d["mean"],
                    d["min"],
                    d["max"],
                    d["p90"],
                    fmt_v(d["cv_pct"]),
                    fmt_v(d["spread_pct"]),
                )
            )
        ap("")
        ap("  瓶颈维度分解（跨轮中位数；占比为各流水 busy 占 case 总时长百分比）：")
        ap("")
        ap("  | 维度 | 流水 | 耗时中位数(us) | 占比中位数(%) | 占比范围(%) |")
        ap("  |---|---|---|---|---|")
        dim_map = [
            ("计算", "compute", "Vector(aiv_vec)"),
            ("搬入", "copy_in", "MTE2 GM→UB(aiv_mte2)"),
            ("搬出", "copy_out", "MTE3 UB→GM(aiv_mte3)"),
            ("标量", "scalar", "Scalar(aiv_scalar)"),
        ]
        for label, key, pipe in dim_map:
            st = r.get("breakdown", {}).get(key)
            if st is None:
                ap("  | %s | %s | n/a | n/a | n/a |" % (label, pipe))
                continue
            rt, tt = st.get("ratio_pct"), st.get("time_us")
            rng = ("%s~%s" % (rt["min"], rt["max"])) if rt else "n/a"
            ap(
                "  | %s | %s | %s | %s | %s |"
                % (
                    label,
                    pipe,
                    fmt_v(tt and tt["median"]),
                    fmt_v(rt and rt["median"]),
                    rng,
                )
            )
        ref_map = [
            ("参考", "cube", "Cube(aic_cube)"),
            ("参考", "fixp", "FixPipe(aic_fixpipe)"),
            ("参考", "mte1", "MTE1 L1→L0(aic_mte1)"),
            ("参考", "scalarldst", "ScalarLdst"),
        ]
        for label, key, pipe in ref_map:
            st = r.get("pipes", {}).get(key)
            rt, tt = (st or {}).get("ratio_pct"), (st or {}).get("time_us")
            if rt is None and tt is None:
                continue
            rng = ("%s~%s" % (rt["min"], rt["max"])) if rt else "n/a"
            ap(
                "  | %s | %s | %s | %s | %s |"
                % (
                    label,
                    pipe,
                    fmt_v(tt and tt["median"]),
                    fmt_v(rt and rt["median"]),
                    rng,
                )
            )
        ap("")
        ap(
            "  - Bound 判定：**%s**（优先级 MTE2 > CUBE > VEC > FIXP > MTE3 > SCALAR；"
            ">80%% 单独成立，MTE2/CUBE 另有「最大且 >70%%」分支）" % r.get("bound", "?")
        )
        mem = r.get("memory") or {}
        mem_items = [(k, v) for k, v in mem.items() if v]
        if mem_items:
            ap("  - 带宽/搬运量（中位数）：")
            for k, v in mem_items:
                ap(
                    "    - %s = %s（min %s / max %s）"
                    % (k, v["median"], v["min"], v["max"])
                )
        cflt = r.get("conflict") or {}
        cflt_items = [(k, v) for k, v in cflt.items() if v]
        if cflt_items:
            ap("  - 资源冲突（中位数，%）：")
            for k, v in cflt_items:
                ap(
                    "    - %s = %s（min %s / max %s）"
                    % (k, v["median"], v["min"], v["max"])
                )
        for w in r.get("warnings", []):
            ap("  - [警告] %s" % w)
    ap("")
    ap("## 3. 判定参考（repo-test-develop 关注指标）")
    ap("")
    ap("- Task Duration 实际 vs 理论差距 <20% 为达标参考")
    ap(
        "- 核间负载均衡：各核耗时差异 <10%（可对 PROF_Sample 的 aicore.db 用 ops-profiling "
        "msprof_perf_summary.py 做逐核分析）"
    )
    ap("- bank conflict 占比 <5%、头开销占比 <10%")
    ap("")
    return "\n".join(lines) + "\n"


def cmd_analyze(args, cases):
    out_root = Path(args.output).resolve()
    if not out_root.is_dir():
        sys.exit(
            "[perf_ara] 输出目录不存在：%s（请先 collect 或指定正确 --output）"
            % out_root
        )
    case_map = {c["case"]: c for c in cases}

    case_dirs = []
    manifest_path = out_root / "collection_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for entry in manifest.get("cases", []):
            cdir = out_root / entry["case"]
            if cdir.is_dir():
                case_dirs.append((cdir, case_map.get(entry["case"], entry)))
    else:
        for cdir in sorted(out_root.iterdir()):
            if cdir.is_dir() and list(cdir.glob("round_*/PROF_GROUP_*")):
                case_dirs.append((cdir, case_map.get(cdir.name, {"case": cdir.name})))

    if not case_dirs:
        sys.exit("[perf_ara] 输出目录下未发现任何采集数据（%s）" % out_root)

    results = []
    for cdir, info in case_dirs:
        print("分析 %s ..." % cdir.name)
        results.append(analyze_case(cdir, info, args.op_filter))

    meta = {}
    if manifest_path.exists():
        meta = {
            k: manifest.get(k)
            for k in (
                "rounds",
                "warmup",
                "quick",
                "device",
                "runner_template",
                "csv",
                "generated_at",
            )
        }
    report = render_report(results, meta, out_root)
    report_path = out_root / "perf_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    result_path = out_root / "perf_result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "note": "备跑：本环境无 NPU，上板后执行",
                "meta": meta,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n=== 汇总 ===")
    print(
        "%-46s %-15s %10s %8s %8s  %s"
        % ("case", "route", "median(us)", "CV(%)", "spread(%)", "bound")
    )
    for r in results:
        d = r.get("task_duration")
        print(
            "%-46s %-15s %10s %8s %8s  %s"
            % (
                r["case"],
                r.get("route", "?"),
                fmt_v(d and d["median"]),
                fmt_v(d and d["cv_pct"]),
                fmt_v(d and d["spread_pct"]),
                r.get("bound", "?"),
            )
        )
    print("\n报告: %s\nJSON : %s" % (report_path, result_path))
    return 0


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="softmax_grad_ext ara 性能采集（备跑：本环境无 NPU，上板后执行）。"
        "子命令：cases / collect / analyze / all（--csv 在各子命令上指定）"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cases = sub.add_parser("cases", help="列出采集用例与预期路由（无需 NPU）")
    p_cases.add_argument("--csv", default=str(DEFAULT_CSV))

    def add_collect_args(p):
        p.add_argument(
            "--runner",
            required=True,
            help="单用例执行命令模板，占位符：{case} {csv} {shape} {axes} "
            "{dtype} {x2} {route}（如 'ttk-run --csv {csv} --case {case}'）",
        )
        p.add_argument("--rounds", type=int, default=5, help="采集轮数（默认 5）")
        p.add_argument(
            "--warmup", type=int, default=3, help="正式采集前预热次数（默认 3）"
        )
        p.add_argument(
            "--cases",
            default="",
            help="逗号分隔的用例名 glob（默认全部，如 'Perf_ara_recompute_*'）",
        )
        p.add_argument(
            "--device",
            type=int,
            default=None,
            help="NPU 卡号（设置 ASCEND_RT_VISIBLE_DEVICES）",
        )
        p.add_argument(
            "--timeout",
            type=int,
            default=600,
            help="单次 msprof/执行超时秒数（默认 600）",
        )
        p.add_argument(
            "--quick",
            action="store_true",
            help="快速模式：仅 1 组 PipeUtilization（正式采集前接线冒烟用）",
        )
        p.add_argument(
            "--keep-going",
            action="store_true",
            help="单用例 warm-up 失败后继续其余用例（默认中止）",
        )
        p.add_argument(
            "--output", default=str(DEFAULT_OUTPUT), help="输出目录（默认 %(default)s）"
        )
        p.add_argument("--csv", default=str(DEFAULT_CSV))

    p_collect = sub.add_parser("collect", help="多轮 msprof 采集（需 NPU + msprof）")
    add_collect_args(p_collect)

    p_analyze = sub.add_parser("analyze", help="解析采集产物并生成报告")
    p_analyze.add_argument(
        "--output", default=str(DEFAULT_OUTPUT), help="输出目录（默认 %(default)s）"
    )
    p_analyze.add_argument(
        "--op-filter",
        default="softmax_grad",
        help="op_summary 算子名过滤子串（默认 %(default)s）",
    )
    p_analyze.add_argument("--csv", default=str(DEFAULT_CSV))

    p_all = sub.add_parser("all", help="collect + analyze")
    add_collect_args(p_all)
    p_all.add_argument(
        "--op-filter",
        default="softmax_grad",
        help="op_summary 算子名过滤子串（默认 %(default)s）",
    )

    args = parser.parse_args()
    csv_arg = getattr(args, "csv", None)
    cases = parse_perf_csv(csv_arg) if csv_arg else []
    if not cases:
        sys.exit("[perf_ara] 用例表为空或不可解析：%s" % csv_arg)

    if args.cmd == "cases":
        cmd_cases(args)
        return 0
    if args.cmd == "collect":
        return cmd_collect(args, cases)
    if args.cmd == "analyze":
        return cmd_analyze(args, cases)
    if args.cmd == "all":
        rc = cmd_collect(args, cases)
        if rc != 0 and not getattr(args, "keep_going", False):
            return rc
        return cmd_analyze(args, cases)
    return 1


if __name__ == "__main__":
    sys.exit(main() or 0)
