#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""从 ATK 性能采集目录提取 cla_gate_backward 的 kernel_details.csv 耗时。

用法：
    python3 extract_profiling_time.py <profile_dir> [--case 17] [--loop 13] [--skip 5] [--csv-out out.csv]

输入目录结构（ATK atk_output/<json>_<时间>/profile）：
    <profile_dir>/
      npu_bench/<op_dir>/<case_id>/<device_dir>/ASCEND_PROFILER_OUTPUT/kernel_details.csv
      npu_kernel/<op_dir>/<case_id>/<device_dir>/ASCEND_PROFILER_OUTPUT/kernel_details.csv

计算规则：
  - npu_bench   ：以小算子拼接（sigmoid/mul/sum/...）为一个循环，每 loop（默认 13）条
                 指令为一组。循环起点取"每组的第一个 Sigmoid"（第 1、3、5... 个 Sigmoid），
                 组内前 skip（默认 5）条指令视为预热/前序耗时，不参与统计；
                 只对组内第 skip+1..loop 条指令的 Duration(us) 求和 = 一次循环耗时，
                 输出 n 个循环耗时的平均值。
  - npu_kernel  ：融合算子，每个指令为一次调用，输出所有指令 Duration(us) 的平均值。
"""

import argparse
import csv
import os
import sys


# 默认汇总 CSV 输出到脚本同目录（传 --csv-out '' 可关闭写文件）
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CSV_OUT = os.path.join(_SCRIPT_DIR, "profiling_summary_us.csv")


def _to_float(s):
    """解析 Duration 单元格（可能带空白/制表符）。"""
    if s is None:
        return None
    s = str(s).strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def find_case_csvs(root, arch):
    """在 <root>/<arch>/ 下找所有 <case_id>/**/ASCEND_PROFILER_OUTPUT/kernel_details.csv。

    返回 {case_id: [csv_path, ...]}（case_id 排序）。
    """
    arch_dir = os.path.join(root, arch)
    if not os.path.isdir(arch_dir):
        return {}
    result = {}
    # arch 下通常有一层算子目录，case_id 在算子目录下
    for op_entry in sorted(os.listdir(arch_dir)):
        op_path = os.path.join(arch_dir, op_entry)
        if not os.path.isdir(op_path):
            continue
        for case_entry in sorted(os.listdir(op_path)):
            case_path = os.path.join(op_path, case_entry)
            if not os.path.isdir(case_path):
                continue
            csvs = []
            for dirpath, _dirnames, filenames in os.walk(case_path):
                if os.path.basename(dirpath) != "ASCEND_PROFILER_OUTPUT":
                    continue
                if "kernel_details.csv" in filenames:
                    csvs.append(os.path.join(dirpath, "kernel_details.csv"))
            if csvs:
                result.setdefault(case_entry, []).extend(sorted(csvs))
    return result


def read_durations(csv_path):
    """读 kernel_details.csv，返回 (rows, durations, types)。

    rows      : 解析后的 dict 列表（保序）
    durations : 每行 Duration(us)，无法解析的行填 None
    types     : 每行 Type（缺失则用 Name）
    """
    rows, durations, types = [], [], []
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            durations.append(_to_float(row.get("Duration(us)")))
            t = row.get("Type") or ""
            if not t.strip():
                t = row.get("Name") or ""
            types.append(t.strip())
    return rows, durations, types


def _is_sigmoid(type_str):
    """组起点判定：前向 Sigmoid（不含 SigmoidGrad/SigmoidBackward）。"""
    low = type_str.lower()
    return "sigmoid" in low and "sigmoidgrad" not in low and "sigmoidbackward" not in low


def bench_loop_avg(durations, types, loop_size, skip=5):
    """npu_bench：以每组的第一个 Sigmoid 为起点，每 loop_size 条为一组，
    跳过组内前 skip 条指令，只对剩余部分求和，返回循环耗时统计。

    返回 dict：
        loop_sums      : 每个完整循环的有效指令 Duration 之和
        avg_loop       : 循环耗时平均值（无有效循环为 None）
        n_loops        : 有效循环数
        sigmoid_count  : Sigmoid 指令总数
        skipped        : 因越界/含空值被跳过的起点数
    """
    sig_idx = [i for i, t in enumerate(types) if _is_sigmoid(t)]
    # 每组的第一个 Sigmoid：第 1、3、5... 个 Sigmoid（0-based 偶数下标）
    starts = [idx for k, idx in enumerate(sig_idx) if k % 2 == 0]
    loop_sums = []
    skipped = 0
    for s in starts:
        if s + loop_size > len(durations):
            skipped += 1
            continue
        # 跳过组内前 skip 条，统计第 skip..loop_size-1 条（共 loop_size-skip 条）
        vals = durations[s + skip:s + loop_size]
        if any(v is None for v in vals):
            skipped += 1
            continue
        loop_sums.append(sum(vals))
    avg = (sum(loop_sums) / len(loop_sums)) if loop_sums else None
    return {
        "loop_sums": loop_sums,
        "avg_loop": avg,
        "n_loops": len(loop_sums),
        "sigmoid_count": len(sig_idx),
        "skipped": skipped,
    }


def kernel_instr_avg(durations, types):
    """npu_kernel：每个指令为一次，返回 Duration 平均值统计。"""
    vals = [v for v in durations if v is not None]
    avg = (sum(vals) / len(vals)) if vals else None
    return {
        "values": vals,
        "avg": avg,
        "n_instr": len(vals),
    }


def _natural_key(x):
    """case_id 排序：纯数字按数值排序，否则按字符串。"""
    s = str(x)
    if s.isdigit():
        return (0, int(s), "")
    return (1, 0, s)


def extract_tnd(rows):
    """从 kernel_details.csv 的行里提取 [T,N,D]（3 维）输入 shape。

    遍历 "Input Shapes" 列（多输入以 ';' 分隔，shape 内以 ',' 分隔维度，外层带引号），
    返回第一个维度数为 3 的 shape，形如 (T, N, D)；找不到返回 None。
    """
    for row in rows:
        s = row.get("Input Shapes") or row.get("Input Shape") or ""
        s = s.strip().strip('"')
        for part in s.split(";"):
            part = part.strip().strip('"').strip()
            if not part:
                continue
            dims = [d.strip() for d in part.split(",") if d.strip()]
            if len(dims) == 3:
                try:
                    return tuple(int(d) for d in dims)
                except ValueError:
                    continue
    return None


def collect_arch(root, arch, loop, skip, case_filter, verbose=False):
    """遍历某条路径下所有 case，返回 {case_id: (avg_us, n_samples, extra, tnd)}。

    extra 为附加信息（bench: 循环数/被跳过数；kernel: 指令数），用于 verbose 打印。
    tnd 为从该 case 的 Input Shapes 提取的 [T,N,D]（找不到为 None）。
    skip 仅对 npu_bench 生效（跳过每组前 skip 条）。
    """
    out = {}
    case_csvs = find_case_csvs(root, arch)
    if not case_csvs:
        return out
    for cid in case_csvs:
        if case_filter is not None and cid != case_filter:
            continue
        vals, extra, tnd = [], {}, None
        for csv_path in case_csvs[cid]:
            rows, durations, types = read_durations(csv_path)
            if tnd is None:
                tnd = extract_tnd(rows)
            if arch == "npu_bench":
                st = bench_loop_avg(durations, types, loop, skip)
                vals.extend(st["loop_sums"])
                extra = {"sigmoid": st["sigmoid_count"], "skipped": st["skipped"]}
            else:
                st = kernel_instr_avg(durations, types)
                vals.extend(st["values"])
                extra = {"instrs": st["n_instr"]}
        avg = (sum(vals) / len(vals)) if vals else None
        out[cid] = (avg, len(vals), extra, tnd)
        if verbose:
            shown = f"{avg:.6f}" if avg is not None else "N/A"
            print(f"    [{arch}] case {cid}: avg={shown} us  n={len(vals)}  tnd={tnd}  {extra}")
    return out


def run(args):
    root = args.profile_dir
    if not os.path.isdir(root):
        print(f"[ERROR] profile 目录不存在: {root}", file=sys.stderr)
        return 2

    if args.verbose:
        print(f"扫描目录: {root}")
        print(f"npu_bench: 每 {args.loop} 条指令/组，跳过每组前 {args.skip} 条，起点=每组的第一个 Sigmoid，取有效指令耗时均值")
        print(f"npu_kernel: 每指令一次，取 Duration 均值")

    bench = collect_arch(root, "npu_bench", args.loop, args.skip, args.case, args.verbose)
    kernel = collect_arch(root, "npu_kernel", args.loop, args.skip, args.case, args.verbose)

    if not bench and not kernel:
        print(f"[ERROR] 未找到任何 kernel_details.csv（确认 --profile_dir 指向包含 "
              f"npu_bench/ 与 npu_kernel/ 的 profile 目录）", file=sys.stderr)
        return 2

    # 汇总成宽表：一行一个 case id
    all_ids = sorted(set(bench) | set(kernel), key=_natural_key)
    rows = []
    ratios = []
    for cid in all_ids:
        b_avg, b_n, _, b_tnd = bench.get(cid, (None, 0, {}, None))
        k_avg, k_n, _, k_tnd = kernel.get(cid, (None, 0, {}, None))
        # TND 优先取 kernel（融合算子输入即标准 [T,N,D]），bench 兜底（ReduceSum 等含 3 维）
        tnd = k_tnd if k_tnd is not None else b_tnd
        tnd_str = "x".join(str(x) for x in tnd) if tnd is not None else ""
        # 加速度量：bench/kernel - 1（融合相对小算子拼接的加速比减 1，0 表示无加速）
        ratio = (b_avg / k_avg - 1.0) if (k_avg not in (None, 0) and b_avg is not None) else None
        if ratio is not None:
            ratios.append(ratio)
        rows.append({
            "case_id": cid,
            "tnd_shape": tnd_str,
            "npu_bench_us": b_avg,
            "npu_kernel_us": k_avg,
            "bench_over_kernel_minus1": ratio,
            "npu_bench_n": b_n,
            "npu_kernel_n": k_n,
        })

    # 打印汇总表（对齐版式；几千条时建议主要看 CSV）
    print(f"\n===== 汇总（共 {len(rows)} 个 case）=====")
    header = f"{'case_id':>10} | {'TND':>16} | {'bench_us':>12} | {'kernel_us':>12} | {'bench/kernel-1':>14}"
    print(header)
    print("-" * len(header))
    show_rows = rows if (args.verbose or len(rows) <= 50) else rows[:20] + rows[-10:]
    for r in show_rows:
        b = f"{r['npu_bench_us']:.4f}" if r["npu_bench_us"] is not None else "N/A"
        k = f"{r['npu_kernel_us']:.4f}" if r["npu_kernel_us"] is not None else "N/A"
        rt = f"{r['bench_over_kernel_minus1']:.6f}" if r["bench_over_kernel_minus1"] is not None else "N/A"
        tn = r["tnd_shape"] or "-"
        print(f"{str(r['case_id']):>10} | {tn:>16} | {b:>12} | {k:>12} | {rt:>14}")
    if len(rows) > len(show_rows):
        print(f"...（省略 {len(rows) - len(show_rows)} 行，完整结果见 CSV：{args.csv_out}）")

    if ratios:
        valid = [r for r in rows if r["npu_bench_us"] is not None and r["npu_kernel_us"] is not None]
        print(f"\n完成: {len(rows)} cases；bench/kernel 均有效的 {len(valid)} 个；"
              f"bench/kernel-1 比值 mean={sum(ratios)/len(ratios):.6f} "
              f"min={min(ratios):.6f} max={max(ratios):.6f}")

    if args.csv_out:
        with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["case_id", "tnd_shape", "npu_bench_us", "npu_kernel_us",
                        "bench_over_kernel_minus1", "npu_bench_n", "npu_kernel_n"])
            for r in rows:
                w.writerow([
                    r["case_id"],
                    r["tnd_shape"],
                    "" if r["npu_bench_us"] is None else f"{r['npu_bench_us']:.6f}",
                    "" if r["npu_kernel_us"] is None else f"{r['npu_kernel_us']:.6f}",
                    "" if r["bench_over_kernel_minus1"] is None else f"{r['bench_over_kernel_minus1']:.6f}",
                    r["npu_bench_n"],
                    r["npu_kernel_n"],
                ])
        print(f"已写出汇总表格 CSV: {args.csv_out}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="提取 cla_gate_backward kernel_details.csv 耗时（宽表：bench/kernel/比值）")
    ap.add_argument("profile_dir", nargs="?", default=_SCRIPT_DIR,
                    help="ATK profile 目录（含 npu_bench / npu_kernel 子目录）")
    ap.add_argument("--case", default=None, help="只处理指定 case id（如 17）")
    ap.add_argument("--loop", type=int, default=13, help="npu_bench 每组指令数（默认 13）")
    ap.add_argument("--skip", type=int, default=5, help="npu_bench 每组跳过前 N 条指令不计入耗时（默认 5）")
    ap.add_argument("--csv-out", default=_DEFAULT_CSV_OUT,
                    help=f"汇总表格写出到 CSV（默认脚本同目录 {os.path.basename(_DEFAULT_CSV_OUT)}；传空串 '' 则不写）")
    ap.add_argument("-v", "--verbose", action="store_true", help="打印每个 case 的明细与全部结果行")
    args = ap.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
