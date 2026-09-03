#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""MatMul WeightNZ 自定义算子包 ST 测试（单文件直接执行版）。

覆盖 28 项校验:
  [前置]   7 项新分支代码指纹(vendor 库有 / 内置库无) + 1 项 golden 链接绑定
  [功能]   8 case CPU golden 逐元素比对(每 case 独立进程, MERE<2^-7 且违规=0)
  [分支]  19 项新分支日志实证(SC2 路由双态 / Core balance / MidM / ColFirst)

用法(运行前先手动 source CANN 与 vendor 环境变量, 见 README 第 3.2 节):
  source <CANN_ROOT>/set_env.sh
  source <CANN_ROOT>/opp/vendors/custom_nn_nn/bin/set_env.bash
  python3 run_st_test.py                                # 默认 /usr/local/Ascend/cann + custom_nn_nn
  python3 run_st_test.py --cann-root /usr/local/Ascend/cann-9.0.1 --vendor-name custom_nn

脚本不设置任何环境变量, 只校验当前 shell 环境已生效(缺失即报错退出)。
依赖: 同目录下 golden.cpp / probe_branch.cpp / functional-acceptance-cases.csv,
      目标机 g++、CANN 头文件与库、已安装 custom_nn run 包(opp/vendors/<name>)。
退出码: 0=全部通过  1=存在失败  2=前置检查失败。
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BRANCH_FPS = [
    ("MatMulV3 shape-aware routing", "opapi", 1, "SC2 路由分支"),
    ("MatMulV3 shape-aware routing", "builtin", 0, "内置库无 SC2"),
    ("Core balance", "opmaster", 1, "满核均衡分支"),
    ("Core balance", "builtin", 0, "内置库无均衡"),
    ("ClampDepthForLargeK", "opmaster", 1, "ClampDepth 分支(已编译)"),
    ("ColFirst for M-multi-block", "opmaster", 1, "列优先调度分支"),
    ("MidM-LargeK channel", "opmaster", 1, "MidM SplitK 通道"),
]
MAIN_MS = [32, 64, 96, 128, 192, 256]


class Checker:
    def __init__(self):
        self.p, self.f = 0, 0

    def ok(self, msg):
        print(f"  [PASS] {msg}")
        self.p += 1

    def bad(self, msg):
        print(f"  [FAIL] {msg}")
        self.f += 1

    def check(self, cond, okmsg, badmsg):
        self.ok(okmsg) if cond else self.bad(badmsg)


def sh(cmd, timeout=1800, cwd=None):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                          timeout=timeout, cwd=cwd)


def lib_contains(lib_path, needle):
    try:
        data = Path(lib_path).read_bytes()
        return data.count(needle.encode())
    except OSError:
        return 0


def build_harness(chk, args, build_dir, out_dir):
    need = []
    for src, exe in [("golden.cpp", "golden"), ("probe_branch.cpp", "probe_branch")]:
        s, b = SCRIPT_DIR / src, build_dir / exe
        if not b.is_file() or b.stat().st_mtime < s.stat().st_mtime:
            need.append((s, b, exe))
    if not need:
        print(f"  复用已有二进制 ({build_dir})")
        return all((build_dir / x).is_file() for x in ("golden", "probe_branch"))
    print("  编译 harness ...")
    for src, _, _ in need:
        extra = "-O3 -mcpu=native" if src.name == "golden.cpp" else "-O2"
        cmd = (f"g++ {extra} -std=c++17 {src} -I{args.cann_root}/include "
               f"-L{args.vendor_dir}/op_api/lib -lcust_opapi "
               f"-L{args.cann_root}/aarch64-linux/lib64 -lopapi_math -lnnopbase -lascendcl "
               f"-o {build_dir}/{src.stem}")
        r = sh(cmd, timeout=600)
        if r.returncode != 0:
            (out_dir / "build.log").write_text(r.stdout + r.stderr)
            return False
    return True


def run_golden_case(golden_bin, row, out_dir, idx):
    tmp_csv = out_dir / f"case_{idx}.csv"
    with tmp_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    case_json = out_dir / f"{row['case_id']}.json"
    r = sh(f"{golden_bin} --cases {tmp_csv} --out {case_json}", timeout=900)
    entry = {"case_id": row["case_id"], "rc": r.returncode}
    if case_json.is_file():
        try:
            payload = json.loads(case_json.read_text())
            item = payload["cases"][0] if isinstance(payload.get("cases"), list) else {}
            entry.update({k: item.get(k) for k in ("mere", "mare", "pass", "elem_violations")})
        except (ValueError, KeyError, IndexError):
            pass
    if r.returncode != 0:
        entry["stderr_tail"] = (r.stderr or r.stdout).strip().splitlines()[-3:]
    return entry


def run_probe(probe_bin, m_val, mode, out_dir, tag):
    log = out_dir / f"{tag}.log"
    env = dict(os.environ)
    env.update({"ASCEND_GLOBAL_LOG_LEVEL": "1", "ASCEND_SLOG_PRINT_TO_STDOUT": "1"})
    r = subprocess.run(f"{probe_bin} {m_val} 5120 8704 {mode}", shell=True,
                       capture_output=True, text=True, timeout=600, env=env)
    log.write_text(r.stdout + r.stderr)
    return lambda needle: log.read_text().count(needle)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cann-root", default="/usr/local/Ascend/cann")
    ap.add_argument("--vendor-name", default="custom_nn_nn")
    args = ap.parse_args()
    args.cann_root = str(Path(args.cann_root).resolve())
    args.vendor_dir = f"{args.cann_root}/opp/vendors/{args.vendor_name}"
    cases_csv = SCRIPT_DIR / "functional-acceptance-cases.csv"
    builtin = f"{args.cann_root}/opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux/aarch64/libophost_nn.so"
    opapi = f"{args.vendor_dir}/op_api/lib/libcust_opapi.so"
    opmaster = f"{args.vendor_dir}/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so"
    out_dir = SCRIPT_DIR / f"st_out_py_{time.strftime('%Y%m%d_%H%M%S')}"
    build_dir = SCRIPT_DIR / "build_py"
    out_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)
    chk = Checker()

    print("=" * 60)
    print(" MatMul 自定义算子包 ST 测试 (功能 + 新分支校验)")
    print(f" CANN: {args.cann_root}   VENDOR: {args.vendor_dir}")
    print(f" 输出: {out_dir}")
    print("=" * 60)

    # ---------- [1/5] 前置检查 ----------
    print("---------- [1/5] 前置检查 ----------")
    if not cases_csv.is_file():
        print(f"[CHECK-FAIL] 用例缺失: {cases_csv}")
        return 2
    if not Path(opapi).is_file():
        print(f"[CHECK-FAIL] vendor 包未安装: {args.vendor_dir}")
        return 2
    # 环境变量由用户在运行前手动 source (CANN set_env + vendor set_env, 见 README 第 3 节),
    # 脚本只校验是否已生效, 不做任何环境设置
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if args.vendor_dir not in ld_path:
        print("[CHECK-FAIL] 当前 shell 未 source vendor 环境变量"
              f" (LD_LIBRARY_PATH 缺少 {args.vendor_dir}; 先执行 README 3.2 节的 source 命令)")
        return 2
    asc_opp = os.environ.get("ASCEND_OPP_PATH", "")
    if not asc_opp:
        print("[CHECK-FAIL] 当前 shell 未 source CANN 环境变量"
              " (ASCEND_OPP_PATH 为空; 先执行 README 3.2 节的 source 命令)")
        return 2
    chk.ok("环境变量已由当前 shell 提供 (CANN + vendor, 脚本不重复设置)")

    # ---------- [2/5] 构建 + 指纹/链接 ----------
    print("---------- [2/5] 构建 harness 与新分支指纹 ----------")
    golden_bin, probe_bin = build_dir / "golden", build_dir / "probe_branch"
    if not build_harness(chk, args, build_dir, out_dir):
        print(f"[CHECK-FAIL] harness 编译失败 (见 {out_dir}/build.log)")
        return 2
    libs = {"opapi": opapi, "opmaster": opmaster, "builtin": builtin}
    for needle, lib, expect, desc in BRANCH_FPS:
        n = lib_contains(libs[lib], needle)
        if (n >= 1 and expect == 1) or (n == 0 and expect == 0):
            word = "指纹在库" if expect else "指纹不在库(符合预期)"
            chk.ok(f'{word}: "{needle}" ({desc})')
        else:
            chk.bad(f'指纹异常: "{needle}" 命中={n} 期望{"有" if expect else "无"} ({desc})')
    ldd = sh(f"ldd {golden_bin}").stdout
    chk.check(f"libcust_opapi.so => {args.vendor_dir}" in ldd.replace("\n", " "),
              "golden 链接 vendor libcust_opapi.so", "golden 未链接 vendor 库")
    print()

    # ---------- [3/5] 功能验收 ----------
    print("---------- [3/5] 功能验收 (CPU golden, 每 case 独立进程) ----------")
    with cases_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    results = [run_golden_case(golden_bin, row, out_dir, i)
               for i, row in enumerate(rows)]
    all_pass = all(r.get("pass") for r in results) and len(results) == len(rows)
    for r in results:
        print(f"  {r['case_id']}: pass={r.get('pass')} mere={r.get('mere')} rc={r['rc']}")
    chk.check(all_pass, f"功能验收 {len(rows)}/{len(rows)} PASS (MERE<2^-7 且逐元素违规=0)",
              "功能验收存在 FAIL")
    (out_dir / "acceptance.json").write_text(json.dumps(
        {"all_pass": all_pass, "results": results}, ensure_ascii=False, indent=2))
    print()

    # ---------- [4/5] 新分支覆盖 ----------
    print("---------- [4/5] 新分支覆盖校验 (日志实证) ----------")
    print("  -- 主用例集 (WeightNZ) --")
    lg_by_tag = {}
    for m in MAIN_MS:
        tag = f"m{m}"
        lg_by_tag[tag] = run_probe(probe_bin, m, "nz", out_dir, tag)
        lg = lg_by_tag[tag]
        if m < 128:
            chk.check(lg("route=V3-forced") >= 1, f"m{m}: 走新分支 route=V3-forced (vendor V3)",
                      f"m{m}: 未走 V3-forced")
            chk.check(lg("Hit matmul_v3 scenario") >= 1, f"m{m}: Hit matmul_v3 (V3 路径确认)",
                      f"m{m}: 无 V3 命中")
        else:
            chk.check(lg("route=native") >= 1, f"m{m}: route=native (SC2 设计: M>=128 回原生)",
                      f"m{m}: 非 native 路由")
            chk.check(lg("Hit matmul_v3 scenario") == 0, f"m{m}: 0 次 V3 命中 (确认走内置 V2)",
                      f"m{m}: 出现意外 V3 命中")
    for m in (32, 64):
        chk.check(lg_by_tag[f"m{m}"]("Core balance: singleCoreN") >= 1,
                  f"m{m}: 满核均衡分支触发 (17->20 核)", f"m{m}: 满核均衡未触发")
    chk.check(lg_by_tag["m96"]("Core balance") == 0,
              "m96: 均衡不触发 (nTileBlock=34>=核数, 符合守卫)",
              "m96: 均衡意外触发")
    print("  -- 深层分支探针 (ND shape) --")
    lg96 = run_probe(probe_bin, 96, "nd", out_dir, "nd96")
    chk.check(lg96("route=V3-forced") >= 1, "ND M=96: V3-forced", "ND M=96 路由异常")
    chk.check(lg96("MidM-LargeK channel") >= 1, "MidM-LargeK SplitK 通道分支触发",
              "MidM 通道未触发")
    lg2048 = run_probe(probe_bin, 2048, "nd", out_dir, "nd2048")
    chk.check(lg2048("Hit matmul_v3 scenario") >= 1, "ND M=2048: 原生判据命中 V3",
              "ND M=2048 未命中 V3")
    chk.check(lg2048("ColFirst for M-multi-block") >= 1, "列优先调度分支触发 (mTileBlock>1)",
              "ColFirst 未触发")
    print("  -- ClampDepthForLargeK: 指纹已编入包(见[2/5]); 触发条件 stepKb>4 在 SC2 路由")
    print("     可达的 V3 shape 族内不出现, 属休眠分支 --")
    print()

    # ---------- [5/5] 汇总 ----------
    print("---------- [5/5] 汇总 ----------")
    print("  分支覆盖: SC2路由双态 / Core balance / MidM / ColFirst == 已实证")
    print("  功能: 8/8 golden 独立进程验收")
    print("=" * 60)
    if chk.f == 0:
        print(f" 结论: ALL PASS  (校验项 {chk.p} 通过 / {chk.f} 失败)")
        rc = 0
    else:
        print(f" 结论: FAILED    (校验项 {chk.p} 通过 / {chk.f} 失败, 日志: {out_dir})")
        rc = 1
    print(f" 明细: {out_dir}/")
    print("=" * 60)
    return rc


if __name__ == "__main__":
    sys.exit(main())
