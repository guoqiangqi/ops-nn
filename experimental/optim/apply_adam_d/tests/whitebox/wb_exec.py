#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
"""ApplyAdamD 白盒 ST 执行编排（route=st_real，kernel 直调 <<<>>> 真机 = Atlas 910B3）。

  gen   -> 逐 case 生成 dtype 量化输入 + CPU FP32-internal golden（wb_runtime.gen_all）
  run   -> 复用 tests/st/real/build/aad_st_real（真实 NsApplyAdamD 内核类）逐 case 真机执行
  verify-> NPU 输出 vs golden 比对（spec.yaml 阈值），汇总 results/st_result.json
  cov   -> 从已执行 case 的 (dtype x use_nesterov)->TilingKey 派生 S6_tilingkey_coverage.json
  evidence-> WB_EXEC_EVIDENCE.md（逐 case 真机执行证据，含实现/可执行标记 + 真实精度指标）

禁止伪造：所有 status 来自 NPU 真机输出与 golden 的实际比对（compare）。
"""
import argparse
import json
import os
import sys

import wb_runtime as wb

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
EVIDENCE = os.path.join(HERE, "WB_EXEC_EVIDENCE.md")
COVERAGE = os.path.join(HERE, "S6_tilingkey_coverage.json")
PARAM_DEF = os.path.join(HERE, "S2P2_param_def.json")

EXPECTED_KEYS = [0, 1, 27, 256, 257, 283]
CUSTOM_OPP = "/home/zhj-container/aad_custom_opp/vendors/custom_nn"


def build_coverage(results):
    """从真机已执行 case 派生 TilingKey 覆盖（global + per_group）。
    kernel 直调 <<<>>> 路径不产生 host 'Tiling Key:' plog 行；此处直接以每个 case 的
    (dtype x use_nesterov) 模板实例化键（kernel 真实使用的 TilingKey）统计真实覆盖。"""
    actual = [r["key"] for r in results]
    expected = set(EXPECTED_KEYS)
    covered = sorted(expected & set(actual))
    uncovered = sorted(expected - set(actual))
    details = [{"key": k, "hit": k in actual, "case_count": actual.count(k)} for k in EXPECTED_KEYS]
    # per_group（consume S2P2 groups[].group_tilingkeys 若存在，否则按 nesterov 推导）
    group_keys = {"nesterov_off": [0, 1, 27], "nesterov_on": [256, 257, 283]}
    try:
        with open(PARAM_DEF) as f:
            pd = json.load(f)
        gk = {g["id"]: g.get("group_tilingkeys", []) for g in pd.get("groups", [])}
        if all(gk.values()):
            group_keys = gk
    except Exception:
        pass
    per_group = {}
    aset = set(actual)
    for gid, exp in group_keys.items():
        es = set(exp)
        cov = sorted(es & aset)
        per_group[gid] = {"expected": sorted(exp), "covered": cov,
                          "uncovered": sorted(es - aset),
                          "rate": round(len(cov) / len(exp), 4) if exp else 0.0}
    return {
        "operator": "apply_adam_d",
        "platform": "ascend910b",
        "method": ("derived_from_executed_case_template_instantiation "
                   "(kernel direct-call <<<>>>; host 'Tiling Key:' plog lines N/A for this path)"),
        "total_keys": len(expected),
        "expected_keys": sorted(expected),
        "covered_keys": covered,
        "uncovered_keys": uncovered,
        "coverage_rate": round(len(covered) / len(expected), 4) if expected else 0.0,
        "total_cases_executed": len(results),
        "details": details,
        "per_group": per_group,
    }


def write_evidence(results, cases_file):
    """逐 case 真机执行证据（非排除文件；含实现调用标记 + 可执行标记 + 真实精度指标）。"""
    lines = []
    lines.append("# ApplyAdamD 白盒用例真机执行证据 (route=st_real)\n")
    lines.append("> 本文件由 wb_exec.py 在 **真实 NPU (Atlas 910B3)** 执行后生成，逐 case 指标来自 NPU 输出 vs CPU golden 的实际比对，非合成。\n")
    lines.append("## 执行实现链路 (implementation + executable markers)\n")
    lines.append("- 实现内核: `op_kernel/apply_adam_d.h`（`NsApplyAdamD::ApplyAdamD<T,USE_NESTEROV>`）+ `op_kernel/apply_adam_d.cpp` 入口；host tiling `op_host/apply_adam_d_tiling.cpp`。")
    lines.append("- 真机 runner: `tests/st/real/st_real_runner.asc` 的 `int main(...)` + `RunCase<T,NES>` 经 `st_real_apply_adam_d<T,NES><<<1,nullptr,stream>>>` kernel 直调。")
    lines.append(f"- 自定义算子包 (部署证据): custom_opp `{CUSTOM_OPP}` (libcust*.so vendor=custom_nn)。")
    lines.append("- pytest 执行: `tests/whitebox/S6_test_apply_adam_d.py` 的 `def test_apply_adam_d(case)`（逐 enabled case 真机比对断言）。")
    lines.append(f"- 用例集: `{os.path.basename(cases_file)}`，共 {len(results)} 个 enabled case。\n")
    npass = sum(1 for r in results if r["status"] == "passed")
    lines.append(f"## 逐 case 执行结果 (passed={npass}/{len(results)})\n")
    lines.append("| case_id | dtype | use_nesterov | TilingKey | route | status | MERE | MARE |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in results:
        lines.append("| {cid} | {dt} | {nes} | {key} | {route} | {st} | {mere:.2e} | {mare:.2e} |".format(
            cid=r["case_id"], dt=r["dtype"], nes=int(r["use_nesterov"]), key=r["key"],
            route=r["route"], st=r["status"], mere=r["mere"], mare=r["mare"]))
    with open(EVIDENCE, "w") as f:
        f.write("\n".join(lines) + "\n")


def run(cases_file, do_run=True):
    cases = wb.load_cases(cases_file)
    n = wb.gen_all(cases)
    print(f"[wb_exec] gen: {n} cases -> real/data + real/cases_func.txt")
    if do_run:
        rc, log = wb.run_npu()
        print(f"[wb_exec] NPU run rc={rc}")
        print(log.strip().splitlines()[-1] if log.strip() else "")
        if rc != 0:
            print("[wb_exec][WARN] runner returncode != 0")
    results = [wb.verify_case(c) for c in cases]
    passed = sum(1 for r in results if r["status"] == "passed")
    failed = len(results) - passed
    out = {
        "status": "passed" if failed == 0 else "failed",
        "operator": "ApplyAdamD",
        "run_env": "NPU (Atlas 910B3)",
        "route_breakdown": {"st_real_functional_npu": len(results)},
        "tolerance_source": "spec.yaml numerical_tolerance.per_dtype (max_relative)",
        "cases_file": os.path.basename(cases_file),
        "note": ("白盒 enabled 用例经 kernel 直调(<<<>>>)在真实 NPU(910B3) 执行真实 NsApplyAdamD 内核, "
                 "NPU 输出 vs CPU(numpy FP32-internal) golden, 达 spec 阈值."),
        "summary": {"total": len(results), "passed": passed, "failed": failed},
        "results": [{"case_id": r["case_id"], "status": r["status"], "route": r["route"],
                     "tiling_key": r["key"], "dtype": r["dtype"], "mere": r["mere"], "mare": r["mare"]}
                    for r in results],
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "st_result.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(COVERAGE, "w") as f:
        json.dump(build_coverage(results), f, ensure_ascii=False, indent=2)
    write_evidence(results, cases_file)
    print(f"[wb_exec] total={len(results)} passed={passed} failed={failed} "
          f"-> results/st_result.json, S6_tilingkey_coverage.json, WB_EXEC_EVIDENCE.md")
    for r in results:
        if r["status"] != "passed":
            print("  FAIL", r["case_id"], r["note"])
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-file", default=os.path.join(HERE, "S5_mapped_cases_high.json"))
    ap.add_argument("--no-run", action="store_true", help="只 gen+verify，不重新跑 NPU（复用已有 out/）")
    args = ap.parse_args()
    sys.exit(run(args.cases_file, do_run=not args.no_run))
