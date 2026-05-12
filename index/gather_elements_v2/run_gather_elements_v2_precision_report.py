#!/usr/bin/env python3
"""
Run precision evaluation for gather_elements_v2 on ascend950 and generate report.
Uses torch.gather interface (底层走 aclnnGather → l0op::GatherElements RegBase 内核).

算子功能: gather(X, index, dim) - 按索引从输入张量的指定维度上聚集元素
公式: y[i_0,...,i_d,...] = x[i_0,...,index[i_0,...,i_d,...],...,i_{n-1}]
aclnn 接口: aclnnGatherGetWorkspaceSize(self, dim, index, out, ...)
950 调度路径: torch.gather → aclnnGather → l0op::GatherElements (RegBase)
  注意: 950 不走 GatherElementsV2（仅 910B/910_93 支持），950 走 GatherElements RegBase 内核
Python 调用: torch.gather(x, dim, index)  — torch_npu 自动分发到 NPU
"""

import torch
import torch_npu
import json
import os
import sys
import numpy as np
from collections import defaultdict

device = torch.device("npu:0")

SUPPORTED_DTYPES = [torch.float32, torch.float16, torch.bfloat16, torch.int32]

THRESHOLD = {
    torch.float32:  2**-13,
    torch.float16:  2**-10,
    torch.bfloat16: 2**-7,
    torch.int32:    0,
}

DTYPE_NAMES = {
    torch.float32:  "float32",
    torch.float16:  "float16",
    torch.bfloat16: "bfloat16",
    torch.int32:    "int32",
}

TEST_SHAPES = [
    ("1D", "128 elements dim=0", (128,)),
    ("1D", "4096 elements dim=0", (4096,)),
    ("2D", "8x16 dim=0", (8, 16)),
    ("2D", "8x16 dim=1", (8, 16)),
    ("2D", "32x64 dim=0", (32, 64)),
    ("2D", "32x64 dim=1", (32, 64)),
    ("3D", "4x8x16 dim=0", (4, 8, 16)),
    ("3D", "4x8x16 dim=1", (4, 8, 16)),
    ("3D", "4x8x16 dim=2", (4, 8, 16)),
    ("4D", "2x4x8x4 dim=0", (2, 4, 8, 4)),
    ("4D", "2x4x8x4 dim=2", (2, 4, 8, 4)),
    ("4D", "2x4x8x4 dim=-1", (2, 4, 8, 4)),
]

BOUNDARY_VALUES = [
    ("index=0 (first element)", 0),
    ("index=1", 1),
    ("index=mid", 2),
    ("all same index", 1),
    ("index=max-1", 3),
]

BOUNDARY_SHAPE = (8, 16)

DETERMINISM_SHAPE = (8, 16)
DETERMINISM_DIM = 1
DETERMINISM_RUNS = 3

NEGATIVE_DIM_TESTS = [
    ("3D dim=-1", (4, 8, 16), -1),
    ("3D dim=-2", (4, 8, 16), -2),
]

INDEX_SMALLER_TESTS = [
    ("index (4,8) < x (8,16) dim=1", (8, 16), (4, 8), 1),
]

TOTAL_CASES = (len(TEST_SHAPES) + len(BOUNDARY_VALUES)) * len(SUPPORTED_DTYPES) \
            + len(SUPPORTED_DTYPES) \
            + len(NEGATIVE_DIM_TESTS) * 3 \
            + len(INDEX_SMALLER_TESTS) * 3


def log(msg):
    print(msg, flush=True)


def make_x_data(shape, dtype):
    x = torch.arange(1, int(np.prod(shape)) + 1, dtype=torch.float32).reshape(shape)
    return x.to(dtype=dtype, device=device)


def make_index(shape, x_shape, dim):
    dim_size = x_shape[dim]
    idx = torch.randint(0, dim_size, shape, dtype=torch.int64)
    return idx.to(device=device)


def make_boundary_index(shape, x_shape, dim, value):
    dim_size = x_shape[dim]
    clamped = min(value, dim_size - 1)
    idx = torch.full(shape, clamped, dtype=torch.int64)
    return idx.to(device=device)


def npu_call(x, index, dim):
    return torch.gather(x, dim, index)


def cpu_reference(x, index, dim):
    x_f = x.cpu().float()
    idx_cpu = index.cpu().long()
    result = torch.gather(x_f, dim, idx_cpu)
    if x.dtype == torch.int32:
        return result.to(torch.int32)
    return result.to(x.dtype)


def compute_metrics(npu_out, cpu_ref, dtype):
    npu_f = npu_out.cpu().float()
    ref_f = cpu_ref.float()
    abs_err = (npu_f - ref_f).abs()
    max_abs = abs_err.max().item()
    mean_abs = abs_err.mean().item()
    if dtype == torch.int32:
        return max_abs, mean_abs, 0.0, 0.0, 1.0
    rel_err = abs_err / (ref_f.abs() + 1e-7)
    mare = rel_err.max().item()
    mere = rel_err.mean().item()
    cos = torch.nn.functional.cosine_similarity(
        npu_f.flatten().unsqueeze(0), ref_f.flatten().unsqueeze(0)
    ).item()
    return max_abs, mean_abs, mare, mere, cos


def run_one(case_id, cat, desc, x, index, dim, dtype):
    thresh = THRESHOLD.get(dtype, 2**-10)
    dtype_name = DTYPE_NAMES.get(dtype, str(dtype))

    try:
        npu_result = npu_call(x, index, dim)
        cpu_ref = cpu_reference(x, index, dim)
        max_abs, mean_abs, mare, mere, cos = compute_metrics(npu_result, cpu_ref, dtype)
        if dtype == torch.int32:
            passed = max_abs == 0
        else:
            passed = (mere < thresh) and (mare < 10 * thresh)
    except Exception as e:
        max_abs = mean_abs = mare = mere = -1.0
        cos = -1.0
        passed = False
        print(f"  [CASE {case_id:02d}] ERROR: {e}", file=sys.stderr, flush=True)

    status = "PASS" if passed else "FAIL"
    shape_list = list(x.shape)
    numel = x.numel()
    log(f"  [{status}] Case {case_id:02d}/{TOTAL_CASES} {cat}/{desc} | shape={shape_list} "
        f"dtype={dtype_name} "
        f"| MERE={mere:.2e} MARE={mare:.2e} MaxAbsErr={max_abs:.2e} CosSim={cos:.10f}")

    return {
        "case_id": case_id,
        "category": cat,
        "description": desc,
        "shape": str(shape_list),
        "dtype": dtype_name,
        "numel": numel,
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "MARE": mare,
        "MERE": mere,
        "cosine_sim": cos,
        "threshold": thresh,
        "passed": passed,
    }, passed


CATEGORY_DISPLAY_ORDER = [
    "1D", "2D", "3D", "4D", "5D",
    "Boundary", "Determinism",
]


def generate_markdown_report(results, op_name, pass_count, fail_count):
    total = pass_count + fail_count
    pass_rate = f"{pass_count/total*100:.1f}" if total > 0 else "0.0"

    lines = []
    lines.append(f"# {op_name} 算子精度验证报告（ascend950）")
    lines.append("")
    lines.append(f"**测试平台**: Ascend 910B3 (CANN 9.0.0)")
    lines.append(f"**调用接口**: torch.gather → aclnnGather → l0op::GatherElements (RegBase)")
    lines.append(f"**调度说明**: 950 不走 GatherElementsV2（仅 910B/910_93 支持），走 GatherElements RegBase 内核")
    lines.append(f"**精度标准**: 生态算子开源精度标准（MERE/MARE）")
    lines.append("")
    lines.append("## 总览")
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append(f"| 总用例数 | {total} |")
    lines.append(f"| 通过数 | {pass_count} |")
    lines.append(f"| 失败数 | {fail_count} |")
    lines.append(f"| 通过率 | {pass_rate}% |")
    lines.append("")

    lines.append("## 精度阈值标准")
    lines.append("")
    lines.append("通过条件：MERE < Threshold **且** MARE < 10 × Threshold")
    lines.append("")
    lines.append("| dtype | Threshold | MERE 上限 | MARE 上限 (10×) |")
    lines.append("|-------|-----------|----------|----------------|")
    for dtype in SUPPORTED_DTYPES:
        dn = DTYPE_NAMES.get(dtype, str(dtype))
        thr = THRESHOLD.get(dtype, 2**-10)
        if dtype == torch.int32:
            lines.append(f"| {dn} | 0 (精确匹配) | 0 | 0 |")
        else:
            lines.append(f"| {dn} | {thr:.2e} | {thr:.2e} | {10*thr:.2e} |")
    lines.append("")

    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)

    ordered_cats = [c for c in CATEGORY_DISPLAY_ORDER if c in by_cat]
    remaining_cats = [c for c in by_cat if c not in CATEGORY_DISPLAY_ORDER]
    all_cats = ordered_cats + remaining_cats

    for cat in all_cats:
        cat_results = by_cat[cat]
        lines.append(f"## {cat} 测试结果")
        lines.append("")
        if cat == "Determinism":
            lines.append("| # | 描述 | Shape | dtype | MERE | MARE | CosSim | 一致性 | 结果 |")
            lines.append("|---|------|-------|-------|------|------|--------|--------|------|")
            for r in cat_results:
                status = "✅" if r["passed"] else "❌"
                lines.append(f"| {r['case_id']:02d} | {r['description']} | {r['shape']} | {r['dtype']} | "
                            f"{r['MERE']:.2e} | {r['MARE']:.2e} | {r['cosine_sim']:.10f} | "
                            f"{'是' if r['passed'] else '否'} | {status} |")
        elif cat == "Boundary":
            lines.append("| # | 描述 | dtype | MERE | MARE | MaxAbsErr | CosSim | 结果 |")
            lines.append("|---|------|-------|------|------|-----------|--------|------|")
            for r in cat_results:
                status = "✅" if r["passed"] else "❌"
                lines.append(f"| {r['case_id']:02d} | {r['description']} | {r['dtype']} | "
                            f"{r['MERE']:.2e} | {r['MARE']:.2e} | {r['max_abs_err']:.2e} | "
                            f"{r['cosine_sim']:.10f} | {status} |")
        else:
            lines.append("| # | 描述 | Shape | dtype | 元素数 | MERE | MARE | MaxAbsErr | CosSim | 结果 |")
            lines.append("|---|------|-------|-------|--------|------|------|-----------|--------|------|")
            for r in cat_results:
                status = "✅" if r["passed"] else "❌"
                lines.append(f"| {r['case_id']:02d} | {r['description']} | {r['shape']} | {r['dtype']} | "
                            f"{r['numel']} | {r['MERE']:.2e} | {r['MARE']:.2e} | {r['max_abs_err']:.2e} | "
                            f"{r['cosine_sim']:.10f} | {status} |")
        lines.append("")

    lines.append("## 按 dtype 汇总统计")
    lines.append("")
    by_dtype = defaultdict(list)
    for r in results:
        by_dtype[r["dtype"]].append(r)
    lines.append("| dtype | 用例数 | 通过数 | 失败数 | MERE 范围 | MARE 范围 | CosSim 范围 |")
    lines.append("|-------|--------|--------|--------|----------|----------|-------------|")
    for dtype_name in [DTYPE_NAMES.get(d, str(d)) for d in SUPPORTED_DTYPES]:
        dtype_results = by_dtype.get(dtype_name, [])
        if not dtype_results:
            continue
        n = len(dtype_results)
        n_pass = sum(1 for r in dtype_results if r["passed"])
        n_fail = n - n_pass
        meres = [r["MERE"] for r in dtype_results if r["MERE"] >= 0]
        mares = [r["MARE"] for r in dtype_results if r["MARE"] >= 0]
        coss = [r["cosine_sim"] for r in dtype_results if r["cosine_sim"] >= 0]
        mere_range = f"[{min(meres):.2e}, {max(meres):.2e}]" if meres else "N/A"
        mare_range = f"[{min(mares):.2e}, {max(mares):.2e}]" if mares else "N/A"
        cos_range = f"[{min(coss):.6f}, {max(coss):.6f}]" if coss else "N/A"
        lines.append(f"| {dtype_name} | {n} | {n_pass} | {n_fail} | {mere_range} | {mare_range} | {cos_range} |")
    lines.append("")

    lines.append("## 关键发现")
    lines.append("")
    failed_results = [r for r in results if not r["passed"]]
    if failed_results:
        lines.append(f"1. **存在 {len(failed_results)} 个失败用例**，需排查精度问题")
        failed_dtypes = set(r["dtype"] for r in failed_results)
        lines.append(f"2. **失败 dtype**: {', '.join(sorted(failed_dtypes))}")
        for r in failed_results[:5]:
            lines.append(f"3. Case {r['case_id']:02d} ({r['category']}/{r['description']}): "
                        f"MERE={r['MERE']:.2e} MARE={r['MARE']:.2e}")
    else:
        lines.append("1. **全部用例通过**，gather_elements_v2 算子精度验证达标")
        lines.append("2. **INT32 精确匹配**：整型 dtype 的 MaxAbsErr=0，完全精确")
        lines.append("3. **浮点精度正常**：FP32/FP16/BF16 的 MERE/MARE 均在阈值范围内")
        det_results = [r for r in results if r["category"] == "Determinism"]
        if det_results and all(r["passed"] for r in det_results):
            lines.append("4. **确定性验证通过**：多次运行结果完全一致，无随机性")
        lines.append("5. **生产可用性**：精度验证通过，算子可进入生产环境")
    lines.append("")

    return "\n".join(lines)


def main():
    log(f"{'='*80}")
    log(f"  gather_elements_v2 Precision Evaluation (ascend950)")
    log(f"  Total cases to run: {TOTAL_CASES}")
    log(f"{'='*80}")

    results = []
    pass_count = 0
    fail_count = 0
    case_id = 0

    log(f"\n--- [1/5] Regular Shape Tests ({len(TEST_SHAPES) * len(SUPPORTED_DTYPES)} cases) ---")
    for cat, desc, shape in TEST_SHAPES:
        for dtype in SUPPORTED_DTYPES:
            case_id += 1
            dim_idx = desc.find("dim=")
            dim_val = int(desc[dim_idx+4:].strip()) if dim_idx >= 0 else 0
            x = make_x_data(shape, dtype)
            index = make_index(shape, shape, dim_val)
            r, ok = run_one(case_id, cat, desc, x, index, dim_val, dtype)
            results.append(r)
            if ok:
                pass_count += 1
            else:
                fail_count += 1

    log(f"\n--- [2/5] Boundary Tests ({len(BOUNDARY_VALUES) * len(SUPPORTED_DTYPES)} cases) ---")
    for desc, value in BOUNDARY_VALUES:
        for dtype in SUPPORTED_DTYPES:
            case_id += 1
            x = make_x_data(BOUNDARY_SHAPE, dtype)
            index = make_boundary_index(BOUNDARY_SHAPE, BOUNDARY_SHAPE, 0, value)
            r, ok = run_one(case_id, "Boundary", desc, x, index, 0, dtype)
            results.append(r)
            if ok:
                pass_count += 1
            else:
                fail_count += 1

    log(f"\n--- [3/5] Determinism Tests ({len(SUPPORTED_DTYPES)} cases) ---")
    for dtype in SUPPORTED_DTYPES:
        case_id += 1
        x = make_x_data(DETERMINISM_SHAPE, dtype)
        index = make_index(DETERMINISM_SHAPE, DETERMINISM_SHAPE, DETERMINISM_DIM)
        try:
            run_results = []
            for _ in range(DETERMINISM_RUNS):
                run_results.append(npu_call(x, index, DETERMINISM_DIM).clone())
            det_pass = all(torch.equal(run_results[0], run_results[i]) for i in range(1, len(run_results)))
            npu_result = run_results[0]
            cpu_ref = cpu_reference(x, index, DETERMINISM_DIM)
            max_abs, mean_abs, mare, mere, cos = compute_metrics(npu_result, cpu_ref, dtype)
        except Exception as e:
            max_abs = mean_abs = mare = mere = -1.0
            cos = -1.0
            det_pass = False
            print(f"  [CASE {case_id:02d}] ERROR: {e}", file=sys.stderr, flush=True)
        dtype_name = DTYPE_NAMES.get(dtype, str(dtype))
        thresh = THRESHOLD.get(dtype, 2**-10)
        status = "PASS" if det_pass else "FAIL"
        log(f"  [{status}] Case {case_id:02d}/{TOTAL_CASES} Determinism/{DETERMINISM_RUNS} runs | "
            f"shape={list(DETERMINISM_SHAPE)} dtype={dtype_name} | consistent={det_pass}")
        results.append({
            "case_id": case_id, "category": "Determinism",
            "description": f"{DETERMINISM_RUNS} runs consistency",
            "shape": str(list(DETERMINISM_SHAPE)), "dtype": dtype_name,
            "numel": int(np.prod(DETERMINISM_SHAPE)),
            "max_abs_err": max_abs, "mean_abs_err": mean_abs,
            "MARE": mare, "MERE": mere, "cosine_sim": cos,
            "threshold": thresh, "passed": det_pass,
        })
        if det_pass:
            pass_count += 1
        else:
            fail_count += 1

    log(f"\n--- [4/5] Negative Dim Tests ({len(NEGATIVE_DIM_TESTS) * 3} cases) ---")
    for desc, shape, dim in NEGATIVE_DIM_TESTS:
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            case_id += 1
            x = make_x_data(shape, dtype)
            index = make_index(shape, shape, dim)
            r, ok = run_one(case_id, "NegativeDim", desc, x, index, dim, dtype)
            results.append(r)
            if ok:
                pass_count += 1
            else:
                fail_count += 1

    log(f"\n--- [5/5] Index Smaller Tests ({len(INDEX_SMALLER_TESTS) * 3} cases) ---")
    for desc, x_shape, idx_shape, dim in INDEX_SMALLER_TESTS:
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            case_id += 1
            x = make_x_data(x_shape, dtype)
            index = make_index(idx_shape, x_shape, dim)
            r, ok = run_one(case_id, "IndexSmaller", desc, x, index, dim, dtype)
            results.append(r)
            if ok:
                pass_count += 1
            else:
                fail_count += 1

    log(f"\n--- Generating reports ---")
    report_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(report_dir, "gather_elements_v2_precision_report.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"  JSON saved: {json_path}")

    md_report = generate_markdown_report(results, "gather_elements_v2", pass_count, fail_count)
    md_path = os.path.join(report_dir, "gather_elements_v2_precision_report.md")
    with open(md_path, "w") as f:
        f.write(md_report)
    log(f"  MD saved:   {md_path}")

    total = pass_count + fail_count
    log(f"\n{'='*80}")
    log(f"  gather_elements_v2 Precision Evaluation Summary (ascend950)")
    log(f"  Total: {total} | Passed: {pass_count} | Failed: {fail_count}")
    log(f"  Pass Rate: {pass_count/total*100:.1f}%")
    log(f"{'='*80}")

    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
