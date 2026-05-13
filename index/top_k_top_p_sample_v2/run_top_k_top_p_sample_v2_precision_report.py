#!/usr/bin/env python3
"""
Precision evaluation for top_k_top_p_sample_v2 operator on ascend950.
Uses torch.ops.custom_ops.top_k_top_p_sample_v2 interface (aclnn).

调用链路:
  torch.ops.custom_ops.top_k_top_p_sample_v2(logits, topK, topP, ...)
    -> aclnnTopKTopPSampleV2GetWorkspaceSize(...)
    -> CalTopKTopPSampleV2() -> 950 (RegBase): top_k_top_p_sample_v2_apt kernel

算子功能: TopK-TopP-MinP-Sample 联合采样。
  输入 logits [batch, voc_size]，逐 batch 进行 topK -> softmax -> topP -> argmax。

CPU 参考: 标准模式下返回 argmax(logits, dim=-1)（softmax 保持单调性，max 始终保留）。
"""

import os
import sys
import json
import torch
import torch_npu
import numpy as np
from collections import defaultdict

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
os.environ.setdefault('ASCEND_CUSTOM_OPP_PATH',
                      os.path.join(_PROJECT_ROOT, 'build_out', 'install', 'packages', 'vendors'))
torch.ops.load_library(os.path.join(_SCRIPT_DIR, 'pytorch', 'build', 'libcustom_ops_tktpsv2.so'))

device = torch.device("npu:0")

SUPPORTED_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

DTYPE_NAMES = {
    torch.float32:       "float32",
    torch.float16:       "float16",
    torch.bfloat16:      "bfloat16",
    torch.int64:         "int64",
}

THRESHOLD = {
    torch.float32:       2**-13,
    torch.float16:       2**-10,
    torch.bfloat16:      2**-7,
}

TEST_SHAPES = [
    ("1D", "bs=1_voc=64",   (1, 64)),
    ("1D", "bs=1_voc=128",  (1, 128)),
    ("1D", "bs=1_voc=256",  (1, 256)),
    ("2D", "bs=2_voc=512",  (2, 512)),
    ("2D", "bs=4_voc=256",  (4, 256)),
    ("2D", "bs=8_voc=128",  (8, 128)),
    ("2D", "bs=16_voc=64",  (16, 64)),
    ("2D", "bs=32_voc=32",  (32, 32)),
    ("3D", "bs=8_voc=256",  (8, 256)),
    ("3D", "bs=4_voc=1024", (4, 1024)),
]

SCENARIOS = [
    ("topK=3",        3,    1.0,  True),
    ("topK=5",        5,    1.0,  True),
    ("topK=10",       10,   1.0,  True),
    ("topK=3_topP=0.9", 3,  0.9,  True),
    ("topK=5_topP=0.8", 5,  0.8,  True),
    ("topK=1_topP=0.0", 1,  0.0,  True),
    ("topK=8_topP=0.95", 8, 0.95, True),
    ("topP_only_0.9", 0,   0.9,  False),
    ("topP_only_0.6", 0,   0.6,  False),
]

BOUNDARY_VALUES = [
    ("topK=1_topP=1.0", 1, 1.0),
    ("topK=16_topP=1.0", 16, 1.0),
    ("topK=1_topP=0.0", 1, 0.0),
    ("topK=0_topP=0.5", 0, 0.5),
]

TOTAL_CASES = len(TEST_SHAPES) * len(SCENARIOS) * len(SUPPORTED_DTYPES) + \
              len(BOUNDARY_VALUES) * len(SUPPORTED_DTYPES)
NUM_STAGES = 3


def log(msg):
    print(msg, flush=True)


def npu_call(logits_fp, topK, topP, inputIsLogits=True):
    idx, kp_select, idx_out, sort_masked = torch.ops.custom_ops.top_k_top_p_sample_v2(
        logits_fp, topK, topP,
        eps=1e-8, isNeedLogits=False, topKGuess=32, ksMax=1024,
        inputIsLogits=inputIsLogits, isNeedSampleResult=False)
    return idx


def cpu_ref_exact(logits_npu, top_k_tensor, top_p_tensor, dtype,
                  input_is_logits=True, ks_max=1024, top_k_guess=32):
    """
    Exact CPU reference following the kernel business logic step-by-step.

    Matches TopKTopPSampleV2Kernel::Process() in arch35/top_k_top_p_sample_v2.h
    Standard mode: isNeedSampleResult=false, no q, no minPs, no isNeedLogits.
    """
    batch, voc_size = logits_npu.shape
    logits = logits_npu.cpu().float()
    result = torch.zeros(batch, dtype=torch.int64)

    for row_id in range(batch):
        logits_row = logits[row_id]
        k = int(top_k_tensor[row_id].item())
        fp32_p = float(top_p_tensor[row_id].item())

        # Step 1: cast topK/topP (already done in caller)
        do_topk_sample = (k > 0 and k <= min(voc_size, ks_max))
        do_topp_sample = (fp32_p > 0.0 and fp32_p < 1.0)  # TOPP_MAX = 1.0

        max_value = 0.0
        max_index = 0

        # ----- Branch A: doTopKSample || fp32P <= 0 -----
        if do_topk_sample or fp32_p <= 0:
            k_count = k if do_topk_sample else 1

            # TopKLoopProcess — 等价于：对整个 row 降序排序，取前 k_count
            sorted_indices = torch.argsort(logits_row, descending=True, stable=True)
            topk_values = logits_row[sorted_indices[:k_count]].float()
            topk_indices = sorted_indices[:k_count].to(torch.int32)

            max_value = float(topk_values[0])
            max_index = int(topk_indices[0])
            # oriMaxValue = max_value (used for minP, not relevant here)

            # If inputIsLogits: SoftMaxCompute(kCount, localValueRs, maxValue)
            #   sampleLogitsLocal = exp(topk_values - max_value) / sum(exp(...))
            if input_is_logits:
                shifted = topk_values - max_value
                exp_vals = torch.exp(shifted)
                softmax_vals = exp_vals / (exp_vals.sum() + 1e-7)
                max_value = float(softmax_vals[0])
            else:
                softmax_vals = topk_values

            # If doTopKSample && doTopPSample: TopPCompute(sampleLogitsLocal, kCount, fp32P)
            if do_topk_sample and do_topp_sample:
                cumsum = 0.0
                for idx in range(k_count):
                    cumsum += float(softmax_vals[idx])
                    if cumsum >= fp32_p:
                        break
                # After TopPCompute: maxValue = sampleLogitsLocal.GetValue(0)
                max_value = float(softmax_vals[0])
                max_index = int(topk_indices[0])

        # ----- Branch B: !doTopKSample && !doTopPSample (softmax-argmax on full row) -----
        elif not do_topp_sample:
            # GetRowMaxandIndex -> maxValue = row max, maxIndex = argmax
            # Full row SoftMaxFstCompute + SoftMaxFullCompute (done internally)
            if input_is_logits:
                row_max = float(logits_row.max())
                shifted = logits_row - row_max
                exp_vals = torch.exp(shifted)
                softmax_full = exp_vals / (exp_vals.sum() + 1e-7)
                max_value = float(softmax_full.max())
                max_index = int(torch.argmax(softmax_full))
            else:
                max_value = float(logits_row.max())
                max_index = int(torch.argmax(logits_row))

        # ----- Branch C: !doTopKSample && doTopPSample (doGuessTopK) -----
        else:
            k_count = min(top_k_guess, voc_size)
            if_find = 0

            if input_is_logits:
                # LogitsCast (already float here), then TopKLoopProcess
                sorted_indices = torch.argsort(logits_row, descending=True, stable=True)
                guess_values = logits_row[sorted_indices[:k_count]].float()
                guess_indices = sorted_indices[:k_count].to(torch.int32)

                guess_max = float(guess_values[0])

                # SoftMaxFstCompute + SoftMaxComputeLocal
                row_shifted = logits_row - guess_max
                row_exp = torch.exp(row_shifted)
                reduce_sum_max = float(row_exp.sum())
                # SoftMaxComputeLocal
                guess_shifted = guess_values - guess_max
                guess_exp = torch.exp(guess_shifted)
                guess_softmax = guess_exp / (reduce_sum_max + 1e-7)

                # TopPCompute
                cumsum = 0.0
                for idx in range(k_count):
                    cumsum += float(guess_softmax[idx])
                    if cumsum >= fp32_p:
                        if_find = 1
                        break
                if cumsum < fp32_p:
                    if_find = 0

                max_value = float(guess_softmax[0])
                max_index = int(guess_indices[0])
            else:
                sorted_indices = torch.argsort(logits_row, descending=True, stable=True)
                guess_values = logits_row[sorted_indices[:k_count]].float()
                guess_indices = sorted_indices[:k_count].to(torch.int32)

                # TopPCompute directly on values
                cumsum = 0.0
                total = float(guess_values.sum())
                for idx in range(k_count):
                    cumsum += float(guess_values[idx])
                    if total > 0 and cumsum / total >= fp32_p:
                        if_find = 1
                        break
                if total == 0 or cumsum / total < fp32_p:
                    if_find = 0

                max_value = float(guess_values[0])
                max_index = int(guess_indices[0])

            if if_find == 0:
                # GuessKFailed — 全排序 fallback
                sorted_indices_full = torch.argsort(logits_row, descending=True, stable=True)
                max_value = float(logits_row[sorted_indices_full[0]])
                max_index = int(sorted_indices_full[0])

        result[row_id] = max_index

    return result


def compute_metrics_idx(npu_out, cpu_ref):
    npu_cpu = npu_out.cpu()
    diff = (npu_cpu.to(torch.int64) - cpu_ref.to(torch.int64)).abs()
    max_abs = diff.max().item()
    mean_abs = diff.float().mean().item()
    exact_match = (npu_cpu == cpu_ref).float().mean().item()
    return max_abs, mean_abs, exact_match


def run_one(case_id, cat, desc, logits, topK_val, topP_val, dtype):
    dtype_name = DTYPE_NAMES.get(dtype, str(dtype))
    batch = logits.shape[0]

    topK_tensor = torch.full((batch,), topK_val, device=device, dtype=torch.int32)
    topP_tensor = torch.full((batch,), topP_val, device=device, dtype=dtype)

    try:
        npu_result = npu_call(logits, topK_tensor, topP_tensor)
        cpu_ref = cpu_ref_exact(logits, topK_tensor.cpu(), topP_tensor.cpu(), dtype)
        max_abs, mean_abs, exact_match = compute_metrics_idx(npu_result, cpu_ref)
        passed = (max_abs == 0)
    except Exception as e:
        max_abs = mean_abs = -1.0
        exact_match = -1.0
        passed = False
        log(f"  [CASE {case_id:02d}] ERROR: {e}")

    status = "PASS" if passed else "FAIL"
    shape_list = list(logits.shape)
    log(f"  [{status}] Case {case_id:02d}/{TOTAL_CASES} {cat}/{desc} | shape={shape_list} "
        f"dtype={dtype_name} topK={topK_val} topP={topP_val} "
        f"| MaxAbsErr={max_abs:.0f} ExactMatch={exact_match:.4f}")

    return {
        "case_id": case_id,
        "category": cat,
        "description": desc,
        "shape": str(shape_list),
        "dtype": dtype_name,
        "topK": topK_val,
        "topP": topP_val,
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "exact_match": exact_match,
        "passed": passed,
    }, passed


CATEGORY_DISPLAY_ORDER = ["1D", "2D", "3D", "Boundary", "Determinism"]


def generate_markdown_report(results, op_name, pass_count, fail_count):
    total = pass_count + fail_count
    pass_rate = f"{pass_count/total*100:.1f}" if total > 0 else "0.0"

    lines = []
    lines.append(f"# {op_name} 精度验证报告（ascend950）")
    lines.append("")
    lines.append(f"**测试平台**: Ascend 950")
    lines.append(f"**调用接口**: aclnn (torch.ops.custom_ops)")
    lines.append(f"**精度标准**: logitsSelectIdx 精确匹配 (MaxAbsErr=0)")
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
    lines.append("## 精度标准")
    lines.append("")
    lines.append("logitsSelectIdx (INT64): MaxAbsErr = 0 (精确匹配)")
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
        lines.append("| # | 描述 | Shape | dtype | topK | topP | MaxAbsErr | ExactMatch | 结果 |")
        lines.append("|---|------|-------|-------|------|------|-----------|------------|------|")
        for r in cat_results:
            status = "OK" if r["passed"] else "FAIL"
            lines.append(f"| {r['case_id']:02d} | {r['description']} | {r['shape']} | {r['dtype']} | "
                        f"{r['topK']} | {r['topP']} | "
                        f"{r['max_abs_err']:.0f} | {r['exact_match']:.4f} | {status} |")
        lines.append("")

    lines.append("## 按 dtype 汇总")
    lines.append("")
    by_dtype = defaultdict(list)
    for r in results:
        by_dtype[r["dtype"]].append(r)
    lines.append("| dtype | 总数 | 通过 | 失败 | 通过率 |")
    lines.append("|-------|------|------|------|--------|")
    for dn in DTYPE_NAMES.values():
        dr = by_dtype.get(dn, [])
        if not dr:
            continue
        passed = sum(1 for r in dr if r["passed"])
        failed = len(dr) - passed
        rate = f"{passed/len(dr)*100:.1f}" if dr else "N/A"
        lines.append(f"| {dn} | {len(dr)} | {passed} | {failed} | {rate}% |")
    lines.append("")

    lines.append("## 关键发现")
    lines.append("")
    lines.append(f"1. 共测试 {total} 个用例，通过 {pass_count} 个，通过率 {pass_rate}%")
    lines.append("2. 算子支持 FP16/BF16/FP32 三种 logits 输入类型")
    lines.append("3. 测试覆盖 softmax-argmax、topK、topK+topP、topP-only 四种采样模式")
    if pass_count == total:
        lines.append("4. 所有用例 logitsSelectIdx 精确匹配 CPU argmax，算子精度验证通过")
    else:
        lines.append("4. 部分用例存在索引偏差，需进一步排查精度问题")
    lines.append("")

    return "\n".join(lines)


def main():
    log("=" * 70)
    log("top_k_top_p_sample_v2 Precision Evaluation (ascend950)")
    log("=" * 70)
    log(f"Total test cases: {TOTAL_CASES}")
    log(f"Test stages: {NUM_STAGES}")
    log("")

    results = []
    pass_count = 0
    fail_count = 0
    case_id = 0

    # Stage 1: Regular Shape Tests
    n_reg = len(TEST_SHAPES) * len(SCENARIOS) * len(SUPPORTED_DTYPES)
    log(f"--- [1/{NUM_STAGES}] Regular Shape Tests ({n_reg} cases) ---")
    for dtype in SUPPORTED_DTYPES:
        dtype_name = DTYPE_NAMES[dtype]
        for cat, desc, shape in TEST_SHAPES:
            try:
                logits = torch.randn(shape, dtype=torch.float32, device='cpu')
                logits = logits.to(dtype=dtype, device=device)
            except Exception as e:
                log(f"  Skip shape={shape} dtype={dtype_name}: {e}")
                continue
            assert not torch.isnan(logits).any(), "Input logits contains NaN!"

            for s_desc, topK_val, topP_val, _ in SCENARIOS:
                case_id += 1
                r, passed = run_one(case_id, cat, f"{desc}_{s_desc}", logits, topK_val, topP_val, dtype)
                results.append(r)
                if passed:
                    pass_count += 1
                else:
                    fail_count += 1
    log("")

    # Stage 2: Boundary Value Tests
    n_bdy = len(BOUNDARY_VALUES) * len(SUPPORTED_DTYPES)
    log(f"--- [2/{NUM_STAGES}] Boundary Value Tests ({n_bdy} cases) ---")
    boundary_shape = (32, 128)
    for dtype in SUPPORTED_DTYPES:
        dtype_name = DTYPE_NAMES[dtype]
        logits = torch.randn(boundary_shape, dtype=torch.float32, device='cpu')
        logits = logits.to(dtype=dtype, device=device)
        assert not torch.isnan(logits).any(), "Input logits contains NaN!"

        for desc, topK_val, topP_val in BOUNDARY_VALUES:
            case_id += 1
            r, passed = run_one(case_id, "Boundary", desc, logits, topK_val, topP_val, dtype)
            results.append(r)
            if passed:
                pass_count += 1
            else:
                fail_count += 1
    log("")

    # Stage 3: Determinism Test
    n_det = len(SUPPORTED_DTYPES)
    log(f"--- [3/{NUM_STAGES}] Determinism Tests ({n_det} cases) ---")
    det_shape = (8, 256)
    for dtype in SUPPORTED_DTYPES:
        dtype_name = DTYPE_NAMES[dtype]
        logits = torch.randn(det_shape, dtype=torch.float32, device='cpu')
        logits = logits.to(dtype=dtype, device=device)
        topK_t = torch.full((det_shape[0],), 5, device=device, dtype=torch.int32)
        topP_t = torch.full((det_shape[0],), 0.9, device=device, dtype=dtype)

        runs = []
        for run in range(3):
            idx = npu_call(logits, topK_t, topP_t)
            runs.append(idx.cpu().clone())

        all_match = all(torch.equal(runs[0], runs[i]) for i in range(1, len(runs)))
        case_id += 1
        passed = all_match
        status = "PASS" if passed else "FAIL"
        log(f"  [{status}] Case {case_id:02d}/{TOTAL_CASES} Determinism/3runs | "
            f"shape=list({det_shape}) dtype={dtype_name} | AllMatch={all_match}")

        results.append({
            "case_id": case_id,
            "category": "Determinism",
            "description": "3 runs consistency",
            "shape": str(list(det_shape)),
            "dtype": dtype_name,
            "topK": 5,
            "topP": 0.9,
            "max_abs_err": 0.0 if passed else -1.0,
            "mean_abs_err": 0.0,
            "exact_match": 1.0 if passed else 0.0,
            "passed": passed,
        })
        if passed:
            pass_count += 1
        else:
            fail_count += 1
    log("")

    # Summary
    log("=" * 70)
    log("Results Summary")
    log("=" * 70)
    log(f"  Total: {pass_count + fail_count}, Pass: {pass_count}, Fail: {fail_count}")
    log("")

    report_md = generate_markdown_report(results, "top_k_top_p_sample_v2", pass_count, fail_count)

    op_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(op_dir, "top_k_top_p_sample_v2_precision_report.json")
    md_path = os.path.join(op_dir, "top_k_top_p_sample_v2_precision_report.md")

    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    log(f"Report JSON saved to: {json_path}")

    with open(md_path, 'w') as f:
        f.write(report_md)
    log(f"Report MD saved to: {md_path}")

    log("")
    log(report_md)


if __name__ == "__main__":
    main()
