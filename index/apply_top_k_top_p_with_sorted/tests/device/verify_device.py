#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
#
# Device verification for ops-nn ApplyTopKTopPWithSorted (aclnnApplyTopKTopP) on Ascend 310P.
# Golden = the same reference as vllm-ascend's test_apply_top_k_top_p_custom.py (cpu_op_exec).
# Drives the compiled ./run_apply_top_k_top_p binary (aclnnApplyTopKTopP) case-by-case,
# then compares with assert_output_close. Unlike the vllm python test (which hits
# vllm's _C_ascend binding), this exercises the ops-nn operator directly.
import os
import subprocess
import sys
import numpy as np

RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_apply_top_k_top_p")


# ---- golden (identical to vllm cpu_op_exec) --------------------------------
def cpu_op_exec(logits, p, k):
    import torch
    logits = torch.from_numpy(logits.astype(np.float32))
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False, stable=True)
    if k is not None:
        kk = torch.minimum(torch.from_numpy(k.astype(np.int64)),
                           torch.tensor(logits.size(-1)))
        top_k_mask_idx = logits_sort.size(1) - kk
        top_k_threshold = logits_sort.gather(1, top_k_mask_idx.unsqueeze(dim=1))
        logits_sort.masked_fill_(logits_sort < top_k_threshold, -float("inf"))
    if p is not None:
        probs_sort = logits_sort.to(torch.float32).softmax(dim=-1)
        probs_sum = probs_sort.cumsum(dim=-1)
        top_p_mask = probs_sum <= 1 - torch.from_numpy(p.astype(np.float32)).unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))
    out = torch.empty_like(logits_sort).scatter_(dim=-1, index=logits_idx, src=logits_sort)
    return out.numpy()


def assert_output_close(out_cpu, out_npu, rtol=1e-3, atol=1e-3, max_mismatch_ratio=0.003):
    mask_cpu = np.isinf(out_cpu) & (out_cpu < 0)
    mask_npu = np.isinf(out_npu) & (out_npu < 0)
    mismatch = np.logical_xor(mask_cpu, mask_npu)
    ratio = mismatch.sum() / out_cpu.size
    if ratio > max_mismatch_ratio:
        return False, f"mask mismatch ratio {ratio:.5f} ({int(mismatch.sum())}/{out_cpu.size})"
    valid = (~mask_cpu) & (~mask_npu)
    if valid.any():
        a = out_cpu[valid].astype(np.float32)
        b = out_npu[valid].astype(np.float32)
        if not np.allclose(a, b, rtol=rtol, atol=atol):
            diff = np.max(np.abs(a - b))
            return False, f"value mismatch max_abs_diff={diff:.5f}"
    return True, f"mask_mismatch={ratio:.5f}"


def run_case(name, batch, vocab, dtype, p_val, k_val):
    np_dt = np.float16 if dtype == "fp16" else np.float32
    logits = np.random.uniform(-5, 5, [batch, vocab]).astype(np_dt)
    p = np.full([batch], p_val, dtype=np_dt) if p_val is not None else None
    k = np.full([batch], k_val, dtype=np.int32) if k_val is not None else None

    logits.tofile("logits.bin")
    if p is not None:
        p.tofile("p.bin")
    if k is not None:
        k.tofile("k.bin")

    cmd = [RUNNER, str(batch), str(vocab), dtype, "1" if p is not None else "0",
           "1" if k is not None else "0"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[FAIL] {name}: runner rc={r.returncode} {r.stdout.strip()} {r.stderr.strip()}")
        return False

    out_npu = np.fromfile("out.bin", dtype=np_dt).reshape(batch, vocab).astype(np.float32)
    golden = cpu_op_exec(logits, p, k)
    max_mm = 0.003 if dtype == "fp16" else 0.002
    ok, msg = assert_output_close(golden, out_npu, max_mismatch_ratio=max_mm)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
    return ok


def main():
    np.random.seed(0)
    cases = [
        # name, batch, vocab, dtype, p, k
        ("combined_fp32",      8,  15206, "fp32", 0.9,  200),
        ("combined_large",     32, 152064, "fp32", 0.99, 1024),
        ("topk_only_fp32",     16, 15206, "fp32", None, 50),
        ("topp_only_fp32",     8,  15206, "fp32", 0.9,  None),
        # 310P-specific paths: batch<coreNum triggers vocab-split scatter
        ("topp_batch1",        1,  15206, "fp32", 0.9,  None),
        ("topp_batch2",        2,  15206, "fp32", 0.5,  None),
        ("topp_batch4",        4,  152064, "fp32", 0.99, None),
        # fp16 + unaligned vocab exercises needBack cumsum writes
        ("topp_fp16_unalign",  4,  15206, "fp16", 0.9,  None),
        ("combined_fp16",      8,  15206, "fp16", 0.9,  200),
    ]
    passed = 0
    for c in cases:
        if run_case(*c):
            passed += 1
    print(f"\n=== {passed}/{len(cases)} cases passed ===")
    sys.exit(0 if passed == len(cases) else 1)


if __name__ == "__main__":
    main()
