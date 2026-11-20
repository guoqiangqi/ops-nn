#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# verify_result.py — probe_regbase_vector 穿刺验证
#   correct <caseDir> <outDir>        ：A/B1/B2 三输出 vs golden（spec fp16 混合容差）
#                                       + A vs B1 bitwise + A vs B2 容差/差异统计
#   perf    <inDir>  <outDir>         ：性能 case 代表 tile 三输出 vs 现算 golden + B2 最大 tile 校验
#   gemmdet <outDir>                  ：GEMM 确定性双跑 md5 一致性
#
# 容差口径（spec.yaml numerical_tolerance.float16）：
#   逐元素 |actual−golden| ≤ atol+rtol·|golden|（atol=rtol=1.953125e-3=2^-9），
#   required_matched_ratio=0.99，max_abs_error_limit=0.1

import os
import sys
import hashlib
import numpy as np

RTOL = 1.953125e-3
ATOL = 1.953125e-3
RATIO_REQ = 0.99
MAX_ABS_LIMIT = 0.1


def check(name, actual, golden):
    """混合容差判定，返回 (pass, matched_ratio, max_abs, max_rel_viol)"""
    a = actual.astype(np.float32)
    g = golden.astype(np.float32)
    diff = np.abs(a - g)
    tol = ATOL + RTOL * np.abs(g)
    matched = (diff <= tol)
    ratio = float(matched.mean())
    max_abs = float(diff.max())
    ok = (ratio >= RATIO_REQ) and (max_abs <= MAX_ABS_LIMIT)
    print(f"  [{name}] matched_ratio={ratio:.6f} max_abs={max_abs:.6e} -> {'PASS' if ok else 'FAIL'}")
    return ok, ratio, max_abs


def verify_correct(case_dir, out_dir):
    with open(os.path.join(case_dir, "input", "params.txt")) as f:
        bt, v, h, mb = map(int, f.read().split())
    golden = np.fromfile(os.path.join(case_dir, "golden_u_f16.bin"), dtype=np.float16)
    assert golden.size == bt * v, f"golden size {golden.size} != {bt*v}"
    print(f"[verify][correct] bt={bt} v={v} h={h}")
    all_ok = True
    arrs = {}
    for name, f16 in (("A(MemBase)", "u_a_f16.bin"), ("B1(RegBase-same)", "u_b1_f16.bin"),
                      ("B2(RegBase-fused)", "u_b2_f16.bin")):
        path = os.path.join(out_dir, f16)
        if not os.path.exists(path):
            print(f"  [{name}] MISSING {f16}")
            all_ok = False
            continue
        arr = np.fromfile(path, dtype=np.float16)
        assert arr.size == bt * v
        ok, _, _ = check(name, arr, golden)
        all_ok = all_ok and ok
        arrs[name] = arr
    # A vs B1 bitwise（同构数值链预期 bitwise 一致）
    if "A(MemBase)" in arrs and "B1(RegBase-same)" in arrs:
        same = bool(np.array_equal(arrs["A(MemBase)"].view(np.uint16), arrs["B1(RegBase-same)"].view(np.uint16)))
        ndiff = int((arrs["A(MemBase)"].view(np.uint16) != arrs["B1(RegBase-same)"].view(np.uint16)).sum())
        print(f"  [A vs B1] bitwise_identical={same} diff_elems={ndiff}")
        all_ok = all_ok and same
    # A vs B2 容差 + 差异位置统计（one-hot 位置 rint(P·g)−1 vs rint(P·g−1) 至多 1 ULP）
    if "A(MemBase)" in arrs and "B2(RegBase-fused)" in arrs:
        ok, ratio, max_abs = check("A vs B2", arrs["B2(RegBase-fused)"], arrs["A(MemBase)"])
        ndiff = int((arrs["A(MemBase)"].view(np.uint16) != arrs["B2(RegBase-fused)"].view(np.uint16)).sum())
        print(f"  [A vs B2] diff_elems={ndiff} / {arrs['A(MemBase)'].size} "
              f"({100.0 * ndiff / arrs['A(MemBase)'].size:.4f}%)")
        all_ok = all_ok and ok
    return all_ok


def calc_golden_perf(in_dir, bt, v):
    """性能 case golden U 现算（分块；FP32 链 → fp16 RNE）"""
    grad = np.fromfile(os.path.join(in_dir, "input", "grad_f32.bin"), dtype=np.float32)
    idx = np.fromfile(os.path.join(in_dir, "input", "masked_target_i64.bin"), dtype=np.int64)
    mask = np.fromfile(os.path.join(in_dir, "input", "target_mask_u8.bin"), dtype=np.uint8)
    bits = np.unpackbits(mask, bitorder="little")[:bt].astype(np.float32)
    upd = 1.0 - bits
    rows_per_chunk = 1024
    sp = os.path.join(in_dir, "input", "softmax_f32.bin")
    total = bt * v
    softmax = np.memmap(sp, dtype=np.float32, mode="r", shape=(bt, v))
    out = np.empty((bt, v), dtype=np.float16)
    for r0 in range(0, bt, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, bt)
        p = np.array(softmax[r0:r1], dtype=np.float32)
        u = p * grad[r0:r1, None]
        cols = idx[r0:r1]
        m = upd[r0:r1] != 0.0
        if m.any():
            u[np.where(m)[0], cols[m]] -= upd[r0:r1][m]
        out[r0:r1] = u.astype(np.float16)
    return out


def verify_perf(in_dir, out_dir):
    with open(os.path.join(in_dir, "input", "params.txt")) as f:
        bt, v, h, mb = map(int, f.read().split())
    print(f"[verify][perf] bt={bt} v={v} h={h}（golden 现算，分块）")
    golden = calc_golden_perf(in_dir, bt, v)
    all_ok = True
    arrs = {}
    for name, f16 in (("A(MemBase)", "u_a_def_f16.bin"), ("B1(RegBase-same)", "u_b1_def_f16.bin"),
                      ("B2(RegBase-fused)", "u_b2_def_f16.bin"), ("B2-best(16x2048)", "u_b2_best_f16.bin")):
        path = os.path.join(out_dir, f16)
        if not os.path.exists(path):
            print(f"  [{name}] MISSING {f16}")
            all_ok = False
            continue
        arr = np.fromfile(path, dtype=np.float16).reshape(bt, v)
        ok, _, _ = check(name, arr, golden)
        all_ok = all_ok and ok
        arrs[name] = arr
    if "A(MemBase)" in arrs and "B1(RegBase-same)" in arrs:
        same = bool(np.array_equal(arrs["A(MemBase)"].view(np.uint16), arrs["B1(RegBase-same)"].view(np.uint16)))
        print(f"  [A vs B1] bitwise_identical={same}")
        all_ok = all_ok and same
    if "A(MemBase)" in arrs and "B2(RegBase-fused)" in arrs:
        ndiff = int((arrs["A(MemBase)"].view(np.uint16) != arrs["B2(RegBase-fused)"].view(np.uint16)).sum())
        print(f"  [A vs B2] diff_elems={ndiff} / {bt * v} ({100.0 * ndiff / (bt * v):.4f}%)")
    return all_ok


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_gemmdet(out_dir):
    p1 = os.path.join(out_dir, "ig_run1_f16.bin")
    p2 = os.path.join(out_dir, "ig_run2_f16.bin")
    if not (os.path.exists(p1) and os.path.exists(p2)):
        print("[verify][gemmdet] MISSING run dumps")
        return False
    m1, m2 = md5_file(p1), md5_file(p2)
    same = m1 == m2
    print(f"[verify][gemmdet] run1={m1} run2={m2} -> {'PASS' if same else 'FAIL'}")
    return same


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: verify_result.py <correct|perf|gemmdet> <dir1> [dir2]")
        sys.exit(1)
    mode = sys.argv[1]
    ok = False
    if mode == "correct" and len(sys.argv) >= 4:
        ok = verify_correct(sys.argv[2], sys.argv[3])
    elif mode == "perf" and len(sys.argv) >= 4:
        ok = verify_perf(sys.argv[2], sys.argv[3])
    elif mode == "gemmdet" and len(sys.argv) >= 3:
        ok = verify_gemmdet(sys.argv[2])
    else:
        print("bad args")
        sys.exit(1)
    print(f"[verify] {mode} TOTAL: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 2)
