#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# verify_result.py — NPU 输出 vs CPU FP64 golden 精度验证
#  bf16 容差（spec.yaml numerical_tolerance.per_dtype.bfloat16 / REQUIREMENTS §4.5）：
#    逐元素 |actual−golden| ≤ atol + rtol*|golden|，rtol=atol=1.5625e-2（2^-6）
#    required_matched_ratio ≥ 0.99，max_abs_error ≤ 1.0；两输出（inputGradOut/weightGradOut）均须通过
import argparse
import os
import sys

import numpy as np

RTOL = 1.5625e-2
ATOL = 1.5625e-2
REQUIRED_RATIO = 0.99
MAX_ABS_LIMIT = 1.0


def bf16_bits_to_f64(path, count):
    b = np.fromfile(path, dtype=np.uint16, count=count)
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)


def check(name, actual, golden):
    err = np.abs(actual - golden)
    thr = ATOL + RTOL * np.abs(golden)
    ratio = float((err <= thr).mean())
    max_abs = float(err.max())
    ok = (ratio >= REQUIRED_RATIO) and (max_abs <= MAX_ABS_LIMIT)
    print(f"[verify] {name}: matched_ratio={ratio:.6f} (>= {REQUIRED_RATIO}) "
          f"max_abs_error={max_abs:.6e} (<= {MAX_ABS_LIMIT}) -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.dir, "input", "params.txt")) as f:
        bt, v, h, _ = (int(t) for t in f.read().split())

    act_ig = bf16_bits_to_f64(os.path.join(args.dir, "output", "inputgrad.bin"), bt * h)
    gold_ig = np.fromfile(os.path.join(args.dir, "golden_ig.bin"), dtype=np.float64, count=bt * h)
    act_wg = bf16_bits_to_f64(os.path.join(args.dir, "output", "weightgrad.bin"), v * h)
    gold_wg = np.fromfile(os.path.join(args.dir, "golden_wg.bin"), dtype=np.float64, count=v * h)

    ok = check("inputGradOut [bt,h]", act_ig, gold_ig)
    ok = check("weightGradOut [v,h]", act_wg, gold_wg) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
