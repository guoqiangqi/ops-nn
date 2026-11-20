#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# golden.py — CPU golden（FP64，按 spec.yaml math_semantics.formula 高性能模式口径）
#  高性能模式：P = softmaxOptional 按值直通（不再归一化）
#  maskBit[i] = targetMask LSB-first 解包（仅前 BT 个 bit）
#  U[i,j] = P[i,j]*grad[i] − 1{j==maskedTarget[i]}*(1−maskBit[i])
#  inputGradOut = U·weight ；weightGradOut = U^T·input        （全程 FP64，仅最后落盘）
import argparse
import os

import numpy as np


def bf16_bits_to_f64(path, count):
    b = np.fromfile(path, dtype=np.uint16, count=count)
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    inp = os.path.join(args.dir, "input")
    with open(os.path.join(inp, "params.txt")) as f:
        bt, v, h, mb = (int(t) for t in f.read().split())
    padded_bt = ((bt + 127) // 128) * 128

    x = bf16_bits_to_f64(os.path.join(inp, "input.bin"), padded_bt * h)[: bt * h].reshape(bt, h)
    w = bf16_bits_to_f64(os.path.join(inp, "weight.bin"), v * h).reshape(v, h)
    p = np.fromfile(os.path.join(inp, "softmax.bin"), dtype=np.float32, count=bt * v).astype(np.float64).reshape(bt, v)
    g = np.fromfile(os.path.join(inp, "grad.bin"), dtype=np.float32, count=bt).astype(np.float64)
    mask = np.fromfile(os.path.join(inp, "targetmask.bin"), dtype=np.uint8, count=mb)
    idx = np.fromfile(os.path.join(inp, "maskedtarget.bin"), dtype=np.int64, count=bt)

    bits = np.zeros(bt, dtype=np.float64)
    for i in range(bt):
        bits[i] = float((int(mask[i >> 3]) >> (i & 7)) & 1)
    upd = 1.0 - bits  # 范围内(bit=0)=1 → one-hot 减 1；越界(bit=1)=0 → 不减

    u = p * g[:, None]
    u[np.arange(bt), idx] -= upd  # one-hot 散射减（越界样本 upd=0，减 0 无作用）

    ig = u @ w          # inputGradOut [bt,h]（FP64）
    wg = u.T @ x        # weightGradOut [v,h]（FP64）

    ig.astype(np.float64).tofile(os.path.join(args.dir, "golden_ig.bin"))
    wg.astype(np.float64).tofile(os.path.join(args.dir, "golden_wg.bin"))
    print(f"[golden] bt={bt} v={v} h={h} | U range=[{u.min():.4f},{u.max():.4f}] "
          f"| ig range=[{ig.min():.4f},{ig.max():.4f}] | wg range=[{wg.min():.4f},{wg.max():.4f}]")


if __name__ == "__main__":
    main()
