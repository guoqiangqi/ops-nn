#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# gen_data.py — 穿刺输入数据生成（高性能模式，bf16 × int64）
#  - input/weight：fp32 随机 → bf16（就近舍入）落盘；input 附 K 维零填充行（paddedBt，wgrad B 小 K 越界读安全）
#  - softmaxOptional：合法概率分布（行 softmax），FP32 —— 高性能模式按值直通消费
#  - grad：FP32 随机；targetMask：uint8 LSB-first 位图（bit=1 ⟺ 越出本卡分片，尾部 padding bit 置 1）
#  - maskedTarget：int64（范围内随机 [0,v)，越界为 0）
import argparse
import os

import numpy as np

# case → (bt, v, h)
CASES = {
    "normal": (64, 512, 256),   # 正常 shape（GEMM 友好，多核切分）
    "l0": (8, 128, 4),          # 主线 L0 基础 shape（wgrad K=8 小 K / dgrad N=4 小 N）
    "bt1": (1, 128, 4),         # BT=1 单 token（wgrad K=1 极端小 K）
}


def to_bf16_bits(x):
    """fp32 → bf16 bit 模式（round-to-nearest-even）"""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))
    return (u >> 16).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(CASES.keys()))
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seed", type=int, default=20261120)
    args = ap.parse_args()

    bt, v, h = CASES[args.case]
    padded_bt = ((bt + 127) // 128) * 128
    rng = np.random.default_rng(args.seed + bt * 7 + v * 3 + h)

    x = rng.normal(0.0, 0.5, size=(bt, h)).astype(np.float32)
    w = rng.normal(0.0, 0.5, size=(v, h)).astype(np.float32)
    logits = rng.normal(0.0, 4.0, size=(bt, v)).astype(np.float32)
    sm = np.exp(logits - logits.max(axis=1, keepdims=True))
    sm = (sm / sm.sum(axis=1, keepdims=True)).astype(np.float32)
    grad = rng.normal(0.0, 1.0, size=bt).astype(np.float32)

    # targetMask：~30% 越界（bit=1）；LSB-first 打包；尾部 padding bit 置 1（REQUIREMENTS §11）
    out_of_range = rng.random(bt) < 0.3
    mb = (bt + 7) // 8
    mask_bytes = np.zeros(mb, dtype=np.uint8)
    for i in range(bt):
        if out_of_range[i]:
            mask_bytes[i >> 3] |= np.uint8(1 << (i & 7))
    for i in range(bt, mb * 8):  # padding bit 置 1（算子仅读前 BT 个 bit）
        mask_bytes[i >> 3] |= np.uint8(1 << (i & 7))
    # maskedTarget：范围内随机局部索引，越界为 0
    idx = np.where(out_of_range, 0, rng.integers(0, v, size=bt)).astype(np.int64)

    inp = os.path.join(args.dir, "input")
    os.makedirs(inp, exist_ok=True)

    x_pad = np.zeros((padded_bt, h), dtype=np.uint16)
    x_pad[:bt] = to_bf16_bits(x)
    x_pad.tofile(os.path.join(inp, "input.bin"))  # K 零填充行（wgrad B 越界读安全 + 零贡献）
    to_bf16_bits(w).tofile(os.path.join(inp, "weight.bin"))
    sm.tofile(os.path.join(inp, "softmax.bin"))
    grad.tofile(os.path.join(inp, "grad.bin"))
    mask_bytes.tofile(os.path.join(inp, "targetmask.bin"))
    idx.tofile(os.path.join(inp, "maskedtarget.bin"))
    with open(os.path.join(inp, "params.txt"), "w") as f:
        f.write(f"{bt} {v} {h} {mb}\n")

    print(f"[gen] case={args.case} bt={bt} v={v} h={h} maskBytes={mb} paddedBt={padded_bt} "
          f"outOfRange={int(out_of_range.sum())}/{bt}")


if __name__ == "__main__":
    main()
