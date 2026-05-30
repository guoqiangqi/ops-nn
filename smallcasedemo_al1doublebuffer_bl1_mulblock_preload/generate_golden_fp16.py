#!/usr/bin/env python3
"""
Generate Conv2D FP16 golden (reference) — FP16 inputs, no scale.

- FMAP: float16, layout NCHW  -> shape [N, C_in, H, W]
- WEIGHT: float16, layout [C_out, C_in, K_h, K_w] (dense)
          -> also converted to FractalZ [K1, N1, N0, K0] for the kernel (K0=16)
- BIAS: float16, shape [C_out]  (real cout, no padding)

Reference math (PyTorch conv2d in FP32, output cast to FP16):
    out_fp16 = float16(conv2d(float32(fmap), float32(weight), bias=float32(bias)))

Usage:
    python generate_golden_fp16.py --out-dir ./input --case-idx 0

Depends: numpy, torch
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


K0_FP16 = 16
N0 = 16


def dense_weight_to_fractalz_fp16(weight: np.ndarray) -> np.ndarray:
    cout, cin, kh, kw = weight.shape
    cin_aligned = ((cin + K0_FP16 - 1) // K0_FP16) * K0_FP16
    cout_aligned = ((cout + N0 - 1) // N0) * N0
    cin1 = cin_aligned // K0_FP16
    n1 = cout_aligned // N0

    w = np.zeros((cout_aligned, cin_aligned, kh, kw), dtype=np.float16)
    w[:cout, :cin, :, :] = weight.astype(np.float16)

    out = w.reshape(cout_aligned, cin1, K0_FP16, kh, kw).transpose(1, 3, 4, 0, 2)
    nz = out.reshape(cin1 * kh * kw, n1, N0, K0_FP16)
    return nz.astype(np.float16)


def conv2d_fp16_torch(fmap, weight, bias,
                      stride_h, stride_w, pad_top, pad_bottom,
                      pad_left, pad_right, dil_h, dil_w):
    x = torch.from_numpy(fmap.astype(np.float32))
    w = torch.from_numpy(weight.astype(np.float32))
    b = torch.from_numpy(bias.astype(np.float32))

    if pad_left or pad_right or pad_top or pad_bottom:
        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))

    acc = F.conv2d(
        x, w, bias=b,
        stride=(stride_h, stride_w),
        dilation=(dil_h, dil_w),
        padding=0,
    )
    return acc.to(torch.float16).numpy()


def write_raw(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)


# Case definitions matching kCaseParamsFp16 in conv2d_tiling.h
CASES = {
    0: {"batch": 1, "cin": 128, "cout": 256, "hin": 44, "win": 80, "kh": 1, "kw": 1,
        "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
        "dilation_h": 1, "dilation_w": 1},
    1: {"batch": 1, "cin": 128, "cout": 64, "hin": 48, "win": 40, "kh": 1, "kw": 1,
        "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
        "dilation_h": 1, "dilation_w": 1},
    2: {"batch": 1, "cin": 128, "cout": 128, "hin": 88, "win": 160, "kh": 1, "kw": 1,
        "stride_h": 2, "stride_w": 2, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
        "dilation_h": 1, "dilation_w": 1},
    3: {"batch": 1, "cin": 256, "cout": 512, "hin": 22, "win": 40, "kh": 1, "kw": 1,
        "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
        "dilation_h": 1, "dilation_w": 1},
    4: {"batch": 1, "cin": 256, "cout": 256, "hin": 44, "win": 80, "kh": 1, "kw": 1,
        "stride_h": 2, "stride_w": 2, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
        "dilation_h": 1, "dilation_w": 1},
    5: {"batch": 4, "cin": 256, "cout": 256, "hin": 32, "win": 48, "kh": 1, "kw": 1,
        "stride_h": 2, "stride_w": 2, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
        "dilation_h": 1, "dilation_w": 1},
}


def main() -> None:
    p = argparse.ArgumentParser(description="Conv2D FP16 golden generator")
    p.add_argument("--out-dir", type=str, default="./input", help="Output directory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--case-idx", type=int, default=0)
    args = p.parse_args()

    if args.case_idx not in CASES:
        p.error(f"Case index must be one of {sorted(CASES.keys())}, got {args.case_idx}")

    c = CASES[args.case_idx]
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir).resolve()

    batch, cin, cout = c["batch"], c["cin"], c["cout"]
    hin, win, kh, kw = c["hin"], c["win"], c["kh"], c["kw"]

    fmap = rng.normal(scale=0.5, size=(batch, cin, hin, win)).astype(np.float16)
    weight = rng.normal(scale=0.1, size=(cout, cin, kh, kw)).astype(np.float16)
    bias = rng.normal(scale=0.1, size=(cout,)).astype(np.float16)

    weight_nz = dense_weight_to_fractalz_fp16(weight)

    out_fp16 = conv2d_fp16_torch(
        fmap, weight, bias,
        stride_h=c["stride_h"], stride_w=c["stride_w"],
        pad_top=c["pad_top"], pad_bottom=c["pad_bottom"],
        pad_left=c["pad_left"], pad_right=c["pad_right"],
        dil_h=c["dilation_h"], dil_w=c["dilation_w"],
    )

    hout, wout = out_fp16.shape[2], out_fp16.shape[3]

    meta = {
        "layout_notes": {
            "fmap": "NCHW float16 -> x.bin",
            "weight": "FractalZ [K1,N1,N0,K0] float16 (K0=16) -> filter.bin",
            "bias": "[cout] float16 -> bias.bin",
            "output": "NCHW float16 -> golden_out_fp16.bin",
        },
        "shapes": {
            "fmap_nchw": [batch, cin, hin, win],
            "weight_dense": [cout, cin, kh, kw],
            "weight_fractalz": list(weight_nz.shape),
            "bias": [int(cout)],
            "out_nchw": [batch, cout, hout, wout],
        },
        "conv": {
            "stride_h": c["stride_h"], "stride_w": c["stride_w"],
            "pad_top": c["pad_top"], "pad_bottom": c["pad_bottom"],
            "pad_left": c["pad_left"], "pad_right": c["pad_right"],
            "dilation_h": c["dilation_h"], "dilation_w": c["dilation_w"],
        },
        "mode": "FP16->FP16 (no scale)",
        "golden_backend": "torch.conv2d (FP32 compute, FP16 output)",
        "seed": args.seed,
        "case_idx": args.case_idx,
    }

    write_raw(out_dir / "x.bin", fmap)
    write_raw(out_dir / "filter.bin", weight_nz)
    write_raw(out_dir / "bias.bin", bias)
    write_raw(out_dir / "golden_out_fp16.bin", out_fp16)
    write_raw(out_dir / "golden_out_fp32.bin", out_fp16.astype(np.float32))

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))
    print(f"\nWrote FP16 golden under: {out_dir}")
    print(f"  x.bin           : fmap fp16 NCHW [{batch},{cin},{hin},{win}]")
    print(f"  filter.bin      : weight FractalZ fp16 (K0=16) {list(weight_nz.shape)}")
    print(f"  bias.bin        : bias fp16 [{cout}]")
    print(f"  golden_out_fp16 : output fp16 [{batch},{cout},{hout},{wout}]")


if __name__ == "__main__":
    main()
