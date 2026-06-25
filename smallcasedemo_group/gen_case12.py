#!/usr/bin/env python3
"""
Generate INT8 group-conv test case 12 (depthwise, groups=64, enlarge=32).

fmap:   NCHW [1, 64, 96, 80] int8
weight: NCHW [64, 1, 3, 3] int8  (group format, cin_per_group=1)
groups=64, enlarge=32
int8 in, int8 out, with bias

FractalZ via nchw_to_fz from format_transdata.py
Golden via PyTorch grouped conv2d
"""

import sys
sys.path.insert(0, '/home/h00801112/workspaces/shawray/conv')

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from format_transdata import nchw_to_fz


K0_INT8 = 32
N0 = 16


def write_raw(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)


def fp32_clear_low13_bits(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    return (u & np.uint32(0xFFFFE000)).view(np.float32)


def fp32_masked_to_uint64(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="./testdata/int8_case_12/input")
    p.add_argument("--seed", type=int, default=12)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir).resolve()

    # --- Case params ---
    N, Cin, Hin, Win = 1, 64, 96, 80
    Cout, Kh, Kw = 64, 3, 3
    stride_h, stride_w = 1, 1
    pad_top, pad_bottom, pad_left, pad_right = 1, 1, 1, 1
    dilation_h, dilation_w = 1, 1
    groups = 64
    enlarge = 32      # groups per FractalZ block

    Hout = (Hin + pad_top + pad_bottom - dilation_h * (Kh - 1) - 1) // stride_h + 1
    Wout = (Win + pad_left + pad_right - dilation_w * (Kw - 1) - 1) // stride_w + 1
    print(f"Hout={Hout}, Wout={Wout}")

    cin_per_group = Cin // groups  # = 1
    cout_per_group = Cout // groups  # = 1

    # --- Generate data ---
    fmap = rng.integers(low=-128, high=127, size=(N, Cin, Hin, Win), dtype=np.int8)
    weight_pt = rng.integers(low=-128, high=127, size=(Cout, cin_per_group, Kh, Kw), dtype=np.int8)
    bias = rng.integers(low=-(2**20), high=2**20, size=(Cout,), dtype=np.int32)
    scale_raw = rng.standard_normal(size=(Cout,), dtype=np.float32) * np.float32(0.01)

    # --- FractalZ via nchw_to_fz ---
    weight_fz = nchw_to_fz(weight_pt, groups=groups)
    print(f"FractalZ shape: {weight_fz.shape}")

    # --- Golden: PyTorch grouped conv2d ---
    x = torch.from_numpy(fmap.astype(np.float32))
    w = torch.from_numpy(weight_pt.astype(np.float32))
    b = torch.from_numpy(bias.astype(np.float32))
    x_pad = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))
    acc = F.conv2d(x_pad, w, bias=b, stride=(stride_h, stride_w),
                   dilation=(dilation_h, dilation_w), padding=0, groups=groups)
    acc_int32 = acc.round().to(torch.int32).numpy()

    # --- Scale & quantize to FP16 output ---
    scale_masked = fp32_clear_low13_bits(scale_raw)
    scale_u64 = fp32_masked_to_uint64(scale_masked)
    # Decode scale for golden computation
    u32 = (scale_u64.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    scale_fp32 = u32.view(np.float32)
    scale_bc = scale_fp32.reshape(1, Cout, 1, 1).astype(np.float32)
    out_fp32 = acc_int32.astype(np.float32) * scale_bc
    out_fp16 = out_fp32.astype(np.float16)

    # --- Also produce int8 output (clipped int32) ---
    out_int8 = np.clip(acc_int32, -128, 127).astype(np.int8)

    # --- Write files ---
    write_raw(out_dir / "x.bin", fmap)
    write_raw(out_dir / "filter.bin", weight_fz)
    write_raw(out_dir / "bias.bin", bias)
    write_raw(out_dir / "scale.bin", scale_u64)
    write_raw(out_dir / "golden_out_fp16.bin", out_fp16)
    write_raw(out_dir / "golden_out_fp32.bin", out_fp32.astype(np.float32))
    write_raw(out_dir / "golden_out_int8.bin", out_int8)

    # --- Meta ---
    meta = {
        "layout_notes": {
            "fmap": "NCHW int8 -> x.bin",
            "weight": f"FractalZ (nchw_to_fz, enlarge={enlarge}) {list(weight_fz.shape)} -> filter.bin",
            "bias": "[cout] int32 -> bias.bin",
            "scale": "[cout] uint64 (low 32 bits = masked fp32) -> scale.bin",
            "output": "NCHW fp16 -> golden_out_fp16.bin",
            "output_int8": "NCHW int8 (clipped acc) -> golden_out_int8.bin",
        },
        "shapes": {
            "fmap_nchw": [N, Cin, Hin, Win],
            "weight_group_format": [Cout, cin_per_group, Kh, Kw],
            "weight_fractalz": list(weight_fz.shape),
            "bias": [int(Cout)],
            "scale": [int(Cout)],
            "out_nchw": [N, Cout, Hout, Wout],
        },
        "conv": {
            "stride_h": stride_h, "stride_w": stride_w,
            "pad_top": pad_top, "pad_bottom": pad_bottom,
            "pad_left": pad_left, "pad_right": pad_right,
            "dilation_h": dilation_h, "dilation_w": dilation_w,
            "groups": groups,
            "enlarge": enlarge,
        },
        "quant": {
            "mode": "VQF322F16_PRE (vector quant, per-channel scale)",
            "scale_mask": "float32 bit-pattern: clear low 13 bits",
            "golden_backend": "torch.conv2d (grouped, bias inside conv)",
        },
        "seed": args.seed,
        "data_mode": "random",
    }

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))
    print(f"\nWrote test data under: {out_dir}")
    print(f"  x.bin              : fmap int8 NCHW [{N},{Cin},{Hin},{Win}]")
    print(f"  filter.bin         : weight FractalZ int8 {list(weight_fz.shape)}")
    print(f"  bias.bin           : bias int32 [{Cout}]")
    print(f"  scale.bin          : scale uint64 [{Cout}]")
    print(f"  golden_out_fp16    : output fp16 [{N},{Cout},{Hout},{Wout}]")
    print(f"  golden_out_int8    : output int8 [{N},{Cout},{Hout},{Wout}]")


if __name__ == "__main__":
    main()
