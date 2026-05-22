#!/usr/bin/env python3
"""
Generate Conv2d INT8 golden (reference).

- FMAP: int8, layout NCHW  -> shape [N, C_in, H, W]
- WEIGHT: int8, layout [C_out, C_in, K_h, K_w] (dense)
          -> also converted to FractalZ [K1, N1, N0, K0] for the kernel
- BIAS: int32, shape [C_out]  (padded to coutAligned)
- SCALE: fp32 per channel with lower 13 bits of IEEE754 mantissa/exponent word cleared
         (keep high 19 bits of uint32 bit-pattern); golden file stores scale as uint64
         (lower 32 bits = masked fp32 bits, upper 32 bits = 0).

Reference math (PyTorch conv2d, bias inside conv):
    acc_int32 = conv2d(int8 fmap, int8 weight, bias=int32)   # no activation
    out_fp32 = float32(acc_int32) * scale_masked_fp32[oc]      # per-channel
    out_fp16 = float16(out_fp32)

Scale for NPU:
    fp32 scale with lower 13 bits cleared (high 19 bits effective),
    stored in scale.bin as uint64 (low 32 bits = masked fp32 bit-pattern).

Usage:
    python generate_golden.py --out-dir ./input

Depends: numpy, torch
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


K0_INT8 = 32
N0 = 16


def fp32_clear_low13_bits_as_fp32(x: np.ndarray) -> np.ndarray:
    """Keep high 19 bits of float32 bit pattern; zero low 13 bits; reinterpret as float32."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    masked = u & np.uint32(0xFFFFE000)
    return masked.view(np.float32)


def fp32_masked_to_uint64(x_masked_fp32: np.ndarray) -> np.ndarray:
    """Store masked fp32 scale as uint64 (zero-extended bit pattern)."""
    x = np.asarray(x_masked_fp32, dtype=np.float32)
    u32 = x.view(np.uint32)
    return u32.astype(np.uint64)


def uint64_to_fp32_scale(scale_u64: np.ndarray) -> np.ndarray:
    """Decode NPU-packaged uint64 scale back to fp32 (low 32 bits = masked fp32)."""
    u32 = (np.asarray(scale_u64, dtype=np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return u32.view(np.float32)


def dense_weight_to_fractalz_int8(weight: np.ndarray) -> np.ndarray:
    """Convert dense weight [C_out, C_in, K_h, K_w] to FractalZ [cin1*kh*kw, n1, n0, k0].

    Layout matches CANN FORMAT_FRACTAL_Z for conv weight:
      cin1 = ceil(cin / k0), k0 = 32, n0 = 16, n1 = ceil(cout / n0)
      K index order: cin1, kh, kw (then k0 inside the fractal tile)
    """
    cout, cin, kh, kw = weight.shape
    cin_aligned = ((cin + K0_INT8 - 1) // K0_INT8) * K0_INT8
    cout_aligned = ((cout + N0 - 1) // N0) * N0
    cin1 = cin_aligned // K0_INT8
    n1 = cout_aligned // N0

    w = np.zeros((cout_aligned, cin_aligned, kh, kw), dtype=np.int8)
    w[:cout, :cin, :, :] = weight.astype(np.int8)

    # [cout, cin1, k0, kh, kw] -> [cin1, kh, kw, cout, k0] -> [cin1*kh*kw, n1, n0, k0]
    out = w.reshape(cout_aligned, cin1, K0_INT8, kh, kw).transpose(1, 3, 4, 0, 2)
    nz = out.reshape(cin1 * kh * kw, n1, N0, K0_INT8)
    return nz.astype(np.int8)


def conv2d_int8_torch(
    fmap: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    stride_h: int,
    stride_w: int,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    dil_h: int,
    dil_w: int,
) -> np.ndarray:
    """INT8 conv with int32 acc + bias via torch.conv2d; returns int32 NCHW."""
    assert fmap.dtype == np.int8 and weight.dtype == np.int8
    n, cin, _, _ = fmap.shape
    cout, cin_w, _, _ = weight.shape
    if cin_w != cin:
        raise ValueError(f"C_in mismatch: fmap has {cin}, weight has {cin_w}")

    x = torch.from_numpy(fmap.astype(np.float32))
    w = torch.from_numpy(weight.astype(np.float32))
    b = torch.from_numpy(bias.astype(np.float32))

    # F.pad: (left, right, top, bottom)
    if pad_left or pad_right or pad_top or pad_bottom:
        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))

    acc = F.conv2d(
        x, w, bias=b,
        stride=(stride_h, stride_w),
        dilation=(dil_h, dil_w),
        padding=0,
    )
    return acc.round().to(torch.int32).numpy()


def write_raw(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)


def compute_safe_scale(acc: np.ndarray, fp16_max: float = 60000.0) -> np.float32:
    """Pick per-tensor scale so |acc| * scale stays within fp16 range."""
    max_abs_acc = float(np.max(np.abs(acc.astype(np.int64))))
    if max_abs_acc == 0:
        return np.float32(1.0)
    return np.float32(fp16_max / max_abs_acc * 0.9)


def main() -> None:
    p = argparse.ArgumentParser(description="Conv2d INT8 golden generator")
    p.add_argument("--out-dir", type=str, default="./input", help="Output directory")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--n", type=int, default=1)
    p.add_argument("--cin", type=int, default=128)
    p.add_argument("--cout", type=int, default=128)
    p.add_argument("--h", type=int, default=88)
    p.add_argument("--w", type=int, default=160)
    p.add_argument("--kh", type=int, default=1)
    p.add_argument("--kw", type=int, default=1)

    p.add_argument("--stride-h", type=int, default=2)
    p.add_argument("--stride-w", type=int, default=2)
    p.add_argument("--pad-top", type=int, default=0)
    p.add_argument("--pad-bottom", type=int, default=0)
    p.add_argument("--pad-left", type=int, default=0)
    p.add_argument("--pad-right", type=int, default=0)
    p.add_argument("--dilation-h", type=int, default=1)
    p.add_argument("--dilation-w", type=int, default=1)
    p.add_argument("--all-ones", action="store_true",
                   help="Use all-1 int8 fmap/weight, zero bias, auto-safe scale")
    p.add_argument("--small-data", action="store_true",
                   help="Use small int8 fmap/weight in [-vmax,vmax], zero bias, auto-safe scale")
    p.add_argument("--small-value-max", type=int, default=1,
                   help="Max abs value for --small-data (default: 1, i.e. {-1,0,1})")
    p.add_argument("--isolate", choices=["weight", "fmap"], default=None,
                   help="Isolate test: weight=fmap all-1 + single weight tap; "
                        "fmap=weight all-1 + single fmap pixel")

    args = p.parse_args()
    preset_modes = sum([args.all_ones, args.small_data, args.isolate is not None])
    if preset_modes > 1:
        p.error("Use only one of --all-ones, --small-data, --isolate")
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir).resolve()

    n, cin, cout = args.n, args.cin, args.cout
    h, w, kh, kw = args.h, args.w, args.kh, args.kw
    cout_aligned = ((cout + N0 - 1) // N0) * N0

    fmap = rng.integers(low=-128, high=127, size=(n, cin, h, w), dtype=np.int8)
    weight = rng.integers(low=-128, high=127, size=(cout, cin, kh, kw), dtype=np.int8)
    bias = rng.integers(low=-(2**20), high=2**20, size=(cout,), dtype=np.int32)
    scale_raw = rng.standard_normal(size=(cout,), dtype=np.float32) * np.float32(0.01)
    data_mode = "random"
    if args.all_ones:
        fmap = np.ones((n, cin, h, w), dtype=np.int8)
        weight = np.ones((cout, cin, kh, kw), dtype=np.int8)
        bias = np.zeros(cout, dtype=np.int32)
        scale_raw = None
        data_mode = "all_ones"
    elif args.small_data:
        vmax = max(1, args.small_value_max)
        vals = np.arange(-vmax, vmax + 1, dtype=np.int8)
        fmap = rng.choice(vals, size=(n, cin, h, w)).astype(np.int8)
        weight = rng.choice(vals, size=(cout, cin, kh, kw)).astype(np.int8)
        bias = np.zeros(cout, dtype=np.int32)
        scale_raw = None
        data_mode = "small_data"
    elif args.isolate == "weight":
        fmap = np.ones((n, cin, h, w), dtype=np.int8)
        weight = np.zeros((cout, cin, kh, kw), dtype=np.int8)
        weight[0, 0, 0, 0] = 1
        bias = np.zeros(cout, dtype=np.int32)
        scale_raw = None
        data_mode = "isolate_weight"
    elif args.isolate == "fmap":
        fmap = np.zeros((n, cin, h, w), dtype=np.int8)
        fmap[0, 0, h // 2, w // 2] = 1
        weight = np.ones((cout, cin, kh, kw), dtype=np.int8)
        bias = np.zeros(cout, dtype=np.int32)
        scale_raw = None
        data_mode = "isolate_fmap"

    scale_masked = fp32_clear_low13_bits_as_fp32(scale_raw) if scale_raw is not None else None

    bias_padded = np.zeros(cout_aligned, dtype=np.int32)
    bias_padded[:cout] = bias

    weight_nz = dense_weight_to_fractalz_int8(weight)

    acc_bias = conv2d_int8_torch(
        fmap,
        weight,
        bias,
        stride_h=args.stride_h,
        stride_w=args.stride_w,
        pad_top=args.pad_top,
        pad_bottom=args.pad_bottom,
        pad_left=args.pad_left,
        pad_right=args.pad_right,
        dil_h=args.dilation_h,
        dil_w=args.dilation_w,
    )

    if args.all_ones or args.small_data or args.isolate is not None:
        safe_scale = compute_safe_scale(acc_bias)
        scale_masked = fp32_clear_low13_bits_as_fp32(
            np.full(cout, safe_scale, dtype=np.float32)
        )

    scale_masked_padded = np.zeros(cout_aligned, dtype=np.float32)
    scale_masked_padded[:cout] = scale_masked
    scale_u64 = fp32_masked_to_uint64(scale_masked_padded)

    scale_for_golden = uint64_to_fp32_scale(scale_u64[:cout])
    scale_bc = scale_for_golden.reshape(1, cout, 1, 1).astype(np.float32)
    out_fp32 = acc_bias.astype(np.float32) * scale_bc
    out_fp16 = out_fp32.astype(np.float16)

    hout, wout = out_fp32.shape[2], out_fp32.shape[3]

    meta = {
        "layout_notes": {
            "fmap": "NCHW int8 -> x.bin",
            "weight": "FractalZ [K1,N1,N0,K0] int8 -> filter.bin",
            "bias": "[coutAligned] int32 -> bias.bin",
            "scale": "[coutAligned] uint64 (low 32 bits = masked fp32) -> scale.bin",
            "output": "NCHW fp16 -> golden_out_fp16.bin",
        },
        "shapes": {
            "fmap_nchw": [n, cin, h, w],
            "weight_dense": [cout, cin, kh, kw],
            "weight_fractalz": list(weight_nz.shape),
            "bias_padded": [int(cout_aligned)],
            "scale_padded": [int(cout_aligned)],
            "out_nchw": [n, cout, hout, wout],
        },
        "conv": {
            "stride_h": args.stride_h,
            "stride_w": args.stride_w,
            "pad_top": args.pad_top,
            "pad_bottom": args.pad_bottom,
            "pad_left": args.pad_left,
            "pad_right": args.pad_right,
            "dilation_h": args.dilation_h,
            "dilation_w": args.dilation_w,
        },
        "quant": {
            "mode": "VQF322F16_PRE (vector quant, per-channel scale)",
            "scale_mask": "float32 bit-pattern: clear low 13 bits (keep high 19 bits)",
            "scale_storage": "uint64 per channel (low 32 bits = masked fp32 bits, high 32 bits = 0)",
            "golden_backend": "torch.conv2d (bias inside conv)",
        },
        "seed": args.seed,
        "all_ones": args.all_ones,
        "small_data": args.small_data,
        "data_mode": data_mode,
    }
    if args.all_ones:
        meta["data"] = {
            "fmap": "all 1 (int8)",
            "weight": "all 1 (int8)",
            "bias": "all 0 (int32)",
            "scale": "auto-computed to keep fp16 output in range",
        }
        meta["quant"]["scale_value"] = float(scale_for_golden[0])
        meta["quant"]["acc_min"] = int(np.min(acc_bias))
        meta["quant"]["acc_max"] = int(np.max(acc_bias))
        meta["quant"]["out_fp16_min"] = float(np.min(out_fp16.astype(np.float32)))
        meta["quant"]["out_fp16_max"] = float(np.max(out_fp16.astype(np.float32)))
    elif args.small_data:
        meta["data"] = {
            "fmap": f"random int8 in [-{args.small_value_max}, {args.small_value_max}]",
            "weight": f"random int8 in [-{args.small_value_max}, {args.small_value_max}]",
            "bias": "all 0 (int32)",
            "scale": "auto-computed to keep fp16 output in range",
        }
        meta["quant"]["scale_value"] = float(scale_for_golden[0])
        meta["quant"]["acc_min"] = int(np.min(acc_bias))
        meta["quant"]["acc_max"] = int(np.max(acc_bias))
        meta["quant"]["out_fp16_min"] = float(np.min(out_fp16.astype(np.float32)))
        meta["quant"]["out_fp16_max"] = float(np.max(out_fp16.astype(np.float32)))
    elif args.isolate == "weight":
        meta["data"] = {
            "fmap": "all 1 (int8)",
            "weight": "impulse at [oc=0,ic=0,kh=0,kw=0]=1, others 0",
            "bias": "all 0 (int32)",
            "scale": "auto-computed to keep fp16 output in range",
        }
        meta["quant"]["scale_value"] = float(scale_for_golden[0])
        meta["quant"]["acc_min"] = int(np.min(acc_bias))
        meta["quant"]["acc_max"] = int(np.max(acc_bias))
        meta["quant"]["out_fp16_min"] = float(np.min(out_fp16.astype(np.float32)))
        meta["quant"]["out_fp16_max"] = float(np.max(out_fp16.astype(np.float32)))
    elif args.isolate == "fmap":
        meta["data"] = {
            "fmap": f"impulse at [n=0,ic=0,h={h // 2},w={w // 2}]=1, others 0",
            "weight": "all 1 (int8)",
            "bias": "all 0 (int32)",
            "scale": "auto-computed to keep fp16 output in range",
        }
        meta["quant"]["scale_value"] = float(scale_for_golden[0])
        meta["quant"]["acc_min"] = int(np.min(acc_bias))
        meta["quant"]["acc_max"] = int(np.max(acc_bias))
        meta["quant"]["out_fp16_min"] = float(np.min(out_fp16.astype(np.float32)))
        meta["quant"]["out_fp16_max"] = float(np.max(out_fp16.astype(np.float32)))
    write_raw(out_dir / "x.bin", fmap)
    write_raw(out_dir / "filter.bin", weight_nz)
    write_raw(out_dir / "bias.bin", bias_padded)
    write_raw(out_dir / "scale.bin", scale_u64)
    write_raw(out_dir / "golden_out_fp16.bin", out_fp16)
    write_raw(out_dir / "golden_out_fp32.bin", out_fp32.astype(np.float32))

    np.savez(
        out_dir / "golden_bundle.npz",
        fmap=fmap,
        weight_dense=weight,
        weight_fractalz=weight_nz,
        bias=bias,
        bias_padded=bias_padded,
        scale_fp32_masked=scale_masked,
        scale_uint64=scale_u64,
        acc_bias_int32=acc_bias,
        out_fp32=out_fp32.astype(np.float32),
        out_fp16=out_fp16,
    )

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))
    print(f"\nWrote golden under: {out_dir}")
    print(f"  x.bin           : fmap int8 NCHW [{n},{cin},{h},{w}]")
    print(f"  filter.bin      : weight FractalZ int8 {list(weight_nz.shape)}")
    print(f"  bias.bin        : bias int32 [{cout_aligned}]")
    print(f"  scale.bin       : scale uint64 [{cout_aligned}]")
    print(f"  golden_out_fp16 : output fp16 [{n},{cout},{hout},{wout}]")
    print(f"  golden_out_fp32 : output fp32 (high-precision ref)")


if __name__ == "__main__":
    main()
