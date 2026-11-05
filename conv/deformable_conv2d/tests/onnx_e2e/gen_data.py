#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Generate deterministic test data + CPU golden for torch graph pathway E2E.
# Trick: zero offsets + unit mask → deformable conv degenerates to plain grouped conv2d.
# Usage: python3 gen_data.py  (outputs to ./data/)

import os
import numpy as np


def make_inputs(ic, ih, iw, kn, kh, kw, groups, dfm_groups, stride, pad, dil, dtype):
    """Generate deterministic x, offsets, weight, bias with the degenerate trick."""
    if dtype == np.float16:
        x = (
            np.linspace(0.1, 1.0, 1 * ic * ih * iw, dtype=np.float32)
            .reshape(1, ic, ih, iw)
            .astype(np.float16)
        )
        w = (
            np.linspace(0.05, 0.5, kn * (ic // groups) * kh * kw, dtype=np.float32)
            .reshape(kn, ic // groups, kh, kw)
            .astype(np.float16)
        )
        b = np.full(kn, 0.25, dtype=np.float16)
    else:
        x = np.linspace(0.1, 1.0, 1 * ic * ih * iw, dtype=np.float32).reshape(
            1, ic, ih, iw
        )
        w = np.linspace(
            0.05, 0.5, kn * (ic // groups) * kh * kw, dtype=np.float32
        ).reshape(kn, ic // groups, kh, kw)
        b = np.full(kn, 0.25, dtype=np.float32)
    # Zero offsets, unit mask per kernel point (mask is 3rd component of each 3-tuple)
    oh = (ih + pad[0] + pad[1] - dil[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (iw + pad[2] + pad[3] - dil[1] * (kw - 1) - 1) // stride[1] + 1
    off_ch = dfm_groups * kh * kw * 3
    offsets = np.zeros((1, off_ch, oh, ow), dtype=x.dtype)
    for c in range(off_ch):
        if c % 3 == 2:
            offsets[0, c, :, :] = 1.0  # unit mask
    return x, offsets, w, b


def cpu_grouped_conv2d_ref(x, w, b, stride, pad, dil, groups):
    """CPU reference: grouped conv2d with NCHW input, NCHW weight, optional bias."""
    n, ic, ih, iw = x.shape
    kn, kc, kh, kw = w.shape
    sh, sw = stride
    dh, dw = dil
    pt, pb, pl, pr = pad
    oh = (ih + pt + pb - dh * (kh - 1) - 1) // sh + 1
    ow = (iw + pl + pr - dw * (kw - 1) - 1) // sw + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="constant")
    y = np.zeros((n, kn, oh, ow), dtype=np.float32)
    w_f = w.astype(np.float32)
    x_f = x_pad.astype(np.float32)
    oc_per_g = kn // groups
    ic_per_g = ic // groups
    for g in range(groups):
        for ob in range(n):
            for oc in range(oc_per_g):
                goc = g * oc_per_g + oc
                for oy in range(oh):
                    for ox in range(ow):
                        acc = 0.0
                        for ci in range(ic_per_g):
                            gic = g * ic_per_g + ci
                            for ky in range(kh):
                                for kx in range(kw):
                                    iy = oy * sh + ky * dh
                                    ix = ox * sw + kx * dw
                                    if iy < ih + pt + pb and ix < iw + pl + pr:
                                        acc += float(x_f[ob, gic, iy, ix]) * float(
                                            w_f[goc, ci, ky, kx]
                                        )
                        if b is not None:
                            acc += float(b[goc])
                        y[ob, goc, oy, ox] = acc
    return y


def save_case(name, x, offsets, w, b, golden, dtype_name):
    d = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, f"{name}_x.npy"), x)
    np.save(os.path.join(d, f"{name}_offsets.npy"), offsets)
    np.save(os.path.join(d, f"{name}_weight.npy"), w)
    if b is not None:
        np.save(os.path.join(d, f"{name}_bias.npy"), b)
    np.save(os.path.join(d, f"{name}_golden.npy"), golden)
    print(
        f"  {name}: x={x.shape} offsets={offsets.shape} w={w.shape} golden={golden.shape} [{dtype_name}]"
    )


def main():
    print(
        "Generating test data + CPU golden (degenerate trick: zero offsets + unit mask):"
    )

    # e01: basic NCHW with bias, FP16
    x, off, w, b = make_inputs(
        4, 8, 8, 4, 3, 3, 1, 1, [1, 1], [0, 0, 0, 0], [1, 1], np.float16
    )
    g = cpu_grouped_conv2d_ref(x, w, b, [1, 1], [0, 0, 0, 0], [1, 1], 1)
    save_case("e01_basic_nchw", x, off, w, b, g, "FP16")

    # e02: stride2 + pad1, no bias
    x, off, w, b = make_inputs(
        4, 8, 8, 4, 3, 3, 1, 1, [2, 2], [1, 1, 1, 1], [1, 1], np.float16
    )
    g = cpu_grouped_conv2d_ref(x, w, None, [2, 2], [1, 1, 1, 1], [1, 1], 1)
    save_case("e02_stride2_pad", x, off, w, None, g, "FP16")

    # e03: dilation2, no bias
    x, off, w, b = make_inputs(
        4, 8, 8, 4, 3, 3, 1, 1, [1, 1], [0, 0, 0, 0], [2, 2], np.float16
    )
    g = cpu_grouped_conv2d_ref(x, w, None, [1, 1], [0, 0, 0, 0], [2, 2], 1)
    save_case("e03_dilation2", x, off, w, None, g, "FP16")

    # e04: groups=2, no bias
    x, off, w, b = make_inputs(
        4, 8, 8, 4, 3, 3, 2, 1, [1, 1], [0, 0, 0, 0], [1, 1], np.float16
    )
    g = cpu_grouped_conv2d_ref(x, w, None, [1, 1], [0, 0, 0, 0], [1, 1], 2)
    save_case("e04_groups2", x, off, w, None, g, "FP16")

    # e05: deformable_groups=2, no bias (offsets channel = 2*3*3*3 = 54)
    x, off, w, b = make_inputs(
        4, 8, 8, 4, 3, 3, 1, 2, [1, 1], [0, 0, 0, 0], [1, 1], np.float16
    )
    g = cpu_grouped_conv2d_ref(x, w, None, [1, 1], [0, 0, 0, 0], [1, 1], 1)
    save_case("e05_dfm_groups2", x, off, w, None, g, "FP16")

    # e06: FP32 with bias
    x, off, w, b = make_inputs(
        4, 8, 8, 4, 3, 3, 1, 1, [1, 1], [0, 0, 0, 0], [1, 1], np.float32
    )
    g = cpu_grouped_conv2d_ref(x, w, b, [1, 1], [0, 0, 0, 0], [1, 1], 1)
    save_case("e06_fp32", x, off, w, b, g, "FP32")

    # e07: zero input H=0 → zero output (construct directly, formula gives oh=-2)
    x = np.zeros((1, 4, 0, 8), dtype=np.float16)
    off = np.zeros((1, 27, 0, 6), dtype=np.float16)
    w = (
        np.linspace(0.05, 0.5, 4 * 4 * 3 * 3, dtype=np.float32)
        .reshape(4, 4, 3, 3)
        .astype(np.float16)
    )
    g = np.zeros((1, 4, 0, 6), dtype=np.float32)
    save_case("e07_zero_input_h", x, off, w, None, g, "FP16")

    print("\nAll test data generated. Run run_e2e.sh for end-to-end verification.")


if __name__ == "__main__":
    main()
