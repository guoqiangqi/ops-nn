#!/usr/bin/env python3
"""
Generate Conv2D INT8 group/depthwise golden (reference).

Cases 13-31: group conv (groups=2..768) and depthwise conv.

Builds FractalZ weight matching the kernel's per-group-block layout:
  For each of groupDim blocks, build a block-diagonal dense weight
  [coutAligned, cinAligned, kh, kw] covering groupsPerCore groups,
  then convert to FractalZ with groups=1 (standard conversion).

- FMAP: int8, layout NCHW
- BIAS: int32 [Cout] (zeros if bias_flag=0)
- SCALE: fp32 per channel, low 13 bits cleared; stored as uint64
- OUTPUT: fp16

Reference math (PyTorch grouped conv2d):
    acc_int32 = conv2d(int8 fmap, int8 weight, bias=int32, groups=G)
    out_fp32 = float32(acc_int32) * scale_masked_fp32[oc]
    out_fp16 = float16(out_fp32)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/home/h00801112/workspace/c00611812/conv")

import numpy as np
import torch
import torch.nn.functional as F
from format_transdata import nchw_to_fz


K0_INT8 = 32
K0_FP16 = 16
N0 = 16


def lcm(a, b):
    return a * b // math.gcd(a, b)


def ceil_div(a, b):
    return (a + b - 1) // b


def align_up(a, b):
    return ceil_div(a, b) * b


def fp32_clear_low13_bits(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    return (u & np.uint32(0xFFFFE000)).view(np.float32)


def fp32_masked_to_uint64(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)


def write_raw(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)


def build_weight_fz_kernel_layout(weight_pt, groups, group_dim, kh, kw, k0=K0_INT8):
    """Build FractalZ weight matching kernel's per-group-block GM layout.

    When groupOpt is active (enlarge>1), opt-groups are formed by packing
    'enlarge' original groups into a block-diagonal FZ.  group_dim then
    splits the opt-groups across cores, and each core handles ogPerCore
    opt-groups.  All opt-group FZ blocks for a core are concatenated, and
    all core blocks are concatenated.
    """
    cout_total, cin_per_group = weight_pt.shape[0], weight_pt.shape[1]
    group_cin = cin_per_group
    group_cout = cout_total // groups

    # Determine if groupOpt is active (enlarge>1).
    enlarge_v = lcm(lcm(group_cin, k0) // group_cin,
                    lcm(group_cout, N0) // group_cout)
    if enlarge_v > groups:
        enlarge_v = groups
    if enlarge_v > 1:
        # GroupOpt: opt-groups of enlarge_v original groups each.
        group_opt = ceil_div(groups, enlarge_v)
        og_per_core = group_opt // group_dim
        cin_opt = enlarge_v * group_cin
        cout_opt = enlarge_v * group_cout

        blocks = []
        for c in range(group_dim):
            for og in range(og_per_core):
                dense = np.zeros((cout_opt, cin_opt, kh, kw), dtype=weight_pt.dtype)
                for lg in range(enlarge_v):
                    global_g = c * og_per_core * enlarge_v + og * enlarge_v + lg
                    if global_g >= groups:
                        break
                    cout_start = lg * group_cout
                    cout_end = (lg + 1) * group_cout
                    cin_start = lg * group_cin
                    cin_end = (lg + 1) * group_cin
                    global_cout_start = global_g * group_cout
                    global_cout_end = (global_g + 1) * group_cout
                    dense[cout_start:cout_end, cin_start:cin_end, :, :] = \
                        weight_pt[global_cout_start:global_cout_end, :, :, :]
                fz_block = nchw_to_fz(dense, groups=1)
                blocks.append(fz_block)
        return np.concatenate(blocks, axis=0)

    groups_per_core = groups // group_dim
    cin_aligned = align_up(groups_per_core * group_cin, k0)
    cout_aligned = align_up(groups_per_core * group_cout, N0)

    blocks = []
    for g in range(group_dim):
        dense = np.zeros((cout_aligned, cin_aligned, kh, kw), dtype=weight_pt.dtype)
        for lg in range(groups_per_core):
            global_g = g * groups_per_core + lg
            cout_start = lg * group_cout
            cout_end = (lg + 1) * group_cout
            cin_start = lg * group_cin
            cin_end = (lg + 1) * group_cin
            global_cout_start = global_g * group_cout
            global_cout_end = (global_g + 1) * group_cout
            dense[cout_start:cout_end, cin_start:cin_end, :, :] = \
                weight_pt[global_cout_start:global_cout_end, :, :, :]
        fz_block = nchw_to_fz(dense, groups=1)
        blocks.append(fz_block)
    return np.concatenate(blocks, axis=0)


# Case definitions matching kCaseParams[13..31] in conv2d_tiling.h
CASES = {
    13: {"batch": 1, "cin": 32, "cout": 16, "hin": 96, "win": 80,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 1, "bias_flag": 1},
    14: {"batch": 1, "cin": 32, "cout": 64, "hin": 96, "win": 80,
         "kh": 3, "kw": 3, "stride_h": 2, "stride_w": 2,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 1, "bias_flag": 1},
    15: {"batch": 1, "cin": 64, "cout": 32, "hin": 48, "win": 40,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 1, "bias_flag": 1},
    16: {"batch": 1, "cin": 64, "cout": 128, "hin": 48, "win": 40,
         "kh": 3, "kw": 3, "stride_h": 2, "stride_w": 2,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 1, "bias_flag": 1},
    17: {"batch": 1, "cin": 128, "cout": 128, "hin": 24, "win": 20,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 1, "bias_flag": 1},
    18: {"batch": 1, "cin": 128, "cout": 256, "hin": 24, "win": 20,
         "kh": 3, "kw": 3, "stride_h": 2, "stride_w": 2,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 2, "bias_flag": 1},
    19: {"batch": 1, "cin": 256, "cout": 256, "hin": 12, "win": 10,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 2, "bias_flag": 1},
    20: {"batch": 1, "cin": 64, "cout": 64, "hin": 96, "win": 80,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 64, "group_dim": 2, "bias_flag": 1},
    21: {"batch": 1, "cin": 128, "cout": 128, "hin": 48, "win": 40,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 128, "group_dim": 4, "bias_flag": 1},
    22: {"batch": 1, "cin": 256, "cout": 256, "hin": 24, "win": 20,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 256, "group_dim": 8, "bias_flag": 1},
    23: {"batch": 1, "cin": 512, "cout": 512, "hin": 12, "win": 10,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 512, "group_dim": 16, "bias_flag": 1},
    24: {"batch": 1, "cin": 96, "cout": 96, "hin": 96, "win": 150,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 96, "group_dim": 3, "bias_flag": 0},
    25: {"batch": 1, "cin": 96, "cout": 96, "hin": 96, "win": 150,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 96, "group_dim": 3, "bias_flag": 1},
    26: {"batch": 1, "cin": 192, "cout": 192, "hin": 48, "win": 75,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 192, "group_dim": 6, "bias_flag": 0},
    27: {"batch": 1, "cin": 192, "cout": 192, "hin": 48, "win": 75,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 192, "group_dim": 6, "bias_flag": 1},
    28: {"batch": 1, "cin": 384, "cout": 384, "hin": 24, "win": 38,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 384, "group_dim": 12, "bias_flag": 0},
    29: {"batch": 1, "cin": 384, "cout": 384, "hin": 24, "win": 38,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 384, "group_dim": 12, "bias_flag": 1},
    30: {"batch": 1, "cin": 768, "cout": 768, "hin": 12, "win": 19,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 768, "group_dim": 24, "bias_flag": 0},
    31: {"batch": 1, "cin": 768, "cout": 768, "hin": 12, "win": 19,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 768, "group_dim": 24, "bias_flag": 1},
    32: {"batch": 1, "cin": 288, "cout": 288, "hin": 44, "win": 80,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 18, "group_dim": 3, "bias_flag": 1},
    33: {"batch": 1, "cin": 672, "cout": 672, "hin": 22, "win": 40,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 42, "group_dim": 6, "bias_flag": 1},
    34: {"batch": 1, "cin": 32, "cout": 32, "hin": 192, "win": 300,
         "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1,
         "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
         "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 0},
    35: {"batch": 1, "cin": 512, "cout": 512, "hin": 8, "win": 12,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 2, "bias_flag": 1},
    36: {"batch": 1, "cin": 32, "cout": 32, "hin": 192, "win": 300,
         "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1,
         "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
         "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 0},
    37: {"batch": 1, "cin": 32, "cout": 32, "hin": 192, "win": 160,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    38: {"batch": 1, "cin": 32, "cout": 32, "hin": 192, "win": 160,
         "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1,
         "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
         "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 0},
    39: {"batch": 1, "cin": 32, "cout": 32, "hin": 192, "win": 300,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    40: {"batch": 1, "cin": 32, "cout": 24, "hin": 32, "win": 32,
         "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1,
         "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
         "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    41: {"batch": 1, "cin": 32, "cout": 56, "hin": 32, "win": 32,
         "kh": 1, "kw": 1, "stride_h": 2, "stride_w": 2,
         "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
         "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    42: {"batch": 1, "cin": 288, "cout": 288, "hin": 44, "win": 80,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 18, "group_dim": 2, "bias_flag": 1},
    43: {"batch": 1, "cin": 672, "cout": 672, "hin": 22, "win": 40,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 42, "group_dim": 7, "bias_flag": 1},
    44: {"batch": 1, "cin": 288, "cout": 288, "hin": 44, "win": 80,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 18, "group_dim": 1, "bias_flag": 1},
    45: {"batch": 1, "cin": 672, "cout": 672, "hin": 22, "win": 40,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 42, "group_dim": 1, "bias_flag": 1},
    46: {"batch": 1, "cin": 288, "cout": 288, "hin": 44, "win": 80,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 18, "group_dim": 3, "bias_flag": 1},
    47: {"batch": 1, "cin": 672, "cout": 672, "hin": 22, "win": 40,
         "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
         "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
         "dilation_h": 1, "dilation_w": 1, "groups": 42, "group_dim": 7, "bias_flag": 1},
}

# FP16 case definitions mapping kCaseParamsFp16 indices 6-24
FP16_CASES = {
    6:  {"batch": 1, "cin": 32, "cout": 16, "hin": 96, "win": 80, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 2, "bias_flag": 1},
    7:  {"batch": 1, "cin": 32, "cout": 64, "hin": 96, "win": 80, "kh": 3, "kw": 3, "stride_h": 2, "stride_w": 2, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 1, "bias_flag": 1},
    8:  {"batch": 1, "cin": 64, "cout": 32, "hin": 48, "win": 40, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 1, "bias_flag": 1},
    9:  {"batch": 1, "cin": 64, "cout": 128, "hin": 48, "win": 40, "kh": 3, "kw": 3, "stride_h": 2, "stride_w": 2, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 1, "bias_flag": 1},
    10: {"batch": 1, "cin": 128, "cout": 128, "hin": 24, "win": 20, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 1, "bias_flag": 1},
    11: {"batch": 1, "cin": 128, "cout": 256, "hin": 24, "win": 20, "kh": 3, "kw": 3, "stride_h": 2, "stride_w": 2, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 2, "bias_flag": 1},
    12: {"batch": 1, "cin": 256, "cout": 256, "hin": 12, "win": 10, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 2, "bias_flag": 1},
    13: {"batch": 1, "cin": 64, "cout": 64, "hin": 96, "win": 80, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 64, "group_dim": 2, "bias_flag": 1},
    14: {"batch": 1, "cin": 128, "cout": 128, "hin": 48, "win": 40, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 128, "group_dim": 4, "bias_flag": 1},
    15: {"batch": 1, "cin": 256, "cout": 256, "hin": 24, "win": 20, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 256, "group_dim": 8, "bias_flag": 1},
    16: {"batch": 1, "cin": 512, "cout": 512, "hin": 12, "win": 10, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 512, "group_dim": 16, "bias_flag": 1},
    17: {"batch": 1, "cin": 96, "cout": 96, "hin": 96, "win": 150, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 96, "group_dim": 3, "bias_flag": 0},
    18: {"batch": 1, "cin": 96, "cout": 96, "hin": 96, "win": 150, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 96, "group_dim": 3, "bias_flag": 1},
    19: {"batch": 1, "cin": 192, "cout": 192, "hin": 48, "win": 75, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 192, "group_dim": 6, "bias_flag": 0},
    20: {"batch": 1, "cin": 192, "cout": 192, "hin": 48, "win": 75, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 192, "group_dim": 6, "bias_flag": 1},
    21: {"batch": 1, "cin": 384, "cout": 384, "hin": 24, "win": 38, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 384, "group_dim": 12, "bias_flag": 0},
    22: {"batch": 1, "cin": 384, "cout": 384, "hin": 24, "win": 38, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 384, "group_dim": 12, "bias_flag": 1},
    23: {"batch": 1, "cin": 768, "cout": 768, "hin": 12, "win": 19, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 768, "group_dim": 24, "bias_flag": 0},
    24: {"batch": 1, "cin": 768, "cout": 768, "hin": 12, "win": 19, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 768, "group_dim": 24, "bias_flag": 1},
    25: {"batch": 1, "cin": 512, "cout": 512, "hin": 8, "win": 12, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 2, "bias_flag": 1},
    26: {"batch": 1, "cin": 8, "cout": 32, "hin": 192, "win": 300, "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 0},
    27: {"batch": 1, "cin": 8, "cout": 32, "hin": 192, "win": 160, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    28: {"batch": 1, "cin": 8, "cout": 32, "hin": 192, "win": 160, "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 0},
    29: {"batch": 1, "cin": 8, "cout": 32, "hin": 192, "win": 300, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    30: {"batch": 1, "cin": 24, "cout": 24, "hin": 32, "win": 32, "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    31: {"batch": 1, "cin": 24, "cout": 56, "hin": 32, "win": 32, "kh": 1, "kw": 1, "stride_h": 2, "stride_w": 2, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    32: {"batch": 1, "cin": 512, "cout": 512, "hin": 8, "win": 12, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 2, "group_dim": 2, "bias_flag": 1},
    33: {"batch": 1, "cin": 8, "cout": 32, "hin": 192, "win": 300, "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 0},
    34: {"batch": 1, "cin": 8, "cout": 32, "hin": 192, "win": 160, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    35: {"batch": 1, "cin": 8, "cout": 32, "hin": 192, "win": 160, "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 0},
    36: {"batch": 1, "cin": 8, "cout": 32, "hin": 192, "win": 300, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    37: {"batch": 1, "cin": 24, "cout": 24, "hin": 32, "win": 32, "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
    38: {"batch": 1, "cin": 24, "cout": 56, "hin": 32, "win": 32, "kh": 1, "kw": 1, "stride_h": 2, "stride_w": 2, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0, "dilation_h": 1, "dilation_w": 1, "groups": 1, "group_dim": 1, "bias_flag": 1},
}


def main():
    p = argparse.ArgumentParser(description="Conv2D group conv INT8/FP16 golden generator")
    p.add_argument("--out-dir", type=str, default="./input")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--case-idx", type=int, required=True)
    p.add_argument("--fp16", action="store_true", help="Generate FP16 golden (cases 6-24)")
    args = p.parse_args()

    if args.fp16:
        # FP16 path: use FP16_CASES, half precision, no scale
        if args.case_idx not in FP16_CASES:
            p.error(f"FP16 case index must be one of {sorted(FP16_CASES.keys())}, got {args.case_idx}")
        c = FP16_CASES[args.case_idx]
        rng = np.random.default_rng(args.seed)
        out_dir = Path(args.out_dir).resolve()
        batch, cin, cout = c["batch"], c["cin"], c["cout"]
        hin, win, kh, kw = c["hin"], c["win"], c["kh"], c["kw"]
        groups, group_dim, bias_flag = c["groups"], c["group_dim"], c["bias_flag"]
        groups_per_core = groups // group_dim
        cin_per_group, cout_per_group = cin // groups, cout // groups
        ca = align_up(groups_per_core * cin_per_group, K0_FP16)
        cta = align_up(groups_per_core * cout_per_group, N0)
        padded_cin = (group_dim - 1) * groups_per_core * cin_per_group + ca
        fmap = rng.normal(scale=0.5, size=(batch, cin, hin, win)).astype(np.float16)
        weight_pt = rng.normal(scale=0.1, size=(cout, cin_per_group, kh, kw)).astype(np.float16)
        if bias_flag:
            bias = rng.normal(scale=0.1, size=(cout,)).astype(np.float16)
        else:
            bias = np.zeros((cout,), dtype=np.float16)
        scale_u64 = np.zeros((cout,), dtype=np.uint64)  # dummy
        if padded_cin > cin:
            write_fmap = np.zeros((batch, padded_cin, hin, win), dtype=np.float16)
            write_fmap[:, :cin, :, :] = fmap
        else:
            write_fmap = fmap
        weight_fz = build_weight_fz_kernel_layout(weight_pt, groups, group_dim, kh, kw, k0=K0_FP16)
        x = torch.from_numpy(fmap.astype(np.float32))
        w = torch.from_numpy(weight_pt.astype(np.float32))
        b = torch.from_numpy(bias.astype(np.float32))
        x_pad = F.pad(x, (c["pad_left"], c["pad_right"], c["pad_top"], c["pad_bottom"]))
        out_fp16 = F.conv2d(x_pad, w, bias=b,
            stride=(c["stride_h"], c["stride_w"]),
            dilation=(c["dilation_h"], c["dilation_w"]),
            padding=0, groups=groups).to(torch.float16).numpy()
        hout, wout = out_fp16.shape[2], out_fp16.shape[3]
        g_per_core = groups // group_dim
        g_cin_per_group = cin // groups
        g_cout_per_group = cout // groups
        cin_aligned = align_up(g_per_core * g_cin_per_group, K0_FP16)
        cout_aligned = align_up(g_per_core * g_cout_per_group, N0)
        k1_per_block = ceil_div(cin_aligned * kh * kw, K0_FP16)
        n1_per_block = cout_aligned // N0
        expected_elems = group_dim * k1_per_block * n1_per_block * N0 * K0_FP16
        assert weight_fz.size == expected_elems, f"FZ size {weight_fz.size} != expected {expected_elems}"
        write_raw(out_dir / "x.bin", write_fmap)
        write_raw(out_dir / "filter.bin", weight_fz)
        write_raw(out_dir / "bias.bin", bias)
        write_raw(out_dir / "scale.bin", scale_u64)
        write_raw(out_dir / "golden_out_fp16.bin", out_fp16)
        meta = {
            "case_idx": args.case_idx, "seed": args.seed, "mode": "FP16",
            "groups": groups, "group_dim": group_dim, "bias_flag": bias_flag,
            "shapes": {"fmap_nchw": [batch, cin, hin, win], "fmap_padded": list(write_fmap.shape),
                "weight_fractalz": list(weight_fz.shape), "bias": [int(cout)], "out_nchw": [batch, cout, hout, wout]},
            "fractalz": {"group_dim": int(group_dim), "groups_per_core": int(g_per_core),
                "cin_aligned_per_block": int(cin_aligned), "cout_aligned_per_block": int(cout_aligned),
                "k1_per_block": int(k1_per_block), "n1_per_block": int(n1_per_block),
                "total_elems": int(weight_fz.size)},
        }
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(json.dumps(meta, indent=2))
        print(f"Wrote FP16 group conv golden under: {out_dir}")
        print(f"  x.bin           : fmap fp16 NCHW [{batch},{cin},{hin},{win}]")
        print(f"  filter.bin      : weight FractalZ fp16 {list(weight_fz.shape)}")
        print(f"  bias.bin        : bias fp16 [{cout}]")
        print(f"  golden_out_fp16 : output fp16 [{batch},{cout},{hout},{wout}]")
        return

    # INT8 path (original)
    if args.case_idx not in CASES:
        p.error(f"Case index must be one of {sorted(CASES.keys())}, got {args.case_idx}")

    c = CASES[args.case_idx]
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir).resolve()

    batch, cin, cout = c["batch"], c["cin"], c["cout"]
    hin, win, kh, kw = c["hin"], c["win"], c["kh"], c["kw"]
    groups = c["groups"]
    group_dim = c["group_dim"]
    bias_flag = c["bias_flag"]

    groups_per_core = groups // group_dim
    cin_per_group = cin // groups
    cout_per_group = cout // groups

    # Compute padded cin for fmap.
    # Kernel reads cinAligned_ channels from offset groupIdx * groupsPerCore * groupCin.
    # Layout: [group0 data][group1 data]...[zeros padding], one continuous NCHW buffer.
    cin_aligned_per_block = align_up(groups_per_core * cin_per_group, K0_INT8)
    padded_cin = (group_dim - 1) * groups_per_core * cin_per_group + cin_aligned_per_block

    # Generate data
    fmap = rng.integers(low=-128, high=127, size=(batch, cin, hin, win), dtype=np.int8)
    weight_pt = rng.integers(low=-128, high=127, size=(cout, cin_per_group, kh, kw), dtype=np.int8)

    if bias_flag:
        bias = rng.integers(low=-(2 ** 20), high=2 ** 20, size=(cout,), dtype=np.int32)
    else:
        bias = np.zeros((cout,), dtype=np.int32)

    scale_raw = rng.standard_normal(size=(cout,), dtype=np.float32) * np.float32(0.01)

    # Pad fmap: original NCHW channels followed by zeros for aligned reads
    if padded_cin > cin:
        fmap_padded = np.zeros((batch, padded_cin, hin, win), dtype=np.int8)
        fmap_padded[:, :cin, :, :] = fmap
        write_fmap = fmap_padded
    else:
        write_fmap = fmap

    # Build FractalZ matching kernel's per-group-block layout
    weight_fz = build_weight_fz_kernel_layout(weight_pt, groups, group_dim, kh, kw)

    # Golden: PyTorch grouped conv2d
    x = torch.from_numpy(fmap.astype(np.float32))
    w = torch.from_numpy(weight_pt.astype(np.float32))
    b = torch.from_numpy(bias.astype(np.float32))
    x_pad = F.pad(x, (c["pad_left"], c["pad_right"], c["pad_top"], c["pad_bottom"]))
    acc = F.conv2d(x_pad, w, bias=b,
                   stride=(c["stride_h"], c["stride_w"]),
                   dilation=(c["dilation_h"], c["dilation_w"]),
                   padding=0, groups=groups)
    acc_int32 = acc.round().to(torch.int32).numpy()

    # Scale & quantize to FP16
    scale_masked = fp32_clear_low13_bits(scale_raw)
    scale_u64 = fp32_masked_to_uint64(scale_masked)
    u32 = (scale_u64.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    scale_fp32 = u32.view(np.float32)
    scale_bc = scale_fp32.reshape(1, cout, 1, 1).astype(np.float32)
    out_fp32 = acc_int32.astype(np.float32) * scale_bc
    out_fp16 = out_fp32.astype(np.float16)

    hout, wout = out_fp16.shape[2], out_fp16.shape[3]

    # Verify filter size matches host per-block computation
    g_per_core = groups // group_dim
    g_cin_per_group = cin // groups
    g_cout_per_group = cout // groups
    enlarge_v = lcm(lcm(g_cin_per_group, K0_INT8) // g_cin_per_group,
                    lcm(g_cout_per_group, N0) // g_cout_per_group)
    if enlarge_v > groups:
        enlarge_v = groups
    group_opt_cnt = ceil_div(groups, enlarge_v)
    if group_opt_cnt > 1:
        # GroupOpt: per-opt-group concatenated FZ blocks
        cin_aligned = enlarge_v * g_cin_per_group
        cout_aligned = enlarge_v * g_cout_per_group
        group_cnt = ceil_div(groups, enlarge_v)
        og_per_core_v = group_cnt // group_dim
        k1_per_block = ceil_div(cin_aligned * kh * kw, K0_INT8)
        n1_per_block = cout_aligned // N0
        expected_elems = group_dim * og_per_core_v * k1_per_block * n1_per_block * N0 * K0_INT8
    else:
        cin_aligned = align_up(g_per_core * g_cin_per_group, K0_INT8)
        cout_aligned = align_up(g_per_core * g_cout_per_group, N0)
        k1_per_block = ceil_div(cin_aligned * kh * kw, K0_INT8)
        n1_per_block = cout_aligned // N0
        expected_elems = group_dim * k1_per_block * n1_per_block * N0 * K0_INT8
    assert weight_fz.size == expected_elems, \
        f"FZ size {weight_fz.size} != expected {expected_elems}"

    # Write files
    write_raw(out_dir / "x.bin", write_fmap)
    write_raw(out_dir / "filter.bin", weight_fz)
    write_raw(out_dir / "bias.bin", bias)
    write_raw(out_dir / "scale.bin", scale_u64)
    write_raw(out_dir / "golden_out_fp16.bin", out_fp16)
    write_raw(out_dir / "golden_out_fp32.bin", out_fp32.astype(np.float32))

    # Meta
    meta = {
        "case_idx": args.case_idx,
        "seed": args.seed,
        "groups": groups,
        "group_dim": group_dim,
        "bias_flag": bias_flag,
        "shapes": {
            "fmap_nchw": [batch, cin, hin, win],
            "fmap_padded": list(write_fmap.shape),
            "weight_group_format": [cout, cin_per_group, kh, kw],
            "weight_fractalz": list(weight_fz.shape),
            "bias": [int(cout)],
            "scale": [int(cout)],
            "out_nchw": [batch, cout, hout, wout],
        },
        "conv": {
            "stride_h": c["stride_h"], "stride_w": c["stride_w"],
            "pad_top": c["pad_top"], "pad_bottom": c["pad_bottom"],
            "pad_left": c["pad_left"], "pad_right": c["pad_right"],
            "dilation_h": c["dilation_h"], "dilation_w": c["dilation_w"],
            "groups": groups,
        },
        "fractalz": {
            "group_dim": int(group_dim),
            "groups_per_core": int(g_per_core),
            "cin_aligned_per_block": int(cin_aligned),
            "cout_aligned_per_block": int(cout_aligned),
            "k1_per_block": int(k1_per_block),
            "n1_per_block": int(n1_per_block),
            "total_elems": int(weight_fz.size),
        },
    }

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))
    print(f"Wrote group conv golden under: {out_dir}")
    print(f"  x.bin           : fmap int8 NCHW [{batch},{cin},{hin},{win}]")
    print(f"  filter.bin      : weight FractalZ int8 {list(weight_fz.shape)}")
    print(f"  bias.bin        : bias int32 [{cout}] (bias_flag={bias_flag})")
    print(f"  scale.bin       : scale uint64 [{cout}]")
    print(f"  golden_out_fp16 : output fp16 [{batch},{cout},{hout},{wout}]")


if __name__ == "__main__":
    main()
