#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# gen_data.py — probe_regbase_vector 穿刺数据生成
#   correct 子命令：4 个正确性 case（小 shape，覆盖正常/V=128 下界/BT 非 8 倍数位图尾块/大 BT 主 case）
#   perf 子命令：典型负载 BT=8192、V=16384、H=4096（REQUIREMENTS §10.1 画像）
#
# 数学（spec.yaml 高性能模式 P 直通，与 kernel A/B 路径一致）：
#   U[i,j] = softmax[i,j]*grad[i] − 1{j==maskedTarget[i]}·(1−maskBit[i])
#   golden U：FP32 计算链（Muls→减 one-hot）→ fp16 就近舍入（np.float16 RNE = CAST_RINT）
#
# 位图口径（spec §11）：LSB-first，bit=1 ⟺ 越界；尾部 padding bit 置 1，kernel 仅读前 BT bit。

import os
import sys
import struct
import numpy as np

RTOL = 1.953125e-3  # 2^-9（spec fp16）
ATOL = 1.953125e-3

CASES = [
    ("case1_normal", 64, 256, 128),      # 正常 shape（16 对齐主 case）
    ("case2_v128", 16, 128, 64),         # V=128 下界
    ("case3_bt13", 13, 128, 64),         # BT 非 8 倍数：位图 2 字节，padding bit 置 1
    ("case4_bigbt", 8192, 128, 4),       # 大 BT 主 case（Vector 段多核 512 行 tile @rb16）
]

PERF_SHAPE = (8192, 16384, 4096)  # BT, V, H（REQUIREMENTS §10.1 典型画像）


def write_bin(path, arr):
    arr.tofile(path)


def gen_inputs(rng, bt, v):
    """生成 softmax/grad/mask/idx 与 golden U（FP32 链 → fp16 RNE）"""
    # softmax：行归一化概率（FP32；值域 (0,1)）
    logits = rng.uniform(-3.0, 3.0, size=(bt, v)).astype(np.float32)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    softmax = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    # grad：FP32，[0.5, 2.0)
    grad = rng.uniform(0.5, 2.0, size=bt).astype(np.float32)
    # 30% 越界（bit=1，maskedTarget=0）；70% 范围内随机
    oob = rng.random(bt) < 0.3
    idx = rng.integers(0, v, size=bt).astype(np.int64)
    idx[oob] = 0
    # 位图（LSB-first；padding bit 置 1）
    mask_bytes = (bt + 7) // 8
    bits = np.zeros(mask_bytes * 8, dtype=np.uint8)
    bits[:bt] = oob.astype(np.uint8)
    bits[bt:] = 1  # padding 置 1（越界语义；kernel 仅读前 bt bit）
    mask = np.packbits(bits, bitorder="little")
    # golden U：FP32 链（P·g → one-hot 减）→ fp16 RNE（与 kernel CAST_RINT 一致）
    # one-hot 减（范围内 bit=0 → upd=1 减 1；越界 bit=1 → upd=0 不减）
    u32 = softmax * grad[:, None]
    upd = (1.0 - bits[:bt].astype(np.float32))  # [bt]
    u32[np.arange(bt), idx] -= upd
    u_golden = u32.astype(np.float16)
    return softmax, grad, mask, idx, u_golden


def gen_case(base, name, bt, v, h):
    d = os.path.join(base, name)
    os.makedirs(os.path.join(d, "input"), exist_ok=True)
    rng = np.random.default_rng(42 + bt + v)
    softmax, grad, mask, idx, u_golden = gen_inputs(rng, bt, v)
    with open(os.path.join(d, "input", "params.txt"), "w") as f:
        f.write(f"{bt} {v} {h} {(bt + 7) // 8}\n")
    write_bin(os.path.join(d, "input", "softmax_f32.bin"), softmax)
    write_bin(os.path.join(d, "input", "grad_f32.bin"), grad)
    write_bin(os.path.join(d, "input", "target_mask_u8.bin"), mask)
    write_bin(os.path.join(d, "input", "masked_target_i64.bin"), idx)
    write_bin(os.path.join(d, "golden_u_f16.bin"), u_golden)
    print(f"[gen] {name}: bt={bt} v={v} h={h} maskBytes={(bt + 7) // 8} oob_ratio~0.3")


def gen_correct(base):
    for name, bt, v, h in CASES:
        gen_case(base, name, bt, v, h)


def gen_perf(base):
    """性能 case：BT=8192 V=16384 H=4096（softmax 512MB 分块生成；golden 由 verify 现算）"""
    bt, v, h = PERF_SHAPE
    d = os.path.join(base, "perf_shape")
    os.makedirs(os.path.join(d, "input"), exist_ok=True)
    with open(os.path.join(d, "input", "params.txt"), "w") as f:
        f.write(f"{bt} {v} {h} {(bt + 7) // 8}\n")
    rng = np.random.default_rng(2026)

    # softmax FP32 [bt, v]（512MB，分块生成，行归一化）
    path = os.path.join(d, "input", "softmax_f32.bin")
    chunk = 512  # 行/块
    with open(path, "wb") as f:
        for r0 in range(0, bt, chunk):
            rows = min(chunk, bt - r0)
            logits = rng.uniform(-3.0, 3.0, size=(rows, v)).astype(np.float32)
            logits -= logits.max(axis=1, keepdims=True)
            e = np.exp(logits)
            p = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
            p.tofile(f)
    print(f"[gen] perf softmax_f32.bin done ({bt}x{v} fp32)")

    grad = rng.uniform(0.5, 2.0, size=bt).astype(np.float32)
    write_bin(os.path.join(d, "input", "grad_f32.bin"), grad)
    oob = rng.random(bt) < 0.3
    idx = rng.integers(0, v, size=bt).astype(np.int64)
    idx[oob] = 0
    mask_bytes = (bt + 7) // 8
    bits = np.zeros(mask_bytes * 8, dtype=np.uint8)
    bits[:bt] = oob.astype(np.uint8)
    bits[bt:] = 1
    write_bin(os.path.join(d, "input", "target_mask_u8.bin"), np.packbits(bits, bitorder="little"))
    write_bin(os.path.join(d, "input", "masked_target_i64.bin"), idx)

    # GEMM 输入：U 初始（随机，GEMM 计时用，数值与耗时无关）/ weight / input（fp16）
    scale = 0.05
    u_path = os.path.join(d, "input", "u_init_f16.bin")
    with open(u_path, "wb") as f:
        for r0 in range(0, bt, chunk):
            rows = min(chunk, bt - r0)
            (rng.standard_normal((rows, v)) * scale).astype(np.float16).tofile(f)
    write_bin(os.path.join(d, "input", "weight_f16.bin"),
              (rng.standard_normal((v, h)) * scale).astype(np.float16))
    write_bin(os.path.join(d, "input", "input_f16.bin"),
              (rng.standard_normal((bt, h)) * scale).astype(np.float16))
    print(f"[gen] perf GEMM inputs done (u/weight/input fp16)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: gen_data.py <correct|perf|all> <baseDir>")
        sys.exit(1)
    mode, base = sys.argv[1], sys.argv[2]
    os.makedirs(base, exist_ok=True)
    if mode in ("correct", "all"):
        gen_correct(base)
    if mode in ("perf", "all"):
        gen_perf(base)
    print("[gen] all done")
