# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details when using this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
probe_large_bt_precision — 测试数据生成（高性能模式，大 BT 规约精度穿刺）

用法：python3 gen_data.py <caseDir> <BT> <V> <H> [seed]

生成（全部小端 raw .bin）：
  input/params.txt      "BT V H maskBytes"
  input/input.bin       fp16 [paddedBt, H]（行 [BT, paddedBt) 补零：wgrad K 维填充项贡献 0；
                        paddedBt = alignUp(BT,128)，probe_highperf_bf16 F-4 实证口径）
  input/weight.bin      fp16 [V, H]
  input/softmax.bin     fp32 [BT, V]  softmaxOptional（高性能模式 P 来源：每行合法概率分布）
  input/grad.bin        fp32 [BT]
  input/targetmask.bin  uint8 [ceil(BT/8)]（LSB-first；尾部 padding bit 置 1 —— 上游契约；
                        kernel 仅读前 BT 个 bit）
  input/maskedtarget.bin int64 [BT]（范围内 ∈ [0,V)，越界为 0）
  golden_input_grad.bin / golden_weight_grad.bin  fp16（spec formula FP64 高精度 golden）

golden 严格按 spec.yaml math_semantics.formula（高性能模式：P = softmaxOptional 按值直通）：
  U = P·grad[:,None] − onehot(maskedTarget)·(1−maskBit)[:,None]
  inputGrad = (U·weight).astype(fp16)；weightGrad = (U^T·input).astype(fp16)
  ↑ P 取 softmax.bin 的 fp32 位模式转 FP64（按值原样消费口径）；input/weight 取 fp16 位模式转 FP64
  ↑ weightGrad 为对 BT 维求和的规约型输出（K=BT 大 K）—— golden FP64 与 kernel FP32 固定序累加的
    差异即本穿刺的精度测量对象
"""
import os
import sys

import numpy as np


def align_up(x, a):
    return (x + a - 1) // a * a


def gen_case(case_dir, bt, v, h, seed):
    os.makedirs(os.path.join(case_dir, "input"), exist_ok=True)
    os.makedirs(os.path.join(case_dir, "output"), exist_ok=True)
    padded_bt = align_up(bt, 128)  # U/input K 维零填充行数（F-4 实证口径）
    mask_bytes = (bt + 7) // 8
    rng = np.random.default_rng(seed)

    # ── 输入张量 ──
    input_pad = np.zeros((padded_bt, h), dtype=np.float16)
    input_pad[:bt, :] = (rng.uniform(-0.5, 0.5, size=(bt, h))).astype(np.float16)
    weight = (rng.uniform(-0.5, 0.5, size=(v, h))).astype(np.float16)
    grad = rng.standard_normal(bt).astype(np.float32)

    # ── softmaxOptional [BT, V] fp32（每行合法概率分布：max-shift 数值稳定 softmax）──
    logits = rng.uniform(-4.0, 4.0, size=(bt, v)).astype(np.float32)
    lmax = logits.max(axis=1)
    e = np.exp(logits - lmax[:, None])
    softmax = (e / e.sum(axis=1)[:, None]).astype(np.float32)
    assert np.allclose(softmax.sum(axis=1), 1.0, atol=1e-5), "P 行和必须为 1（合法概率分布）"

    # ── targetMask（LSB-first 位图；bit=1 ⟺ 越界；padding bit 置 1）+ maskedTarget ──
    out_of_range = rng.random(bt) < 0.4  # 约四成样本越界，双路径（减 1/不减）都覆盖
    if bt >= 8:  # 保证两路径都有足够样本
        out_of_range[0] = False
        out_of_range[1] = True
    mask_bits = out_of_range.astype(np.uint8)
    target_mask = np.zeros(align_up(bt, 8), dtype=np.uint8)
    for i in range(align_up(bt, 8)):
        if i < bt:
            target_mask[i >> 3] |= mask_bits[i] << (i & 7)
        else:
            target_mask[i >> 3] |= 1 << (i & 7)  # 尾部 padding bit 置 1（上游契约）
    target_mask = target_mask[:mask_bytes].copy()

    masked_target = np.zeros(bt, dtype=np.int64)
    for i in range(bt):
        masked_target[i] = 0 if out_of_range[i] else int(rng.integers(0, v))

    # ── golden（FP64；高性能模式 P=softmax 按值直通 —— fp32 位模式无损转 FP64）──
    p64 = softmax.astype(np.float64)          # P：与 kernel 消费相同位模式（按值原样消费）
    x64 = input_pad[:bt, :].astype(np.float64)  # input：fp16 位模式无损转 FP64
    w64 = weight.astype(np.float64)
    g64 = grad.astype(np.float64)
    mask_bit_f = mask_bits.astype(np.float64)
    onehot = np.zeros((bt, v), dtype=np.float64)
    clipped = np.clip(masked_target.astype(np.int64), 0, v - 1)
    onehot[np.arange(bt), clipped] = 1.0
    u = p64 * g64[:, None] - onehot * (1.0 - mask_bit_f)[:, None]
    golden_ig = (u @ w64).astype(np.float16)
    golden_wg = (u.T @ x64).astype(np.float16)  # K=BT 大 K 规约（本穿刺核心测量对象）

    # ── 落盘 ──
    input_pad.tofile(os.path.join(case_dir, "input", "input.bin"))
    weight.tofile(os.path.join(case_dir, "input", "weight.bin"))
    softmax.tofile(os.path.join(case_dir, "input", "softmax.bin"))
    grad.tofile(os.path.join(case_dir, "input", "grad.bin"))
    target_mask.tofile(os.path.join(case_dir, "input", "targetmask.bin"))
    masked_target.tofile(os.path.join(case_dir, "input", "maskedtarget.bin"))
    golden_ig.tofile(os.path.join(case_dir, "golden_input_grad.bin"))
    golden_wg.tofile(os.path.join(case_dir, "golden_weight_grad.bin"))
    with open(os.path.join(case_dir, "input", "params.txt"), "w") as f:
        f.write(f"{bt} {v} {h} {mask_bytes}\n")

    print(f"[gen] case={case_dir} BT={bt} V={v} H={h} paddedBt={padded_bt} maskBytes={mask_bytes} "
          f"outOfRange={int(out_of_range.sum())}/{bt} "
          f"| golden_ig range=[{golden_ig.min():.3f},{golden_ig.max():.3f}] "
          f"| golden_wg range=[{golden_wg.min():.3f},{golden_wg.max():.3f}] "
          f"（wg 为对 BT={bt} 维求和的规约输出）")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print(__doc__)
        sys.exit(1)
    case_dir = sys.argv[1]
    bt, v, h = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
    assert v >= 128, "spec: V >= 128"
    gen_case(case_dir, bt, v, h, seed)
