# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on using this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
probe_memsave_fp16_int64 — 测试数据生成（省显存模式）

用法：python3 gen_data.py <caseDir> <BT> <V> <H> [seed]

生成（全部小端 raw .bin）：
  input.bin          fp16 [btPad, H]  （行 [BT, btPad) 补零：wgrad K=btPad 补零项贡献 0）
  weight.bin          fp16 [V, H]
  grad.bin            fp32 [BT]
  target_mask.bin     uint8 [ceil(BT/8)]（LSB-first；尾部 padding bit 置 1 —— 上游契约；
                                        穿刺点：kernel 仅读前 BT 个 bit）
  masked_target.bin   int64 [BT]（范围内 ∈ [0,V)，越界为 0）
  logits_max.bin      fp32 [BT]（给定全局行 max —— 上游 all-reduce 结果模拟，fp64 精确后存 fp32）
  sum_exp.bin         fp32 [BT]（给定全局 exp 行和，同上）
  meta.txt            "BT V H btPad"
  golden_input_grad.bin / golden_weight_grad.bin  fp16（spec formula FP64 高精度 golden）

golden 严格按 spec.yaml math_semantics.formula（省显存 canonical）：
  P = exp(input·weight^T − logitsMax) / sumExpLogits   ← 使用给定的 fp32 值（AP-004 口径）
  U = P·grad[:,None] − onehot·(1−maskBit)[:,None]
  inputGrad = (U·weight).astype(fp16)；weightGrad = (U^T·input).astype(fp16)
"""
import os
import sys

import numpy as np


def align_up(x, a):
    return (x + a - 1) // a * a


def gen_case(case_dir, bt, v, h, seed):
    os.makedirs(case_dir, exist_ok=True)
    os.makedirs(os.path.join(case_dir, "output"), exist_ok=True)
    bt_pad = align_up(bt, 16)
    mask_bytes = (bt + 7) // 8
    rng = np.random.default_rng(seed)

    # ── 输入张量 ──
    input_pad = np.zeros((bt_pad, h), dtype=np.float16)
    input_pad[:bt, :] = (rng.uniform(-0.5, 0.5, size=(bt, h))).astype(np.float16)
    weight = (rng.uniform(-0.5, 0.5, size=(v, h))).astype(np.float16)
    grad = rng.standard_normal(bt).astype(np.float32)

    # ── targetMask（LSB-first 位图；bit=1 ⟺ 越界；padding bit 置 1）──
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

    # ── 给定的全局 max/sum（fp64 精确计算后存 fp32，模拟上游 all-reduce 结果）──
    x64 = input_pad[:bt, :].astype(np.float64)
    w64 = weight.astype(np.float64)
    logits64 = x64 @ w64.T
    max64 = logits64.max(axis=1)
    sum64 = np.exp(logits64 - max64[:, None]).sum(axis=1)
    logits_max = max64.astype(np.float32)
    sum_exp = sum64.astype(np.float32)

    # ── golden（FP64 → 按 spec formula；P 使用给定的 fp32 max/sum 值）──
    p = np.exp(logits64 - logits_max.astype(np.float64)[:, None]) / sum_exp.astype(np.float64)[:, None]
    mask_bit_f = mask_bits.astype(np.float64)
    onehot = np.zeros((bt, v), dtype=np.float64)
    clipped = np.clip(masked_target.astype(np.int64), 0, v - 1)
    onehot[np.arange(bt), clipped] = 1.0
    u = p * grad.astype(np.float64)[:, None] - onehot * (1.0 - mask_bit_f)[:, None]
    golden_ig = (u @ w64).astype(np.float16)
    golden_wg = (u.T @ x64).astype(np.float16)

    # ── 落盘 ──
    input_pad.tofile(os.path.join(case_dir, "input.bin"))
    weight.tofile(os.path.join(case_dir, "weight.bin"))
    grad.tofile(os.path.join(case_dir, "grad.bin"))
    target_mask.tofile(os.path.join(case_dir, "target_mask.bin"))
    masked_target.tofile(os.path.join(case_dir, "masked_target.bin"))
    logits_max.tofile(os.path.join(case_dir, "logits_max.bin"))
    sum_exp.tofile(os.path.join(case_dir, "sum_exp.bin"))
    golden_ig.tofile(os.path.join(case_dir, "golden_input_grad.bin"))
    golden_wg.tofile(os.path.join(case_dir, "golden_weight_grad.bin"))
    with open(os.path.join(case_dir, "meta.txt"), "w") as f:
        f.write(f"{bt} {v} {h} {bt_pad}\n")

    print(f"[gen] case={case_dir} BT={bt} V={v} H={h} btPad={bt_pad} maskBytes={mask_bytes} "
          f"outOfRange={int(out_of_range.sum())}/{bt} "
          f"logitsRange=[{logits64.min():.2f},{logits64.max():.2f}] "
          f"pRowSum≈1.0 | golden_ig range=[{golden_ig.min():.3f},{golden_ig.max():.3f}] "
          f"| golden_wg range=[{golden_wg.min():.3f},{golden_wg.max():.3f}]")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print(__doc__)
        sys.exit(1)
    case_dir = sys.argv[1]
    bt, v, h = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
    assert v >= 128, "spec: V >= 128"
    gen_case(case_dir, bt, v, h, seed)
