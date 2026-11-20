# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on how to use this file.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# probe_highperf_fp16_int32 测试数据生成
# 用法：python3 gen_data.py <BT> <V> <H>
#
# dtype 契约（TilingKey(mode=highPerf, dtype=fp16, idx=int32)）：
#   softmax/grad  FP32；input/weight FP16（两输出 FP16）；targetMask UINT8（LSB-first 位图）；
#   maskedTarget INT32 + INT64 双份（同值，供 TilingKey 收敛对照双跑）
# 位图契约（REQUIREMENTS §11）：bit=1 ⟺ 越出本卡分片；alignNum=(BT+7)//8*8，padding bit 置 1
# golden：CPU FP64 按高性能模式公式（P=softmaxOptional 直通）计算，输出前舍入 FP16
# ============================================================================

import sys

import numpy as np

import os


def gen(bt, v, h):
    rng = np.random.default_rng(20261120)

    os.makedirs("input", exist_ok=True)
    os.makedirs("output/int32", exist_ok=True)
    os.makedirs("output/int64", exist_ok=True)

    # ---- 输入 ----
    grad = (rng.standard_normal(bt).astype(np.float32) * 1.0)
    input_ = (rng.standard_normal((bt, h)).astype(np.float32) * 0.5).astype(np.float16)
    weight = (rng.standard_normal((v, h)).astype(np.float32) * 0.5).astype(np.float16)

    # softmaxOptional：正态 logits 的行 softmax（FP32 存储；本算子按值直通消费）
    logits64 = input_.astype(np.float64) @ weight.astype(np.float64).T
    logitsMax = logits64.max(axis=1, keepdims=True)
    e = np.exp(logits64 - logitsMax)
    softmax64 = e / e.sum(axis=1, keepdims=True)
    softmax = softmax64.astype(np.float32)

    # maskedTarget / targetMask：约 30% 样本越界（bit=1，maskedTarget=0），其余范围内随机
    outOfRange = rng.random(bt) < 0.3
    maskedTarget = rng.integers(0, v, size=bt).astype(np.int64)
    maskedTarget[outOfRange] = 0

    # 位图 LSB-first 打包，padding bit 置 1（REQUIREMENTS §11 生产语义）
    alignNum = (bt + 7) // 8 * 8
    bits = np.zeros(alignNum, dtype=bool)
    bits[:bt] = outOfRange
    bits[bt:] = True
    targetMask = np.packbits(bits, bitorder="little").astype(np.uint8)

    grad.tofile("input/grad_f32.bin")
    input_.tofile("input/input_f16.bin")
    weight.tofile("input/weight_f16.bin")
    softmax.tofile("input/softmax_f32.bin")
    targetMask.tofile("input/target_mask_u8.bin")
    maskedTarget.astype(np.int32).tofile("input/masked_target_i32.bin")
    maskedTarget.astype(np.int64).tofile("input/masked_target_i64.bin")

    # ---- golden：CPU FP64，高性能模式（P 直通）----
    maskBit = np.unpackbits(targetMask, bitorder="little")[:bt].astype(np.float64)
    maskedIdx = np.clip(maskedTarget, 0, v - 1)
    onehot = np.zeros((bt, v), dtype=np.float64)
    onehot[np.arange(bt), maskedIdx] = 1.0
    u = softmax64 * grad.astype(np.float64).reshape(bt, 1) - onehot * (1.0 - maskBit).reshape(bt, 1)
    inputGrad = (u @ weight.astype(np.float64)).astype(np.float16)
    weightGrad = (u.T @ input_.astype(np.float64)).astype(np.float16)

    inputGrad.tofile("output/golden_input_grad_f16.bin")
    weightGrad.tofile("output/golden_weight_grad_f16.bin")
    u.astype(np.float16).tofile("output/golden_u_f16.bin")  # U 物化中间量（GEMM 输入面舍入契约）

    # 辅助信息：值域统计（供精度分析）
    print(f"gen_data: BT={bt} V={v} H={h}")
    print(f"  outOfRange={outOfRange.sum()}/{bt}, maskBytes={targetMask.size}, alignNum={alignNum}")
    print(f"  |grad| max={np.abs(grad).max():.4f}, softmax range [{softmax.min():.3e},{softmax.max():.3e}]")
    print(f"  |u| max={np.abs(u).max():.4f}, |golden inputGrad| max={np.abs(inputGrad.astype(np.float64)).max():.4f}")
    print(f"  |golden weightGrad| max={np.abs(weightGrad.astype(np.float64)).max():.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python3 gen_data.py <BT> <V> <H>")
        sys.exit(1)
    gen(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
