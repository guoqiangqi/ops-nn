#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
import torch_npu
from pathlib import Path


def _get_op():
    so_path = Path(__file__).with_name("optimized_transducer_ascend_ops.abi3.so")
    torch.ops.load_library(str(so_path))
    return torch.ops.optimized_transducer.rnnt_loss


def test_optimized_transducer():
    """ optimized_transducer 调用测试"""

    # 设置设备
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)

    # 准备测试数据
    batch_size = 2
    vocab_size = 5  # 词汇表大小（包含 blank）
    max_target_len = 3
    max_time = 4

    # logits: (B, T, U, V)
    logits = torch.randn(batch_size, max_time, max_target_len + 1, vocab_size, dtype=torch.float32, device=device)

    # targets: (B, U-1) - 目标序列（不包含 blank）
    targets = torch.randint(0, vocab_size - 1, (batch_size, max_target_len), dtype=torch.int64, device=device)

    # logit_lengths: (B,) - encoder 有效长度
    logit_lengths = torch.tensor([max_time, max_time], dtype=torch.int64, device=device)

    # target_lengths: (B,) - target 真实长度
    target_lengths = torch.tensor([max_target_len, max_target_len - 1], dtype=torch.int64, device=device)

    # blank_id: -1 表示最后一个 class
    blank_id = vocab_size-1

    op = _get_op()

    print("=" * 50)
    print(f"Optimized Transducer 调用测试")
    print("=" * 50)
    print(f"Batch size: {batch_size}")
    print(f"Vocab size: {vocab_size}")
    print(f"logits shape: {logits.shape}")
    print(f"targets shape: {targets.shape}")
    print(f"logit_lengths: {logit_lengths}")
    print(f"target_lengths: {target_lengths}")
    print(f"blank_id: {blank_id}")
    print("-" * 50)

    # 调用算子
    try:
        loss = op(
            logits,
            targets,
            logit_lengths,
            target_lengths,
            blank_id,
        )

        print("✓ 算子执行成功")
        print(f"Loss shape: {loss.shape}")
        print(f"Loss values: {loss.cpu().numpy()}")
        print("=" * 50)

        return True
    except Exception as e:
        print(f"✗ 算子执行失败: {e}")
        print("=" * 50)
        return False


if __name__ == "__main__":
    test_optimized_transducer()

