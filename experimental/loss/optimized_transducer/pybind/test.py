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
    """获取 rnnt_loss 函数 (pybind11 模块方式)"""
    import sys
    
    # 将当前目录加入路径
    current_dir = str(Path(__file__).parent)
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    
    # 直接导入 pybind11 模块
    import optimized_transducer_ascend_ops
    return optimized_transducer_ascend_ops.rnnt_loss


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
    max_u = max_target_len + 1  # U = target_len + 1

    # 计算压缩格式的总位置数: Σ(T_i * U_i)
    # 这里简化为所有样本使用相同的 T 和 U
    total_positions = batch_size * max_time * max_u

    # logits: [Σ(T*U), V] - 2D 压缩格式
    logits = torch.randn(total_positions, vocab_size, dtype=torch.float32, device=device)

    # targets: (B, maxU) - 目标序列
    targets = torch.randint(0, vocab_size - 1, (batch_size, max_target_len), dtype=torch.int32, device=device)

    # logit_lengths: (B,) - encoder 有效长度
    logit_lengths = torch.tensor([max_time, max_time], dtype=torch.int32, device=device)

    # target_lengths: (B,) - target 真实长度
    target_lengths = torch.tensor([max_target_len, max_target_len], dtype=torch.int32, device=device)

    # blank_id: 0 表示 blank token
    blank_id = 0

    op = _get_op()

    print("=" * 50)
    print(f"Optimized Transducer 调用测试")
    print("=" * 50)
    print(f"Batch size: {batch_size}")
    print(f"Vocab size: {vocab_size}")
    print(f"Total positions (Σ T*U): {total_positions}")
    print(f"logits shape: {logits.shape}  (压缩格式 [Σ(T*U), V])")
    print(f"targets shape: {targets.shape}")
    print(f"logit_lengths: {logit_lengths}")
    print(f"target_lengths: {target_lengths}")
    print(f"blank_id: {blank_id}")
    print("-" * 50)

    # 调用算子
    try:
        loss, grad = op(
            logits,
            targets,
            logit_lengths,
            target_lengths,
            blank_id,
        )

        print("✓ 算子执行成功")
        print(f"Loss shape: {loss.shape}")
        print(f"Loss values: {loss.cpu().numpy()}")
        print(f"Grad shape: {grad.shape}")
        print(f"Grad first 5 values: {grad.flatten()[:5].cpu().numpy()}")
        print("=" * 50)

        return True
    except Exception as e:
        import traceback
        print(f"✗ 算子执行失败: {e}")
        traceback.print_exc()
        print("=" * 50)
        return False


if __name__ == "__main__":
    test_optimized_transducer()

