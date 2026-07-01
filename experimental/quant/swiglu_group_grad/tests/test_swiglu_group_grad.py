#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import traceback
import torch
import torch_npu
import ascend_ops_nn
import ascend_ops_nn.quant.swiglu_group_grad.swiglu_group_grad_converter  # noqa: F401


DEVICE = "npu:0"


def test_basic():
    grad_y = torch.randn(8, 128, dtype=torch.float16).to(DEVICE)
    x = torch.randn(8, 256, dtype=torch.float16).to(DEVICE)
    grad_x, grad_w = torch.ops.ascend_ops_nn.swiglu_group_grad(grad_y, x, clamp_limit=0.0)
    assert grad_x.shape == x.shape
    print(f"[OK] eager basic: grad_x={grad_x.shape}, grad_w={grad_w}")


def test_with_weight():
    grad_y = torch.randn(8, 128, dtype=torch.float16).to(DEVICE)
    x = torch.randn(8, 256, dtype=torch.float16).to(DEVICE)
    weight = torch.randn(8, 1, dtype=torch.float32).to(DEVICE)
    y_origin = torch.randn(8, 128, dtype=torch.float16).to(DEVICE)
    grad_x, grad_w = torch.ops.ascend_ops_nn.swiglu_group_grad(
        grad_y, x, weight=weight, y_origin=y_origin, clamp_limit=5.0)
    assert grad_x.shape == x.shape
    assert grad_w.shape == weight.shape
    print(f"[OK] eager+weight: grad_x={grad_x.shape}, grad_w={grad_w.shape}")


def test_with_group_index():
    grad_y = torch.randn(16, 64, dtype=torch.float32).to(DEVICE)
    x = torch.randn(16, 128, dtype=torch.float32).to(DEVICE)
    group_index = torch.tensor([5, 6, 5], dtype=torch.int64).to(DEVICE)
    grad_x, grad_w = torch.ops.ascend_ops_nn.swiglu_group_grad(
        grad_y, x, group_index=group_index, clamp_limit=3.0)
    assert grad_x.shape == x.shape
    print(f"[OK] eager+group_index: grad_x={grad_x.shape}")


def test_bf16():
    grad_y = torch.randn(8, 256, dtype=torch.bfloat16).to(DEVICE)
    x = torch.randn(8, 512, dtype=torch.bfloat16).to(DEVICE)
    grad_x, grad_w = torch.ops.ascend_ops_nn.swiglu_group_grad(grad_y, x, clamp_limit=7.0)
    assert grad_x.shape == x.shape
    print(f"[OK] eager bf16: grad_x={grad_x.shape}")


def test_graph():
    import torchair
    from torchair.configs.compiler_config import CompilerConfig

    clamp_limit = 5.0

    class Net(torch.nn.Module):
        def forward(self, grad_y, x, weight, y_origin):
            return torch.ops.ascend_ops_nn.swiglu_group_grad(
                grad_y, x, weight=weight, y_origin=y_origin, clamp_limit=clamp_limit)

    grad_y = torch.randn(8, 128, dtype=torch.float16).to(DEVICE)
    x = torch.randn(8, 256, dtype=torch.float16).to(DEVICE)
    weight = torch.randn(8, 1, dtype=torch.float32).to(DEVICE)
    y_origin = torch.randn(8, 128, dtype=torch.float16).to(DEVICE)

    config = CompilerConfig()
    config.mode = "reduce-overhead"
    backend = torchair.get_npu_backend(compiler_config=config)
    net = torch.compile(Net().to(DEVICE), fullgraph=True, backend=backend, dynamic=False)
    grad_x, grad_w = net(grad_y, x, weight, y_origin)
    assert grad_x.shape == x.shape
    assert grad_w.shape == weight.shape
    print(f"[OK] graph: grad_x={grad_x.shape}, grad_w={grad_w.shape}")


if __name__ == "__main__":
    tests = [
        ("eager basic", test_basic),
        ("eager+weight", test_with_weight),
        ("eager+group_index", test_with_group_index),
        ("eager bf16", test_bf16),
        ("graph", test_graph),
    ]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"[PASS] {name}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {name}: {e}")
            traceback.print_exc()
            print()
    print(f"\n{'='*50}")
    print(f"Total: {len(tests)}  PASS: {passed}  FAIL: {failed}")
    print(f"{'='*50}")
