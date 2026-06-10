# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest
import torch


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
class TestAutogradBasic:

    def test_forward_computation(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float32).npu()
        x2 = torch.randn(32, 16, dtype=torch.float32).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        result_cpu = torch.matmul(x1.cpu(), x2.cpu())
        assert torch.allclose(result.cpu(), result_cpu, rtol=1e-5, atol=1e-5)

    def test_backward_computation(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float32, requires_grad=True).npu()
        x2 = torch.randn(32, 16, dtype=torch.float32, requires_grad=True).npu()
        output = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        loss = output.sum()
        loss.backward()
        assert x1.grad is not None
        assert x2.grad is not None

    def test_gradient_shape(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float32, requires_grad=True).npu()
        x2 = torch.randn(32, 16, dtype=torch.float32, requires_grad=True).npu()
        output = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        loss = output.sum()
        loss.backward()
        assert x1.grad.shape == x1.shape
        assert x2.grad.shape == x2.shape

    def test_requires_grad_false(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float32, requires_grad=False).npu()
        x2 = torch.randn(32, 16, dtype=torch.float32, requires_grad=True).npu()
        output = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        loss = output.sum()
        loss.backward()
        assert x1.grad is None
        assert x2.grad is not None

    def test_gradient_accumulation(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float32, requires_grad=True).npu()
        x2 = torch.randn(32, 16, dtype=torch.float32, requires_grad=True).npu()
        output = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        loss1 = output.sum()
        loss1.backward()
        grad1 = x1.grad.clone()
        x1.grad.zero_()
        output = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        loss2 = output.sum()
        loss2.backward()
        assert x1.grad is not None


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
class TestAutogradAccuracy:

    def test_gradient_accuracy_vs_cpu(self):
        import torch_npu
        x1_cpu = torch.randn(16, 32, dtype=torch.float32, requires_grad=True)
        x2_cpu = torch.randn(32, 16, dtype=torch.float32, requires_grad=True)
        output_cpu = torch.matmul(x1_cpu, x2_cpu)
        loss_cpu = output_cpu.sum()
        loss_cpu.backward()
        x1_npu = x1_cpu.detach().clone().npu().requires_grad_()
        x2_npu = x2_cpu.detach().clone().npu().requires_grad_()
        output_npu = torch.ops.cann_ops_nn.fused_mat_mul(x1_npu, x2_npu)
        loss_npu = output_npu.sum()
        loss_npu.backward()
        assert torch.allclose(x1_npu.grad.cpu(), x1_cpu.grad, rtol=1e-5, atol=1e-5)
        assert torch.allclose(x2_npu.grad.cpu(), x2_cpu.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="mat_mul_v3算子未注册Autograd kernel，反向传播不支持")
class TestAutogradMatMul:

    def test_mat_mul_backward_computation(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float32, requires_grad=True).npu()
        x2 = torch.randn(32, 16, dtype=torch.float32, requires_grad=True).npu()
        output = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        loss = output.sum()
        loss.backward()
        assert x1.grad is not None
        assert x2.grad is not None
        assert x1.grad.shape == x1.shape
        assert x2.grad.shape == x2.shape
