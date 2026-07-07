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
import torch_npu


VALID_DTYPES = [torch.float16, torch.bfloat16]

SHAPES_2D = [
    (16, 64),
    (32, 128),
    (64, 256),
    (128, 512),
]

SHAPES_3D = [
    (2, 16, 64),
    (4, 32, 128),
    (8, 64, 256),
]

SHAPES_4D = [
    (2, 4, 16, 64),
    (4, 2, 32, 128),
]

EPSILON_VALUES = [1e-6, 1e-5, 1e-3]


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
class TestRmsNormDynamicQuantBasic:

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    @pytest.mark.parametrize("rows,hidden", SHAPES_2D)
    def test_2d_basic(self, dtype, rows, hidden):
        """测试基本的2D输入"""
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

        # 检查输出形状
        assert y.shape == x.shape, f"y shape {y.shape} != x shape {x.shape}"
        assert scale.shape == (rows,), f"scale shape {scale.shape} != expected ({rows},)"

        # 检查输出数据类型
        assert y.dtype == torch.int8, f"y dtype {y.dtype} != int8"
        assert scale.dtype == torch.float32, f"scale dtype {scale.dtype} != float32"

        # 检查输出设备
        assert y.device.type in ("npu", "privateuseone"), f"y device {y.device} not NPU"
        assert scale.device.type in ("npu", "privateuseone"), f"scale device {y.device} not NPU"

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_output_properties(self, dtype):
        """测试输出基本属性"""
        rows, hidden = 16, 64
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

        assert y.dtype == torch.int8
        assert scale.dtype == torch.float32
        assert y.shape == torch.Size([rows, hidden])
        assert scale.shape == torch.Size([rows])

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_with_random_gamma(self, dtype):
        """测试随机 gamma 权重"""
        rows, hidden = 16, 64
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.randn(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

        assert y.shape == x.shape
        assert y.dtype == torch.int8
        assert scale.shape == (rows,)
        assert scale.dtype == torch.float32

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    @pytest.mark.parametrize("epsilon", EPSILON_VALUES)
    def test_different_epsilon(self, dtype, epsilon):
        """测试不同的 epsilon 值"""
        rows, hidden = 16, 64
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(
            x, gamma, epsilon=epsilon
        )

        assert y.shape == x.shape
        assert y.dtype == torch.int8


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
class TestRmsNormDynamicQuantWithOptional:

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_with_beta(self, dtype):
        """测试带 beta 偏置"""
        rows, hidden = 16, 64
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()
        beta = torch.zeros(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(
            x, gamma, beta=beta
        )

        assert y.shape == x.shape
        assert y.dtype == torch.int8
        assert scale.shape == (rows,)

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_with_smooth_scales(self, dtype):
        """测试带 smooth_scales"""
        rows, hidden = 16, 64
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()
        smooth_scales = torch.ones(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(
            x, gamma, smooth_scales=smooth_scales
        )

        assert y.shape == x.shape
        assert y.dtype == torch.int8
        assert scale.shape == (rows,)

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_with_both_optional(self, dtype):
        """测试同时带 smooth_scales 和 beta"""
        rows, hidden = 16, 64
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.randn(hidden, dtype=dtype).npu()
        smooth_scales = torch.ones(hidden, dtype=dtype).npu()
        beta = torch.zeros(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(
            x, gamma, smooth_scales=smooth_scales, beta=beta
        )

        assert y.shape == x.shape
        assert y.dtype == torch.int8
        assert scale.shape == (rows,)

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_optional_none_works(self, dtype):
        """测试可选参数传 None 正常执行"""
        rows, hidden = 16, 64
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(
            x, gamma, smooth_scales=None, beta=None
        )

        assert y.shape == x.shape
        assert y.dtype == torch.int8


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
class TestRmsNormDynamicQuantMultiDim:

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    @pytest.mark.parametrize("batch,rows,hidden", SHAPES_3D)
    def test_3d_input(self, dtype, batch, rows, hidden):
        """测试3D输入"""
        x = torch.randn(batch, rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

        assert y.shape == x.shape
        assert y.dtype == torch.int8
        assert scale.shape == (batch, rows)

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    @pytest.mark.parametrize("b1,b2,rows,hidden", SHAPES_4D)
    def test_4d_input(self, dtype, b1, b2, rows, hidden):
        """测试4D输入"""
        x = torch.randn(b1, b2, rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

        assert y.shape == x.shape
        assert y.dtype == torch.int8
        assert scale.shape == (b1, b2, rows)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
class TestRmsNormDynamicQuantEdgeCases:

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_last_dim_8192(self, dtype):
        """测试最后一维达到上限 8192"""
        rows, hidden = 2, 8192
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

        assert y.shape == x.shape
        assert y.dtype == torch.int8
        assert scale.shape == (rows,)

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_single_row(self, dtype):
        """测试单行输入（退化情况）"""
        rows, hidden = 1, 64
        x = torch.randn(rows, hidden, dtype=dtype).npu()
        gamma = torch.ones(hidden, dtype=dtype).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

        assert y.shape == x.shape
        assert y.dtype == torch.int8
        assert scale.shape == (rows,)

    def test_int8_output_range(self):
        """测试 INT8 输出值在有效范围内"""
        rows, hidden = 16, 64
        x = torch.randn(rows, hidden, dtype=torch.float16).npu()
        gamma = torch.ones(hidden, dtype=torch.float16).npu()

        y, scale, mxscale, rstd = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

        y_cpu = y.cpu()
        assert y_cpu.min() >= -128, f"y min {y_cpu.min()} < -128"
        assert y_cpu.max() <= 127, f"y max {y_cpu.max()} > 127"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
class TestRmsNormDynamicQuantErrorHandling:

    def test_wrong_device_raises(self):
        """测试 CPU 输入报错"""
        x = torch.randn(16, 64, dtype=torch.float16)
        gamma = torch.ones(64, dtype=torch.float16)

        with pytest.raises(RuntimeError):
            torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    def test_wrong_gamma_dim_raises(self):
        """测试 gamma 维度错误报错"""
        x = torch.randn(16, 64, dtype=torch.float16).npu()
        gamma = torch.ones(16, 64, dtype=torch.float16).npu()  # 应为1D

        with pytest.raises(RuntimeError):
            torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    def test_wrong_gamma_size_raises(self):
        """测试 gamma 大小不匹配报错"""
        x = torch.randn(16, 64, dtype=torch.float16).npu()
        gamma = torch.ones(32, dtype=torch.float16).npu()  # 应为64

        with pytest.raises(RuntimeError):
            torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    def test_1d_input_raises(self):
        """测试1D输入报错"""
        x = torch.randn(64, dtype=torch.float16).npu()
        gamma = torch.ones(64, dtype=torch.float16).npu()

        with pytest.raises(RuntimeError):
            torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)
