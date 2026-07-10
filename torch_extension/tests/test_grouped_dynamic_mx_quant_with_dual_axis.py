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

SPLIT_BLOCK_SIZE = 64
SCALE_PAIR = 2

VALID_DTYPES = [torch.float16, torch.bfloat16]

# (M, N, group_index) - N must be 64-aligned, group_index is cumsum with last == M
SHAPES = [
    (64, 64, [64]),
    (128, 128, [64, 128]),
    (256, 1024, [64, 128, 192, 256]),
    (1024, 1024, [256, 512, 768, 1024]),
]

DST_TYPES = [
    (23, torch.float8_e5m2),
    (24, torch.float8_e4m3fn),
]


def _call_op(x, group_index, **kwargs):
    return torch.ops.cann_ops_nn.npu_grouped_dynamic_mx_quant_with_dual_axis(
        x, group_index, **kwargs)


def _make_group_index(group_list, device="npu"):
    return torch.tensor(group_list, dtype=torch.int64, device=device)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
class TestBasic:

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    @pytest.mark.parametrize("m,n,groups", SHAPES)
    def test_output_shapes(self, dtype, m, n, groups):
        x = torch.randn(m, n, dtype=dtype).npu()
        group_index = _make_group_index(groups)
        y1, mxscale1, y2, mxscale2 = _call_op(x, group_index)

        assert y1.shape == torch.Size([m, n])
        assert y2.shape == torch.Size([m, n])
        assert mxscale1.shape == torch.Size([m, n // SPLIT_BLOCK_SIZE, SCALE_PAIR])
        expected_scale2_dim0 = m // SPLIT_BLOCK_SIZE + len(groups)
        assert mxscale2.shape == torch.Size([expected_scale2_dim0, n, SCALE_PAIR])

    @pytest.mark.parametrize("dst_type,expected_dtype", DST_TYPES)
    def test_output_dtypes(self, dst_type, expected_dtype):
        m, n = 128, 128
        x = torch.randn(m, n, dtype=torch.float16).npu()
        group_index = _make_group_index([64, 128])
        y1, mxscale1, y2, mxscale2 = _call_op(x, group_index, dst_type=dst_type)

        assert y1.dtype == expected_dtype
        assert y2.dtype == expected_dtype
        assert mxscale1.dtype == torch.uint8
        assert mxscale2.dtype == torch.uint8

    def test_output_device_is_npu(self):
        x = torch.randn(128, 128, dtype=torch.float16).npu()
        group_index = _make_group_index([64, 128])
        y1, mxscale1, y2, mxscale2 = _call_op(x, group_index)

        for t in (y1, mxscale1, y2, mxscale2):
            assert t.device.type in ("npu", "privateuseone")

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_default_parameters(self, dtype):
        m, n = 128, 128
        x = torch.randn(m, n, dtype=dtype).npu()
        group_index = _make_group_index([64, 128])
        y1, mxscale1, y2, mxscale2 = _call_op(x, group_index)

        assert y1.shape == torch.Size([m, n])
        assert y1.dtype == torch.float8_e4m3fn

    def test_single_group(self):
        m, n = 64, 64
        x = torch.randn(m, n, dtype=torch.float16).npu()
        group_index = _make_group_index([64])
        y1, mxscale1, y2, mxscale2 = _call_op(x, group_index)

        assert y1.shape == torch.Size([m, n])
        assert mxscale2.shape == torch.Size([m // SPLIT_BLOCK_SIZE + 1, n, SCALE_PAIR])

    def test_many_groups(self):
        m, n = 256, 128
        groups = list(range(64, m + 1, 64))
        x = torch.randn(m, n, dtype=torch.float16).npu()
        group_index = _make_group_index(groups)
        y1, mxscale1, y2, mxscale2 = _call_op(x, group_index)

        assert y1.shape == torch.Size([m, n])
        expected_scale2_dim0 = m // SPLIT_BLOCK_SIZE + len(groups)
        assert mxscale2.shape == torch.Size([expected_scale2_dim0, n, SCALE_PAIR])


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
class TestLargeShapes:

    def test_large_n(self):
        m, n = 128, 4096
        x = torch.randn(m, n, dtype=torch.float16).npu()
        group_index = _make_group_index([64, 128])
        y1, mxscale1, y2, mxscale2 = _call_op(x, group_index)

        assert y1.shape == torch.Size([m, n])
        assert mxscale1.shape == torch.Size([m, n // SPLIT_BLOCK_SIZE, SCALE_PAIR])

    def test_large_m(self):
        m, n = 1024, 128
        groups = list(range(256, m + 1, 256))
        x = torch.randn(m, n, dtype=torch.float16).npu()
        group_index = _make_group_index(groups)
        y1, mxscale1, y2, mxscale2 = _call_op(x, group_index)

        assert y1.shape == torch.Size([m, n])
        expected_scale2_dim0 = m // SPLIT_BLOCK_SIZE + len(groups)
        assert mxscale2.shape == torch.Size([expected_scale2_dim0, n, SCALE_PAIR])


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
class TestDeterminism:

    def test_same_input_same_output(self):
        m, n = 128, 128
        x = torch.randn(m, n, dtype=torch.float16).npu()
        group_index = _make_group_index([64, 128])

        y1_a, mxscale1_a, y2_a, mxscale2_a = _call_op(x, group_index)
        y1_b, mxscale1_b, y2_b, mxscale2_b = _call_op(x, group_index)

        assert torch.equal(y1_a, y1_b)
        assert torch.equal(mxscale1_a, mxscale1_b)
        assert torch.equal(y2_a, y2_b)
        assert torch.equal(mxscale2_a, mxscale2_b)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
class TestErrorHandling:

    def test_x_not_2d_raises(self):
        x = torch.randn(4, 8, 64, dtype=torch.float16).npu()
        group_index = _make_group_index([4])
        with pytest.raises(RuntimeError):
            _call_op(x, group_index)

    def test_x_1d_raises(self):
        x = torch.randn(64, dtype=torch.float16).npu()
        group_index = _make_group_index([1])
        with pytest.raises(RuntimeError):
            _call_op(x, group_index)

    def test_x_not_64_aligned_raises(self):
        x = torch.randn(64, 100, dtype=torch.float16).npu()
        group_index = _make_group_index([64])
        with pytest.raises(RuntimeError):
            _call_op(x, group_index)

    def test_x_on_cpu_raises(self):
        x = torch.randn(64, 64, dtype=torch.float16)
        group_index = _make_group_index([64])
        with pytest.raises(RuntimeError):
            _call_op(x, group_index)

    def test_group_index_on_cpu_raises(self):
        x = torch.randn(64, 64, dtype=torch.float16).npu()
        group_index = torch.tensor([64], dtype=torch.int64)
        with pytest.raises(RuntimeError):
            _call_op(x, group_index)

    def test_invalid_dst_type_raises(self):
        x = torch.randn(64, 64, dtype=torch.float16).npu()
        group_index = _make_group_index([64])
        with pytest.raises(RuntimeError):
            _call_op(x, group_index, dst_type=99)

    def test_invalid_round_mode_raises(self):
        x = torch.randn(64, 64, dtype=torch.float16).npu()
        group_index = _make_group_index([64])
        with pytest.raises(RuntimeError):
            _call_op(x, group_index, round_mode="round")

    def test_invalid_scale_alg_raises(self):
        x = torch.randn(64, 64, dtype=torch.float16).npu()
        group_index = _make_group_index([64])
        with pytest.raises(RuntimeError):
            _call_op(x, group_index, scale_alg=0)

    def test_invalid_dst_type_max_raises(self):
        x = torch.randn(64, 64, dtype=torch.float16).npu()
        group_index = _make_group_index([64])
        with pytest.raises(RuntimeError):
            _call_op(x, group_index, dst_type_max=1.0)

    def test_group_index_not_1d_raises(self):
        x = torch.randn(64, 64, dtype=torch.float16).npu()
        group_index = torch.tensor([[64]], dtype=torch.int64).npu()
        with pytest.raises(RuntimeError):
            _call_op(x, group_index)

    def test_group_index_not_int64_raises(self):
        x = torch.randn(64, 64, dtype=torch.float16).npu()
        group_index = torch.tensor([64], dtype=torch.int32).npu()
        with pytest.raises(RuntimeError):
            _call_op(x, group_index)