# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
import pytest
from tests.utils import compare_results

DTYPES = [torch.float16, torch.bfloat16, torch.float32]


def has_npu():
    try:
        import torch_npu
        if not torch.npu.is_available():
            return False
        import cann_ops_nn.ops
        return True
    except (ImportError, RuntimeError, Exception):
        return False


@pytest.mark.parametrize("dtype", DTYPES)
def test_mat_mul_v3_meta_2d(dtype):
    self = torch.randn(32, 64, dtype=dtype, device="meta")
    mat2 = torch.randn(64, 16, dtype=dtype, device="meta")
    result = torch.ops.cann_ops_nn.mat_mul_v3(self, mat2)
    assert result.shape == (32, 16)
    assert result.dtype == dtype


@pytest.mark.parametrize("dtype", DTYPES)
def test_mat_mul_v3_meta_1d_self(dtype):
    self = torch.randn(64, dtype=dtype, device="meta")
    mat2 = torch.randn(64, 16, dtype=dtype, device="meta")
    result = torch.ops.cann_ops_nn.mat_mul_v3(self, mat2)
    assert result.shape == (16,)
    assert result.dtype == dtype


@pytest.mark.parametrize("dtype", DTYPES)
def test_mat_mul_v3_meta_1d_mat2(dtype):
    self = torch.randn(32, 64, dtype=dtype, device="meta")
    mat2 = torch.randn(64, dtype=dtype, device="meta")
    result = torch.ops.cann_ops_nn.mat_mul_v3(self, mat2)
    assert result.shape == (32,)
    assert result.dtype == dtype


@pytest.mark.parametrize("dtype", DTYPES)
def test_mat_mul_v3_meta_1d_both(dtype):
    self = torch.randn(64, dtype=dtype, device="meta")
    mat2 = torch.randn(64, dtype=dtype, device="meta")
    result = torch.ops.cann_ops_nn.mat_mul_v3(self, mat2)
    assert result.shape == ()
    assert result.dtype == dtype


@pytest.mark.parametrize("dtype", DTYPES)
def test_mat_mul_v3_meta_batch(dtype):
    self = torch.randn(8, 32, 64, dtype=dtype, device="meta")
    mat2 = torch.randn(8, 64, 16, dtype=dtype, device="meta")
    result = torch.ops.cann_ops_nn.mat_mul_v3(self, mat2)
    assert result.shape == (8, 32, 16)
    assert result.dtype == dtype


@pytest.mark.parametrize("dtype", DTYPES)
def test_mat_mul_v3_meta_broadcast(dtype):
    self = torch.randn(5, 32, 64, dtype=dtype, device="meta")
    mat2 = torch.randn(1, 64, 16, dtype=dtype, device="meta")
    result = torch.ops.cann_ops_nn.mat_mul_v3(self, mat2)
    assert result.shape == (5, 32, 16)
    assert result.dtype == dtype


@pytest.mark.parametrize("dtype", DTYPES)
def test_mat_mul_v3_meta_4d(dtype):
    self = torch.randn(3, 5, 32, 64, dtype=dtype, device="meta")
    mat2 = torch.randn(3, 5, 64, 16, dtype=dtype, device="meta")
    result = torch.ops.cann_ops_nn.mat_mul_v3(self, mat2)
    assert result.shape == (3, 5, 32, 16)
    assert result.dtype == dtype


def test_mat_mul_v3_schema_exists():
    assert hasattr(torch.ops.cann_ops_nn, "mat_mul_v3")


@pytest.mark.skipif(not has_npu(), reason="NPU device not available")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_mat_mul_v3_npu_2d(dtype):
    self = torch.randn(32, 64, dtype=dtype).npu()
    mat2 = torch.randn(64, 16, dtype=dtype).npu()
    result = torch.ops.cann_ops_nn.mat_mul_v3(self, mat2)

    self_cpu = self.cpu().float()
    mat2_cpu = mat2.cpu().float()
    expected = torch.mm(self_cpu, mat2_cpu)
    compare_results(result, expected, dtype, "test_mat_mul_v3_npu_2d")


@pytest.mark.skipif(not has_npu(), reason="NPU device not available")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_mat_mul_v3_npu_batch(dtype):
    self = torch.randn(8, 32, 64, dtype=dtype).npu()
    mat2 = torch.randn(8, 64, 16, dtype=dtype).npu()
    result = torch.ops.cann_ops_nn.mat_mul_v3(self, mat2)

    self_cpu = self.cpu().float()
    mat2_cpu = mat2.cpu().float()
    expected = torch.bmm(self_cpu, mat2_cpu)
    compare_results(result, expected, dtype, "test_mat_mul_v3_npu_batch")
