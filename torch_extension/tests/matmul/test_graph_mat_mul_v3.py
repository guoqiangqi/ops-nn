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


def has_torchair():
    try:
        from torch_npu.dynamo.torchair.npu_fx_compiler import get_npu_backend
        return True
    except (ImportError, RuntimeError, Exception):
        return False


def get_graph_backend():
    from torch_npu.dynamo.torchair.npu_fx_compiler import get_npu_backend, CompilerConfig
    config = CompilerConfig()
    return get_npu_backend(compiler_config=config)


def _mat_mul_v3_fn(x, y, cube_math_type=0):
    return torch.ops.cann_ops_nn.mat_mul_v3(x, y, cube_math_type)


pytestmark = [
    pytest.mark.skipif(not has_npu(), reason="NPU device not available"),
    pytest.mark.skipif(not has_torchair(), reason="torchair not available"),
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_graph_mat_mul_v3_2d(dtype):
    self_t = torch.randn(32, 64, dtype=dtype).npu()
    mat2_t = torch.randn(64, 16, dtype=dtype).npu()

    compiled = torch.compile(_mat_mul_v3_fn, backend=get_graph_backend(), fullgraph=True)
    with torch.no_grad():
        result = compiled(self_t, mat2_t)

    self_cpu = self_t.cpu().float()
    mat2_cpu = mat2_t.cpu().float()
    expected = torch.mm(self_cpu, mat2_cpu)
    compare_results(result, expected, dtype, "test_graph_mat_mul_v3_2d")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_graph_mat_mul_v3_2d_all_dtypes(dtype):
    self_t = torch.randn(16, 32, dtype=dtype).npu()
    mat2_t = torch.randn(32, 8, dtype=dtype).npu()

    compiled = torch.compile(_mat_mul_v3_fn, backend=get_graph_backend(), fullgraph=True)
    with torch.no_grad():
        result = compiled(self_t, mat2_t)

    self_cpu = self_t.cpu().float()
    mat2_cpu = mat2_t.cpu().float()
    expected = torch.mm(self_cpu, mat2_cpu)
    compare_results(result, expected, dtype, "test_graph_mat_mul_v3_2d_all_dtypes")


def test_graph_mat_mul_v3_eager_vs_graph_consistency():
    dtype = torch.float32
    self_t = torch.randn(32, 64, dtype=dtype).npu()
    mat2_t = torch.randn(64, 16, dtype=dtype).npu()

    eager_result = torch.ops.cann_ops_nn.mat_mul_v3(self_t, mat2_t)

    compiled = torch.compile(_mat_mul_v3_fn, backend=get_graph_backend(), fullgraph=True)
    with torch.no_grad():
        graph_result = compiled(self_t, mat2_t)

    compare_results(graph_result, eager_result.cpu().float(), dtype, "test_graph_mat_mul_v3_eager_vs_graph_consistency")



