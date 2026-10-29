# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
pytest.importorskip("cann_ops_nn")
torchair = pytest.importorskip("torchair")

if not hasattr(torch.ops, "cann_ops_nn") or not hasattr(
    torch.ops.cann_ops_nn, "transpose_quant_batch_mat_mul"
):
    pytest.skip(
        "cann_ops_nn.transpose_quant_batch_mat_mul is not registered",
        allow_module_level=True,
    )

if not hasattr(torch, "float8_e8m0fnu"):
    pytest.skip(
        "torch.float8_e8m0fnu is required for MX mode",
        allow_module_level=True,
    )

_FP4_DTYPE = getattr(torch_npu, "float4_e2m1fn_x2", None)
_HIFP8_DTYPE = getattr(torch_npu, "hifloat8", None)


def _is_ascend950():
    try:
        return torch.npu.is_available() and torch.npu.get_device_name().startswith(
            "Ascend950"
        )
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _is_ascend950(), reason="TransposeQuantBatchMatMul requires Ascend 950"
)


def _compile_backend():
    cfg = torchair.CompilerConfig()
    return torchair.get_npu_backend(compiler_config=cfg)


class _OpModule(torch.nn.Module):
    def __init__(self, kwargs):
        super().__init__()
        self.kwargs = kwargs

    def forward(self, x1, x2, x1_scale, x2_scale):
        return torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul(
            x1,
            x2,
            dtype=self.kwargs["dtype"],
            x1_scale=x1_scale,
            x2_scale=x2_scale,
            group_sizes=self.kwargs.get("group_sizes"),
            x1_dtype=self.kwargs.get("x1_dtype"),
            x2_dtype=self.kwargs.get("x2_dtype"),
            x1_scale_dtype=self.kwargs.get("x1_scale_dtype"),
            x2_scale_dtype=self.kwargs.get("x2_scale_dtype"),
        )


def _run_graph_case(inputs, kwargs, nz=False):
    x1, x2, x1_scale, x2_scale = inputs
    if nz:
        x2 = torch_npu.npu_format_cast(x2, acl_format=29)

    torch._dynamo.reset()
    backend = _compile_backend()
    mod = _OpModule(kwargs).to("npu")
    compiled = torch.compile(mod, backend=backend, fullgraph=True)
    y_graph = compiled(x1, x2, x1_scale, x2_scale)

    y_eager = torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul(
        x1,
        x2,
        dtype=kwargs["dtype"],
        x1_scale=x1_scale,
        x2_scale=x2_scale,
        group_sizes=kwargs.get("group_sizes"),
        x1_dtype=kwargs.get("x1_dtype"),
        x2_dtype=kwargs.get("x2_dtype"),
        x1_scale_dtype=kwargs.get("x1_scale_dtype"),
        x2_scale_dtype=kwargs.get("x2_scale_dtype"),
    )
    torch.npu.synchronize()

    assert y_graph.shape == y_eager.shape
    assert y_graph.dtype == y_eager.dtype
    torch.testing.assert_close(
        y_graph.cpu(), y_eager.cpu(), rtol=0, atol=0
    )


def _mxfp8_inputs():
    m, b, k, n = 64, 1, 128, 64
    x1 = torch.randn(m, b, k).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(b, k, n).to(torch.float8_e4m3fn).npu()
    x1_scale = torch.ones(m, b, k // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    x2_scale = torch.ones(b, k // 64, n, 2, dtype=torch.float8_e8m0fnu).npu()
    return x1, x2, x1_scale, x2_scale


_MXFP8_KWARGS = {"dtype": 1, "group_sizes": [1, 1, 32]}


def test_graph_mxfp8_nd():
    _run_graph_case(_mxfp8_inputs(), _MXFP8_KWARGS)


def test_graph_mxfp8_nz():
    _run_graph_case(_mxfp8_inputs(), _MXFP8_KWARGS, nz=True)


def _mxfp4_inputs():
    if _FP4_DTYPE is None:
        pytest.skip("torch_npu.float4_e2m1fn_x2 is required")
    m, b, k, n = 64, 1, 128, 64
    x1 = torch.randint(0, 256, (m, b, k // 2), dtype=torch.uint8).npu()
    x2 = torch.randint(0, 256, (b, k, n // 2), dtype=torch.uint8).npu()
    x1_scale = torch.ones(m, b, k // 64, 2, dtype=torch.float8_e8m0fnu).npu()
    x2_scale = torch.ones(b, k // 64, n, 2, dtype=torch.float8_e8m0fnu).npu()
    return x1, x2, x1_scale, x2_scale


_MXFP4_KWARGS = {
    "dtype": 1,
    "group_sizes": [1, 1, 32],
    "x1_dtype": _FP4_DTYPE,
    "x2_dtype": _FP4_DTYPE,
}


def test_graph_mxfp4_nd():
    _run_graph_case(_mxfp4_inputs(), _MXFP4_KWARGS)


def test_graph_mxfp4_nz():
    _run_graph_case(_mxfp4_inputs(), _MXFP4_KWARGS, nz=True)


def _hifp8_inputs():
    if _HIFP8_DTYPE is None:
        pytest.skip("torch_npu.hifloat8 is required")
    m, b, k, n = 64, 1, 128, 96
    x1 = torch.randint(0, 104, (m, b, k), dtype=torch.uint8).npu()
    x2 = torch.randint(0, 104, (b, k, n), dtype=torch.uint8).npu()
    bits = np.full(n, np.float32(1.0).view(np.uint32), dtype=np.uint32)
    x2_scale = torch.from_numpy(bits.astype(np.uint64)).npu()
    return x1, x2, None, x2_scale


_HIFP8_KWARGS = {
    "dtype": 1,
    "group_sizes": [0, 0, 0],
    "x1_dtype": _HIFP8_DTYPE,
    "x2_dtype": _HIFP8_DTYPE,
}


def test_graph_hifp8_nd():
    _run_graph_case(_hifp8_inputs(), _HIFP8_KWARGS)


def test_graph_hifp8_nz():
    try:
        _run_graph_case(_hifp8_inputs(), _HIFP8_KWARGS, nz=True)
    except RuntimeError as err:
        message = str(err)
        if "TransData" in message and (
            "unsupported" in message or "not found in this op store" in message
        ):
            pytest.xfail(
                "CANN 9.3.0 GE op store lacks the hifloat8 NZ TransData kernel"
            )
        raise


def test_graph_fp8_nd():
    m, b, k, n = 64, 1, 512, 128
    x1 = torch.randn(m, b, k).to(torch.float8_e4m3fn).npu()
    x2 = torch.randn(b, k, n).to(torch.float8_e5m2).npu()
    x1_scale = torch.rand(m, dtype=torch.float32).npu()
    x2_scale = torch.rand(n, dtype=torch.float32).npu()
    _run_graph_case(
        (x1, x2, x1_scale, x2_scale),
        {"dtype": 1, "group_sizes": [0, 0, 0]},
    )
