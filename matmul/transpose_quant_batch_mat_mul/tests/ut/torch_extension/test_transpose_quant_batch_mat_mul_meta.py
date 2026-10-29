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

torch_npu = pytest.importorskip("torch_npu")
pytest.importorskip("cann_ops_nn")

if not hasattr(torch.ops, "cann_ops_nn") or not hasattr(
    torch.ops.cann_ops_nn, "transpose_quant_batch_mat_mul"
):
    pytest.skip(
        "cann_ops_nn.transpose_quant_batch_mat_mul is not registered",
        allow_module_level=True,
    )

_FP8_E4M3FN = getattr(torch, "float8_e4m3fn", None)
_FP4_DTYPE = getattr(torch_npu, "float4_e2m1fn_x2", None)
_HIFP8_DTYPE = getattr(torch_npu, "hifloat8", None)

pytestmark = pytest.mark.skipif(
    _FP8_E4M3FN is None, reason="torch.float8_e4m3fn is required"
)


def _meta(*shape, dtype=torch.uint8):
    return torch.empty(shape, dtype=dtype, device="meta")


def _call(x1, x2, **kwargs):
    return torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul(x1, x2, **kwargs)


def test_meta_mxfp8_acl_dtype_code():
    m, b, k, n = 64, 16, 128, 256
    x1 = _meta(m, b, k, dtype=_FP8_E4M3FN)
    x2 = _meta(b, k, n, dtype=_FP8_E4M3FN)

    y = _call(x1, x2, dtype=1)

    assert tuple(y.shape) == (m, b, n)
    assert y.dtype == torch.float16


def test_meta_accepts_legacy_output_dtype_enum():
    m, b, k, n = 64, 16, 128, 256
    x1 = _meta(m, b, k, dtype=_FP8_E4M3FN)
    x2 = _meta(b, k, n, dtype=_FP8_E4M3FN)

    # torch.float16/torch.bfloat16 are converted by the dispatcher to the
    # integer enum values 5/15; use the integers directly so this test only
    # depends on the dtype alias normalization added by the operator.
    y_fp16 = _call(x1, x2, dtype=5)
    y_bf16 = _call(x1, x2, dtype=15)

    assert tuple(y_fp16.shape) == (m, b, n)
    assert y_fp16.dtype == torch.float16
    assert tuple(y_bf16.shape) == (m, b, n)
    assert y_bf16.dtype == torch.bfloat16


def test_meta_mxfp4_packed_shape():
    if _FP4_DTYPE is None:
        pytest.skip("torch_npu.float4_e2m1fn_x2 is required")
    m, b, k, n = 64, 16, 128, 256
    x1 = _meta(m, b, k // 2)
    x2 = _meta(b, k, n // 2)

    y = _call(
        x1,
        x2,
        dtype=27,
        x1_dtype=_FP4_DTYPE,
        x2_dtype=_FP4_DTYPE,
    )

    assert tuple(y.shape) == (m, b, n)
    assert y.dtype == torch.bfloat16


def test_meta_mxfp4_perm_x2_transposed():
    if _FP4_DTYPE is None:
        pytest.skip("torch_npu.float4_e2m1fn_x2 is required")
    m, b, k, n = 64, 16, 128, 256
    x1 = _meta(m, b, k // 2)
    x2 = _meta(b, n, k // 2)

    y = _call(
        x1,
        x2,
        dtype=27,
        perm_x2=[0, 2, 1],
        x1_dtype=_FP4_DTYPE,
        x2_dtype=_FP4_DTYPE,
    )

    assert tuple(y.shape) == (m, b, n)
    assert y.dtype == torch.bfloat16


def test_meta_hifp8_output_uint8():
    if _HIFP8_DTYPE is None:
        pytest.skip("torch_npu.hifloat8 is required")
    m, b, k, n = 64, 16, 128, 96
    x1 = _meta(m, b, k)
    x2 = _meta(b, k, n)

    y = _call(
        x1,
        x2,
        dtype=_HIFP8_DTYPE,
        x1_dtype=_HIFP8_DTYPE,
        x2_dtype=_HIFP8_DTYPE,
    )

    assert tuple(y.shape) == (m, b, n)
    assert y.dtype == torch.uint8


def test_meta_rejects_unknown_input_dtype_override():
    x1 = _meta(64, 16, 128)
    x2 = _meta(16, 128, 256)

    with pytest.raises(NotImplementedError):
        _call(x1, x2, dtype=1, x1_dtype=9999, x2_dtype=9999)


def test_meta_rejects_invalid_rank():
    x1 = _meta(64, 128, dtype=_FP8_E4M3FN)
    x2 = _meta(1, 128, 64, dtype=_FP8_E4M3FN)

    with pytest.raises(RuntimeError):
        _call(x1, x2, dtype=1)


def test_meta_rejects_invalid_perm():
    x1 = _meta(64, 1, 128, dtype=_FP8_E4M3FN)
    x2 = _meta(1, 128, 64, dtype=_FP8_E4M3FN)

    with pytest.raises(RuntimeError):
        _call(x1, x2, dtype=1, perm_x1=[1, 0])
    with pytest.raises(RuntimeError):
        _call(x1, x2, dtype=1, perm_x2=[0, 1, 3])
