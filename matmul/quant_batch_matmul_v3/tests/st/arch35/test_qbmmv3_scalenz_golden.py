#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""CPU regression for Kernel/ACLNN/Torch ScaleNZ test assets (pytest)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assets"))
import qbmmv3_kernel_golden as kernel
import qbmmv3_aclnn_golden as aclnn
import qbmmv3_e2e_golden as eager
import qbmmv3_scalenz_util as layout


def pack_weight(nd, c0):
    m, n = nd.shape[-2:]
    out = np.zeros(
        nd.shape[:-2] + ((n + c0 - 1) // c0, (m + 15) // 16, 16, c0), dtype=nd.dtype
    )
    for i in range(m):
        for j in range(n):
            out[..., j // c0, i // 16, i % 16, j % c0] = nd[..., i, j]
    return out


def pack_scale(nd):
    kg, n, _ = nd.shape[-3:]
    out = np.zeros(nd.shape[:-3] + ((n + 15) // 16, kg, 16, 2), dtype=nd.dtype)
    for j in range(n):
        out[..., j // 16, :, j % 16, :] = nd[..., :, j, :]
    return out


def logical_view(storage, shape, as_torch):
    if as_torch:
        raw = torch.from_numpy(storage.view(np.uint8)).view(
            torch.float8_e8m0fnu
            if storage.dtype == kernel._util.np_fp8_e8m0
            else torch.float8_e4m3fn
        )
        strides = np.cumprod((1,) + shape[:0:-1])[::-1].tolist()
        return raw.as_strided(shape, strides)
    return np.ndarray(shape, dtype=storage.dtype, buffer=storage)


def inputs(fp4, ta, tb, equal, batch):
    m, k, n = (6, 194, 4) if equal else (6, 130, 18)
    kg = (k + 63) // 64
    dtype = kernel._util.np_fp4_e2m1 if fp4 else kernel._util.np_fp8_e4m3
    a = ((np.arange(m * k).reshape(m, k) % 5) - 2).astype(dtype)
    b = ((np.arange(k * n).reshape(k, n) % 5) - 2).astype(dtype)
    sa = np.exp2(np.arange(m * kg * 2).reshape(m, kg, 2) % 3 - 1).astype(
        kernel._util.np_fp8_e8m0
    )
    kg_axis, n_axis, pair = np.indices((kg, n, 2))
    sb = np.exp2((2 * kg_axis + n_axis + pair) % 3 - 1).astype(kernel._util.np_fp8_e8m0)
    if batch:
        b = np.stack([b, -b])
        sb = np.stack([sb, sb * np.array(2, dtype=np.float32)]).astype(sb.dtype)
    a_scale = np.repeat(sa.astype(np.float32).reshape(m, -1), 32, -1)[..., :k]
    b_scale = np.repeat(
        sb.astype(np.float32).swapaxes(-1, -2).reshape(sb.shape[:-3] + (2 * kg, n)),
        32,
        -2,
    )[..., :k, :]
    expected = (a.astype(np.float32) * a_scale) @ (b.astype(np.float32) * b_scale)
    a = a.swapaxes(-1, -2).copy() if ta else a
    b = b.swapaxes(-1, -2).copy() if tb else b
    sa = sa.swapaxes(-3, -2).copy() if ta else sa
    return a, b, sa, sb, expected


@pytest.mark.parametrize(
    "fp4,ta,tb",
    [(False, a, b) for a in (False, True) for b in (False, True)]
    + [(True, False, False), (True, False, True)],
)
@pytest.mark.parametrize("equal,batch", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("scale_nz", [False, True])
def test_kernel_and_aclnn_match_independent_mx_reference(
    fp4, ta, tb, equal, batch, scale_nz
):
    a, b, sa, canonical, expected = inputs(fp4, ta, tb, equal, batch)
    sb = canonical if scale_nz or not tb else canonical.swapaxes(-3, -2).copy()
    wb = pack_weight(b, 64 if fp4 else 32)
    ss = pack_scale(sb) if scale_nz else sb
    fmts = ("ND", "FRACTAL_NZ", "FRACTAL_NZ" if scale_nz else "ND", "ND", "ND", "ND")
    actual = kernel.QuantBatchMatmulV3TestSpec.golden(
        a,
        wb,
        ss,
        None,
        None,
        sa,
        dtype=0,
        transpose_x1=ta,
        transpose_x2=tb,
        group_size=(1 << 32) | (1 << 16) | 32,
        input_formats=fmts,
        input_ori_shapes=(a.shape, b.shape, sb.shape, None, None, sa.shape),
        output_dtypes=("float32",),
    )[0]
    # Integer inputs times powers of two stay on the 1/4 grid; even the
    # worst partial sum is < 2**24 / 4, so FP32 accumulation is exact here.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
    # Both numpy and Torch ACLNN carriers must retain the padded storage beyond view.numel().
    for as_torch in [False] if fp4 else [False, True]:
        bv = logical_view(wb, b.shape, as_torch)
        sv = logical_view(ss, sb.shape, as_torch) if scale_nz else sb
        actual = aclnn.AclnnQuantMatmulWeightNzTestSpec.golden(
            a,
            bv,
            sa,
            sv,
            transposeX1=ta,
            transposeX2=tb,
            groupSize=(1 << 32) | (1 << 16) | 32,
            out=np.empty(expected.shape, np.float32),
            tensor_formats=("ND", "FRACTAL_NZ", "ND", fmts[2]),
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tb", [False, True])
def test_torch_fp4_packed_k_or_n_axis(tb):
    a, b, sa, sb, expected = inputs(True, False, tb, False, False)

    def packed(t):
        bits = t.view(np.uint8)
        return torch.from_numpy(bits[..., ::2] | (bits[..., 1::2] << 4))

    x, w = packed(a), packed(b)
    if tb:
        w = w.transpose(-1, -2)
    actual = eager.TorchNpuQuantMatmulTestSpec.golden(
        x,
        w,
        sb,
        pertoken_scale=sa,
        output_dtype=torch.float32,
        x1_dtype=296,
        x2_dtype=296,
        group_sizes=[1, 1, 32],
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_equal_axes_wrong_data_is_detected_by_golden():
    _, _, _, sb, _ = inputs(False, False, True, True, False)
    restored = layout.scale_nz_to_nd(pack_scale(sb.swapaxes(-3, -2)), sb.shape)
    assert not np.array_equal(restored, sb)


@pytest.mark.parametrize("as_torch", [False, True])
def test_aclnn_cleaning_reaches_scale_values_beyond_logical_view(as_torch):
    # Most of the physical storage is beyond the logical view's element count.
    storage = np.ones((2, 3, 16, 2), dtype=kernel._util.np_fp8_e8m0)
    storage.view(np.uint8).reshape(-1)[-1] = 255
    view = logical_view(storage, (3, 17, 2), as_torch)
    aclnn.AclnnQuantMatmulWeightNzTestSpec.customize_inputs(
        None, None, None, view, tensor_formats=("ND", "FRACTAL_NZ", "ND", "FRACTAL_NZ")
    )
    assert np.isfinite(layout.full_storage(view).astype(np.float32)).all()


def test_kernel_plugin_can_be_loaded_by_file_path(tmp_path):
    import subprocess

    path = Path(kernel.__file__).resolve()
    code = (
        "import importlib.util; "
        f"s=importlib.util.spec_from_file_location('external_qbmm_plugin', {str(path)!r}); "
        "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
        "assert 'quant_batch_matmul_v3' in m.__spec__"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)


@pytest.mark.parametrize("k", [65, 129, 131, 255])
@pytest.mark.parametrize("tb", [False, True])
def test_fp4_legacy_unpacked_odd_k(k, tb):
    m, n, kg = 6, 18, (k + 63) // 64
    a = ((np.arange(m * k).reshape(m, k) % 5) - 2).astype(kernel._util.np_fp4_e2m1)
    b = ((np.arange(k * n).reshape(k, n) % 5) - 2).astype(kernel._util.np_fp4_e2m1)
    x = torch.from_numpy(a.view(np.uint8).copy())  # one element per byte
    if tb:
        # Odd K cannot pack two elements per byte; preserve the legacy carrier.
        w = torch.from_numpy(b.T.copy().view(np.uint8)).T
    else:
        bits = b.view(np.uint8)
        w = torch.from_numpy(bits[..., ::2] | (bits[..., 1::2] << 4))
    sa = np.ones((m, kg, 2), dtype=kernel._util.np_fp8_e8m0)
    sb = np.ones((kg, n, 2), dtype=kernel._util.np_fp8_e8m0)
    actual = eager.TorchNpuQuantMatmulTestSpec.golden(
        x,
        w,
        sb,
        pertoken_scale=sa,
        output_dtype=torch.float32,
        x1_dtype=296,
        x2_dtype=296,
        group_sizes=[1, 1, 32],
    )
    np.testing.assert_array_equal(actual, a.astype(np.float32) @ b.astype(np.float32))


def test_invalid_fp4_k_is_rejected_explicitly():
    with pytest.raises(ValueError, match="K axes"):
        eager.TorchNpuQuantMatmulTestSpec.golden(
            torch.zeros(6, 65, dtype=torch.uint8),
            torch.zeros(77, 9, dtype=torch.uint8),
            np.ones((3, 18, 2)),
            pertoken_scale=np.ones((6, 3, 2)),
            x1_dtype=296,
            x2_dtype=296,
        )


def test_mx_helper_rejects_other_quantization_dtypes():
    with pytest.raises(ValueError, match="does not support"):
        layout.aclnn_mx_nz_to_nd(np.ones((16, 16), np.float32))
    with pytest.raises(ValueError, match="requires E8M0"):
        layout.aclnn_mx_nz_to_nd(np.ones((3, 17, 2), np.float32), scale=True)


def test_non_mx_aclnn_keeps_existing_path(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("non-MX input entered ScaleNZ helper")

    monkeypatch.setattr(layout, "aclnn_mx_nz_to_nd", unexpected)
    a, b = np.ones((2, 4), np.int8), np.ones((4, 3), np.int8)
    out = np.empty((2, 3), np.float32)
    for fmt in [("ND",) * 4, ("ND", "FRACTAL_NZ", "ND", "ND")]:
        result = aclnn.AclnnQuantMatmulWeightNzTestSpec.golden(
            a, b, None, np.ones(3, np.float32), out=out, tensor_formats=fmt
        )
        np.testing.assert_array_equal(result, np.full((2, 3), 4, np.float32))


def test_fortran_storage_view_writes_through():
    storage = np.asfortranarray(np.ones((3, 17, 2), dtype=kernel._util.np_fp8_e8m0))
    view = layout.storage_view(storage)
    view.view(np.uint8)[-1] = 128
    assert np.shares_memory(view, storage)
    assert storage[-1, -1, -1] == 2


def test_layout_helper_loads_by_path(tmp_path):
    import subprocess

    code = (
        "import importlib.util; "
        f"s=importlib.util.spec_from_file_location('standalone_layout',{str(Path(layout.__file__).resolve())!r}); "
        "m=importlib.util.module_from_spec(s); s.loader.exec_module(m)"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
