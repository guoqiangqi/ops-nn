# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regressions for packed uint8 FP4 outputs and native E8M0 scales."""

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest
import torch

OP_ROOT = Path(__file__).resolve().parents[3]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _registered_op(namespace):
    # Only package discovery/JIT are replaced; use the real Torch dispatcher,
    # schema conversion, Meta implementation and Tensor dtype machinery.
    library = torch.library.Library(namespace, "FRAGMENT")

    class StubOpBuilder:
        def __init__(self, name):
            self.name = name
            self.initialized = False

        def _ensure_initialized(self):
            if not self.initialized:
                library.define(self.schema())
                self.register_meta()
                self.initialized = True

        def load(self):
            raise AssertionError("Meta inference must not load the NPU extension")

    package = ModuleType("cann_ops_nn")
    package.__path__ = []
    builder = ModuleType("cann_ops_nn.op_builder")
    builder.OpBuilder = StubOpBuilder
    builder.get_as_library = lambda: library
    try:
        with patch.dict(
            sys.modules, {"cann_ops_nn": package, "cann_ops_nn.op_builder": builder}
        ):
            _load_module(
                "_" + namespace,
                OP_ROOT / "torch_extension/rotate_quant.py",
            )
        yield getattr(torch.ops, namespace).rotate_quant
    finally:
        library._destroy()


@pytest.fixture(scope="module")
def rotate_op():
    with _registered_op("rotate_quant_fp4_test") as op:
        yield op


@pytest.mark.parametrize("rank", range(1, 8))
@pytest.mark.parametrize("n", [32, 96, 128])
@pytest.mark.parametrize("dst_dtype", [45, 296])
def test_meta_fp4_returns_packed_uint8(rotate_op, rank, n, dst_dtype):
    shape = (2,) * (rank - 1) + (n,)
    x = torch.empty(shape, dtype=torch.bfloat16, device="meta")
    rotation = x.new_empty((32, 32))
    y, scale = rotate_op(x, rotation, dst_dtype=dst_dtype)
    assert y.dtype == torch.uint8
    assert y.shape == (*shape[:-1], n // 2)
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.shape == (*shape[:-1], (n + 63) // 64, 2)


@pytest.mark.parametrize("dst_dtype", [45, 296])
@pytest.mark.parametrize("group_type", [0, 1])
@pytest.mark.parametrize("segmented", [False, True])
def test_grouped_meta_preserves_packing_and_scale(
    rotate_op, dst_dtype, group_type, segmented
):
    x = torch.empty((5, 96), dtype=torch.float16, device="meta")
    rotation = x.new_empty((2, 3, 32, 32) if segmented else (2, 32, 32))
    groups = torch.empty((2,), dtype=torch.int64, device="meta")
    y, scale = rotate_op(
        x, rotation, dst_dtype=dst_dtype, group_list=groups, group_list_type=group_type
    )
    assert y.dtype == torch.uint8
    assert y.shape == (5, 48)
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.shape == (5, 2, 2)


def test_native_fp4_dtype_argument_still_returns_uint8(rotate_op):
    native_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    if native_dtype is None:
        pytest.skip("This Torch version has no native FP4 dtype argument")
    x = torch.empty((2, 96), dtype=torch.float16, device="meta")
    y, _ = rotate_op(x, x.new_empty((32, 32)), dst_dtype=native_dtype)
    assert y.dtype == torch.uint8
    assert y.shape == (2, 48)


def test_fp4_enum_works_without_native_fp4_attribute(monkeypatch):
    monkeypatch.delattr(torch, "float4_e2m1fn_x2", raising=False)
    with _registered_op("rotate_quant_without_native_fp4_test") as op:
        x = torch.empty((2, 96), dtype=torch.float16, device="meta")
        y, scale = op(x, x.new_empty((32, 32)), dst_dtype=296)
        assert y.dtype == torch.uint8
        assert y.shape == (2, 48)
        assert scale.dtype == torch.float8_e8m0fnu


@pytest.mark.parametrize(
    "dst_dtype, expected",
    [
        (23, torch.float8_e5m2),
        (24, torch.float8_e4m3fn),
        (291, torch.float8_e5m2),
        (292, torch.float8_e4m3fn),
    ],
)
def test_fp8_meta_retains_native_output_and_scale(rotate_op, dst_dtype, expected):
    x = torch.empty((2, 96), dtype=torch.float16, device="meta")
    y, scale = rotate_op(x, x.new_empty((32, 32)), dst_dtype=dst_dtype)
    assert y.dtype == expected
    assert y.shape == x.shape
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.shape == (2, 2, 2)


@pytest.fixture(scope="module")
def golden():
    pytest.importorskip("en_dtypes", reason="Golden comparison requires en_dtypes")
    return _load_module(
        "_rotate_quant_fp4_test_golden",
        OP_ROOT / "tests/assets/rotate_quant_e2e_golden.py",
    )


def _fp4_outputs(golden):
    codes = np.tile(np.arange(16, dtype=np.uint8), 2).reshape(1, 32)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    scale_codes = np.array([[[116, 0]]], dtype=np.uint8)
    return (
        torch.from_numpy(packed.copy()),
        torch.from_numpy(scale_codes.copy()).view(torch.float8_e8m0fnu),
        codes.view(golden.np_fp4_e2m1),
        scale_codes.view(golden.np_mx_scale),
    )


@pytest.mark.parametrize("carrier", ["torch", "numpy"])
def test_comparator_decodes_all_fp4_codes_from_uint8(golden, carrier):
    y, scale, expected_y, expected_scale = _fp4_outputs(golden)
    if carrier == "numpy":
        y = y.numpy()
    decoded = golden._unpack_fp4(y)
    np.testing.assert_array_equal(decoded.view(np.uint8), expected_y.view(np.uint8))
    results = golden.CannOpsNnRotateQuantTestSpec.compare(
        y, scale, expected_y, expected_scale
    )
    assert all(result["pass"] for result in results), results


def test_comparator_still_rejects_uint8_scale(golden):
    y, scale, expected_y, expected_scale = _fp4_outputs(golden)
    results = golden.CannOpsNnRotateQuantTestSpec.compare(
        y, scale.view(torch.uint8), expected_y, expected_scale
    )
    assert results[0]["pass"]
    assert not results[1]["pass"]
    assert "dtype" in results[1]["error_info"]


def test_comparator_rejects_native_fp4_output(golden):
    native_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    if native_dtype is None:
        pytest.skip("This Torch version has no native FP4 dtype")
    y, scale, expected_y, expected_scale = _fp4_outputs(golden)
    results = golden.CannOpsNnRotateQuantTestSpec.compare(
        y.view(native_dtype), scale, expected_y, expected_scale
    )
    assert not results[0]["pass"]
    assert "dtype" in results[0]["error_info"]


@pytest.fixture(scope="module")
def npu_op():
    pytest.importorskip("torch_npu", reason="NPU eager regression requires torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name():
        pytest.skip("FP4 RotateQuant eager regression requires Ascend 950")
    cann_ops_nn = pytest.importorskip("cann_ops_nn")
    return cann_ops_nn.rotate_quant


@pytest.mark.parametrize("grouped", [False, True])
def test_npu_eager_returns_uint8_fp4(npu_op, golden, grouped):
    x = torch.randn((3, 96), dtype=torch.float16)
    rotation = torch.eye(32, dtype=x.dtype)
    kwargs = {"dst_dtype": 296}
    golden_kwargs = dict(kwargs)
    if grouped:
        rotation = rotation.unsqueeze(0).repeat(2, 1, 1)
        groups = np.array([1, 2], dtype=np.int64)
        kwargs.update(group_list=torch.from_numpy(groups).npu(), group_list_type=1)
        golden_kwargs.update(group_list=groups, group_list_type=1)
    y, scale = npu_op(x.npu(), rotation.npu(), **kwargs)
    assert y.dtype == torch.uint8
    assert y.shape == (3, 48)
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.shape == (3, 2, 2)
    expected_y, expected_scale = golden.CannOpsNnRotateQuantTestSpec.golden(
        x.numpy(), rotation.numpy(), **golden_kwargs
    )
    results = golden.CannOpsNnRotateQuantTestSpec.compare(
        y, scale, expected_y, expected_scale
    )
    assert all(result["pass"] for result in results), results
