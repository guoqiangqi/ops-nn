# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU references: TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest <this file>.

Disable unrelated device backend autoload when testing CPU framework references;
Torch and TensorFlow are imported lazily so either dependency can be absent.
"""

import importlib.util
import itertools
from pathlib import Path
from unittest import mock

import numpy as np
import pytest


_spec = importlib.util.spec_from_file_location(
    "batch_norm_grad_golden", Path(__file__).parents[1] / "assets/golden.py"
)
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

FORMATS = {
    "NCHW": (2, 3, 2, 4),
    "NHWC": (2, 2, 4, 3),
    "NCDHW": (2, 3, 2, 2, 4),
    "NDHWC": (2, 2, 2, 4, 3),
}


def inputs(shape, dtype):
    rng = np.random.default_rng(42)
    return [
        rng.normal(size=shape).astype(dtype),
        rng.normal(size=shape).astype(dtype),
        np.array([0.3, -1.1, 2.0], np.float32),
        np.array([0.2, -0.3, 0.7], np.float32),
        np.array([0.5, 1.2, 2.3], np.float32),
    ]


def scalar_reference(values, data_format, training, epsilon):
    """Independent per-channel scalar loops, using deliberately arbitrary stats."""
    dy, x, scale, mean, stats = values
    axis = -1 if data_format in ("NHWC", "NDHWC") else 1
    xc = np.moveaxis(x.astype(np.float64), axis, -1).reshape(-1, 3)
    dyc = np.moveaxis(dy.astype(np.float64), axis, -1).reshape(-1, 3)
    dx = np.empty_like(xc)
    dg, db = np.zeros(3), np.zeros(3)
    for c in range(3):
        inv = float(stats[c]) if training else 1 / np.sqrt(float(stats[c]) + epsilon)
        for i in range(len(xc)):
            db[c] += dyc[i, c]
            dg[c] += dyc[i, c] * (xc[i, c] - float(mean[c])) * inv
        for i in range(len(xc)):
            value = dyc[i, c]
            if training:
                value -= (db[c] + (xc[i, c] - float(mean[c])) * inv * dg[c]) / len(xc)
            dx[i, c] = value * float(scale[c]) * inv
    moved_shape = np.moveaxis(x, axis, -1).shape
    return [np.moveaxis(dx.reshape(moved_shape), -1, axis), dg, db]


@pytest.mark.parametrize("data_format", FORMATS)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, "bfloat16"])
@pytest.mark.parametrize("training", [True, False])
def test_numpy(data_format, dtype, training):
    if dtype == "bfloat16":
        dtype = pytest.importorskip("ml_dtypes").bfloat16
    values = inputs(FORMATS[data_format], dtype)
    attrs = dict(
        data_format=data_format,
        is_training=training,
        epsilon=0.03,
        output_mask=(True,) * 3,
    )
    expected = scalar_reference(values, data_format, training, 0.03)
    actual = golden.batch_norm_grad_golden(*values, **attrs)
    for index in range(3):
        # fp16/bf16 dx is rounded on output; parameter gradients remain fp32.
        low_precision = index == 0 and np.dtype(dtype).name in ("float16", "bfloat16")
        rtol = (
            (0.009 if np.dtype(dtype).name == "bfloat16" else 0.001)
            if low_precision
            else 1e-5
        )
        atol = 1e-4 if low_precision else 1e-6
        np.testing.assert_allclose(
            actual[index].astype(np.float64), expected[index], rtol=rtol, atol=atol
        )
    assert actual[0].dtype == np.dtype(dtype)
    assert actual[1].dtype == values[2].dtype
    assert all(v.shape == (0,) for v in actual[3:])


@pytest.mark.parametrize("data_format", FORMATS)
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_tensorflow(data_format, training, dtype):
    tf = pytest.importorskip("tensorflow")
    np_dtype = (
        pytest.importorskip("ml_dtypes").bfloat16
        if dtype == "bfloat16"
        else np.dtype(dtype)
    )
    values = inputs(FORMATS[data_format], np_dtype)
    attrs = dict(
        data_format=data_format,
        is_training=training,
        epsilon=0.03,
        output_mask=(True,) * 3,
    )
    result = golden.ThirdPartyImpl(**attrs)(*[tf.convert_to_tensor(v) for v in values])
    expected = golden.batch_norm_grad_golden(*values, **attrs)
    for index, (actual, reference) in enumerate(zip(result, expected)):
        low_precision = index == 0 and dtype in ("float16", "bfloat16")
        rtol = (0.009 if dtype == "bfloat16" else 0.001) if low_precision else 1e-5
        atol = 1e-4 if low_precision else 1e-6
        np.testing.assert_allclose(
            actual.numpy().astype(np.float64),
            reference.astype(np.float64),
            rtol=rtol,
            atol=atol,
        )
        assert actual.numpy().dtype == reference.dtype


@pytest.mark.parametrize("mask", list(itertools.product((False, True), repeat=3)))
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("provider", ["numpy", "tf"])
def test_masks_and_optional_reserve(mask, training, provider):
    values = inputs(FORMATS["NHWC"], np.float32)
    reserve = np.array([np.nan], np.float32)
    attrs = dict(is_training=training, output_mask=mask)
    if provider == "numpy":

        def reference(*args):
            return golden.batch_norm_grad_golden(*args, **attrs)
    else:
        tf = pytest.importorskip("tensorflow")
        reference = golden.ThirdPartyImpl(**attrs)
        values, reserve = (
            [tf.convert_to_tensor(v) for v in values],
            tf.convert_to_tensor(reserve),
        )
    result = reference(*values)
    unused = reference(*values, reserve)
    for i in range(3):
        if training or mask[i]:
            np.testing.assert_array_equal(result[i], unused[i])
        else:
            assert result[i] is unused[i] is None
    assert result[3].shape == result[4].shape == (0,)


def test_single_element_and_promote():
    values = [
        np.array([[[[2.0]]]], np.float64),
        np.array([[[[4.0]]]], np.float64),
        np.array([3.0]),
        np.array([4.0]),
        np.array([0.5]),
    ]
    result = golden.batch_norm_grad_golden(*values, is_training=True)
    np.testing.assert_array_equal(result[0], 0)
    np.testing.assert_array_equal(result[1], 0)
    np.testing.assert_array_equal(result[2], [2.0])
    assert all(v.dtype == np.float64 for v in result)
    # Training epsilon must not be applied a second time to saved invstd.
    other = golden.batch_norm_grad_golden(*values, epsilon=100)
    for left, right in zip(result, other):
        np.testing.assert_array_equal(left, right)


def test_mixed_promote():
    # TTK promotes fp16/bf16 activations to fp32, but fp32 statistics to fp64.
    values = inputs(FORMATS["NHWC"], np.float16)
    promoted = [
        v.astype(np.float32 if i < 2 else np.float64) for i, v in enumerate(values)
    ]
    dtypes = [np.float32] + [np.float64] * 4
    attrs = dict(epsilon=0.03, is_training=True, output_dtypes=dtypes)
    result = golden.batch_norm_grad_golden(*promoted, **attrs)
    expected = scalar_reference(promoted, "NHWC", True, 0.03)
    for index, value in enumerate(result):
        assert value.dtype == np.dtype(dtypes[index])
        if index < 3:
            np.testing.assert_allclose(
                value, expected[index], rtol=1e-7 if index == 0 else 1e-14, atol=1e-7
            )


def test_declared_output_dtypes():
    result = golden.batch_norm_grad_golden(
        *inputs(FORMATS["NHWC"], np.float32), output_dtypes=[np.float64] * 5
    )
    assert all(value.dtype == np.float64 for value in result)


@pytest.mark.parametrize("data_format", FORMATS)
@pytest.mark.parametrize("training", [True, False])
def test_npu_native_call_contract(data_format, training):
    """Host-only signature/layout check; actual NPU precision is tested on board."""
    torch = pytest.importorskip("torch")
    values = [torch.from_numpy(v) for v in inputs(FORMATS[data_format], np.float32)]
    captured = []

    def native(*args):
        captured.append(args)
        return (
            torch.zeros_like(args[1]),
            torch.zeros_like(args[2]),
            torch.zeros_like(args[2]),
        )

    with mock.patch.object(
        torch.ops.aten, "native_batch_norm_backward", side_effect=native
    ):
        result = golden._native_npu_golden(
            *values,
            epsilon=0.03,
            data_format=data_format,
            is_training=training,
            output_mask=(False, True, False),
        )
    assert len(captured) == 1
    args = captured[0]
    assert args[1].shape[1] == 3
    assert args[3] is (None if training else values[3])
    assert args[4] is (None if training else values[4])
    assert args[5] is (values[3] if training else None)
    assert args[6] is (values[4] if training else None)
    assert args[7:] == (training, 0.03, [True, True, True])
    if training:
        assert result[0].shape == values[1].shape
    else:
        assert result[0] is result[2] is None


def test_tf_native_registration_and_call():
    tf = pytest.importorskip("tensorflow")
    assert golden.BatchNormGradSpec.third_party == {"tf": golden.ThirdPartyImpl}
    values = [tf.convert_to_tensor(v) for v in inputs(FORMATS["NHWC"], np.float32)]
    with mock.patch.object(
        tf.raw_ops, "FusedBatchNormGradV3", wraps=tf.raw_ops.FusedBatchNormGradV3
    ) as native:
        golden.ThirdPartyImpl()(*values)
    native.assert_called_once()


def test_tf_native_rejects_fp64():
    tf = pytest.importorskip("tensorflow")
    values = [tf.convert_to_tensor(v) for v in inputs(FORMATS["NHWC"], np.float64)]
    with pytest.raises(TypeError, match="FP16/BF16/FP32"):
        golden.ThirdPartyImpl()(*values)
