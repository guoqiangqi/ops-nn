# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the ST CPU reference without installing ATK or accessing a device."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


@pytest.fixture
def cpu_executor(monkeypatch):
    # Only ATK registration/base types are stubbed; the original executor and
    # the real torch backward implementation are executed below.
    names = (
        "atk",
        "atk.configs",
        "atk.configs.dataset_config",
        "atk.configs.results_config",
        "atk.tasks",
        "atk.tasks.api_execute",
        "atk.tasks.api_execute.base_api",
        "atk.tasks.api_execute.aclnn_base_api",
        "atk.tasks.backends",
        "atk.tasks.backends.lib_interface",
        "atk.tasks.backends.lib_interface.acl_wrapper",
    )
    modules = {name: ModuleType(name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    modules["atk.configs.dataset_config"].InputDataset = SimpleNamespace
    modules["atk.configs.results_config"].TaskResult = object
    modules["atk.tasks.api_execute"].register = lambda _: lambda cls: cls
    modules["atk.tasks.api_execute.base_api"].BaseApi = object
    modules["atk.tasks.api_execute.aclnn_base_api"].AclnnBaseApi = object
    modules[
        "atk.tasks.backends.lib_interface.acl_wrapper"
    ].AclFormat = SimpleNamespace()
    path = (
        Path(__file__).parents[1]
        / "st/aclnnBatchNormBackward/executor_aclnnBatchNormBackward.py"
    )
    spec = importlib.util.spec_from_file_location("batch_norm_cpu_executor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.aclnnBatchNormBackwardExecutor()


def make_inputs(
    activation, weight_dtype, stats_dtype, training, mask, unused_none=False
):
    x = (torch.arange(24).reshape(2, 3, 4) / 8 - 1).to(activation)
    dy = (torch.arange(24).reshape(2, 3, 4) / 16 - 0.5).to(activation)
    weight = torch.tensor([1.5, 0.5, 2.0], dtype=weight_dtype)
    mean = torch.tensor([0.125, -0.25, 0.5], dtype=stats_dtype)
    var = torch.tensor([1.0, 2.0, 4.0], dtype=stats_dtype)
    invstd = torch.tensor([0.5, 1.0, 2.0], dtype=stats_dtype)
    values = [dy, x, weight, mean, var, mean.clone(), invstd]
    if unused_none:
        for index in (3, 4) if training else (5, 6):
            values[index] = None
    kwargs = {f"input{i}": value for i, value in enumerate(values)}
    kwargs.update(training=training, eps=0.5, outputmask=list(mask))
    return SimpleNamespace(kwargs=kwargs)


def expected_gradients(data):
    values = data.kwargs
    dy, x, weight = (values[f"input{i}"].double() for i in range(3))
    if values["training"]:
        mean, invstd = values["input5"].double(), values["input6"].double()
    else:
        mean = values["input3"].double()
        invstd = (values["input4"].double() + values["eps"]).rsqrt()
    centered = x - mean[None, :, None]
    dbias = dy.sum((0, 2))
    dweight = (dy * centered).sum((0, 2)) * invstd
    if values["training"]:
        count = x.numel() // x.shape[1]
        dy = (
            dy
            - dbias[None, :, None] / count
            - centered * (invstd * dweight)[None, :, None] / count
        )
    dx = dy * (weight * invstd)[None, :, None]
    dtypes = (values["input0"].dtype, values["input2"].dtype, values["input2"].dtype)
    return tuple(
        value.to(dtype) if enabled else torch.zeros_like(value, dtype=dtype)
        for value, dtype, enabled in zip(
            (dx, dweight, dbias), dtypes, values["outputmask"]
        )
    )


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize(
    "mask", [(True, True, True), (False, True, False), (False, False, False)]
)
@pytest.mark.parametrize("unused_none", [True, False])
@pytest.mark.parametrize(
    "dtypes",
    [
        (torch.bfloat16, torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16, torch.float32),
        (torch.float16, torch.float16, torch.float32),
        (torch.float32, torch.float32, torch.float64),
        (torch.float32, torch.float32, torch.float32),
        (torch.float64, torch.float64, torch.float64),
    ],
)
def test_cpu_reference_casts_around_native_backward(
    cpu_executor, dtypes, training, mask, unused_none
):
    data = make_inputs(*dtypes, training, mask, unused_none)
    snapshots = {
        key: value.clone()
        for key, value in data.kwargs.items()
        if isinstance(value, torch.Tensor)
    }
    expected = expected_gradients(data)
    native = Mock(wraps=torch.ops.aten.native_batch_norm_backward)
    with patch.object(torch.ops.aten, "native_batch_norm_backward", native):
        actual = cpu_executor(data)
    assert native.call_count == 1
    compute_dtype = torch.float64 if torch.float64 in dtypes else torch.float32
    assert all(
        value is None or value.dtype == compute_dtype
        for value in native.call_args.args[:7]
    )
    for value, baseline in zip(actual, expected):
        torch.testing.assert_close(value, baseline, rtol=2e-5, atol=2e-6)
    for key, snapshot in snapshots.items():
        torch.testing.assert_close(data.kwargs[key], snapshot, rtol=0, atol=0)


def test_unrelated_native_error_is_preserved(cpu_executor):
    data = make_inputs(
        torch.bfloat16, torch.bfloat16, torch.float32, True, (True, True, True)
    )
    native = Mock(side_effect=RuntimeError("invalid shape"))
    with (
        patch.object(torch.ops.aten, "native_batch_norm_backward", native),
        pytest.raises(RuntimeError, match="invalid shape"),
    ):
        cpu_executor(data)
    assert native.call_count == 1
