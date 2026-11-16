# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""不用设备执行即可核对 select_topk 的 Schema、Meta、参数边界和别名声明。"""

import inspect
import importlib

import pytest
import torch

from cann_ops_nn import select_topk


def test_meta_does_not_load_extension(monkeypatch):
    """Meta 只能读取元数据，不能调用 JIT 或解析 ACLNN 设备库。"""
    module = importlib.import_module(select_topk.__module__)

    def reject_load(*args, **kwargs):
        """设备模块加载即表示 Meta 路径发生越界行为。"""
        raise AssertionError("Meta must not load the NPU extension")

    monkeypatch.setattr(module.builder, "load", reject_load)
    values, indices = select_topk(torch.empty((2, 17), device="meta"), 8, sorted=True)
    assert values.shape == indices.shape == (2, 8)


def test_boolean_offset_is_not_an_integer():
    """公开入口保留 Python 原始类型检查，不能把 bool 悄悄当作整数偏移。"""
    with pytest.raises(TypeError, match="integer"):
        select_topk(torch.empty((2, 17), device="meta"), 8, output_idx_offset=True)


def test_public_signature():
    """锁定公开参数顺序、默认值和可选输出别名。"""
    signature = inspect.signature(select_topk)
    assert list(signature.parameters) == [
        "input",
        "topk",
        "sorted",
        "begin",
        "end",
        "indices_type",
        "sorted_index",
        "hint",
        "output_idx",
        "output_idx_offset",
        "idx_oob_fill_value",
        "value_oob_fill_value",
        "return_value",
        "abort_when_nan_found",
        "dim",
        "largest",
        "return_indices",
    ]
    assert signature.parameters["abort_when_nan_found"].default is None
    assert signature.parameters["sorted"].default is False
    assert signature.parameters["dim"].kind == inspect.Parameter.KEYWORD_ONLY
    schema = str(torch.ops.cann_ops_nn.select_topk.default._schema)
    assert "Tensor(a!)? output_idx" in schema
    assert "-> (Tensor?, Tensor(a!)?)" in schema


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
@pytest.mark.parametrize("mode", ["both", "values", "indices"])
def test_meta_outputs(dtype, indices_type, mode):
    """元数据分派正确传播 shape、dtype 和可选输出，不触发 NPU 运算。"""
    x = torch.empty((2, 7, 3), dtype=dtype, device="meta")
    v, i = select_topk(
        x,
        5,
        dim=1,
        indices_type=indices_type,
        return_value=mode != "indices",
        return_indices=mode != "values",
    )
    assert (v is not None) == (mode != "indices")
    assert (i is not None) == (mode != "values")
    if v is not None:
        assert v.shape == (2, 5, 3) and v.dtype == dtype and v.device.type == "meta"
    if i is not None:
        assert (
            i.shape == (2, 5, 3) and i.dtype == indices_type and i.device.type == "meta"
        )


def test_meta_reuses_index_buffer():
    """预分配索引缓冲作为同一对象返回，保留它的步长和存储偏移。"""
    x = torch.empty((3, 11), device="meta")
    out = torch.empty((3, 7), dtype=torch.int64, device="meta")[:, 1:5]
    _, indices = select_topk(x, 4, output_idx=out)
    assert indices is out
    assert indices.stride() == out.stride()


@pytest.mark.parametrize(
    "kwargs,exception,match",
    [
        ({"sorted_index": True}, NotImplementedError, "sorted_index"),
        ({"hint": torch.empty(1, device="meta")}, NotImplementedError, "hint"),
        (
            {"output_idx_offset": torch.empty(1, dtype=torch.int32, device="meta")},
            NotImplementedError,
            "Tensor",
        ),
        ({"abort_when_nan_found": True}, NotImplementedError, "abort_when_nan_found"),
        ({"abort_when_nan_found": False}, NotImplementedError, "abort_when_nan_found"),
        ({"output_idx_offset": 1.5}, TypeError, "integer"),
        ({"return_value": False, "return_indices": False}, RuntimeError, "must return"),
        ({"dim": 2}, RuntimeError, "dim"),
        ({"indices_type": torch.float32}, RuntimeError, "indices_type"),
        (
            {"indices_type": torch.int32, "output_idx_offset": 2**31 - 1},
            RuntimeError,
            "unrepresentable",
        ),
        (
            {"indices_type": torch.int32, "idx_oob_fill_value": 2**31},
            RuntimeError,
            "does not fit",
        ),
        (
            {"begin": torch.empty(2, dtype=torch.int32, device="meta")},
            RuntimeError,
            "per row",
        ),
        (
            {"end": torch.empty(1, dtype=torch.int64, device="meta")},
            RuntimeError,
            "int32",
        ),
        ({"value_oob_fill_value": 1j}, RuntimeError, "real"),
    ],
)
def test_rejected_options(kwargs, exception, match):
    """不支持的选项和可预检的非法参数必须明确失败，不静默改变其语义。"""
    with pytest.raises(exception, match=match):
        select_topk(torch.empty((3, 11), device="meta"), 4, **kwargs)


@pytest.mark.parametrize("topk", [-1, 2**31])
def test_invalid_topk(topk):
    """在输出分配前拒绝负 K 和超出公开接口上限的 K。"""
    with pytest.raises(RuntimeError, match="topk must"):
        select_topk(torch.empty((3, 11), device="meta"), topk)


def test_output_overlap_and_alias():
    """拒绝重叠输出和与区间输入共用存储的输出。"""
    x = torch.empty((3, 11), device="meta")
    expanded = torch.empty((1, 4), dtype=torch.int64, device="meta").expand(3, 4)
    with pytest.raises(RuntimeError, match="non-overlapping"):
        select_topk(x, 4, output_idx=expanded)
    shared = torch.empty((3, 4), dtype=torch.int32, device="meta")
    with pytest.raises(RuntimeError, match="alias begin/end"):
        select_topk(
            x, 4, begin=shared[:, 0], indices_type=torch.int32, output_idx=shared
        )


def test_forward_only_and_cpu_not_supported():
    """不能把未注册的梯度或 CPU 后端当成可用实现。"""
    x = torch.empty((3, 11), device="meta", requires_grad=True)
    with pytest.raises(RuntimeError, match="forward-only"):
        select_topk(x, 4)
    with torch.no_grad():
        assert select_topk(x, 4)[0].shape == (3, 4)
    with pytest.raises(NotImplementedError):
        select_topk(torch.empty((3, 11)), 4)


def test_direct_dispatch_defaults_and_rejection():
    """直接 torch.ops 调用保留可用默认值，也不能绕过不支持选项的检查。"""
    x = torch.empty((3, 11), device="meta")
    v, i = torch.ops.cann_ops_nn.select_topk(x, 4)
    assert v.shape == i.shape == (3, 4)
    with pytest.raises(RuntimeError, match="sorted_index"):
        torch.ops.cann_ops_nn.select_topk(x, 4, sorted_index=True)
