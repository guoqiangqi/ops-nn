# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""真实 A2 上核对 Torch 到 aclnn 的映射、输出位配对、缓冲及流行为。"""

import math
import os

import pytest
import torch

from cann_ops_nn import select_topk

DEVICE_ID = os.environ.get("SELECT_TOP_K_TEST_DEVICE")
pytestmark = pytest.mark.skipif(
    DEVICE_ID is None, reason="先检查设备占用，再设置 SELECT_TOP_K_TEST_DEVICE"
)


@pytest.fixture(scope="module")
def device():
    """只使用调用方明确选定并检查过的设备。"""
    index = int(DEVICE_ID)
    torch.npu.set_device(index)
    return torch.device(f"npu:{index}")


def row_view(tensor, dim):
    """将原轴视为每行最后一维，显式处理空轴和零行。"""
    dim %= tensor.ndim
    rows = math.prod(tensor.shape[:dim] + tensor.shape[dim + 1 :])
    return tensor.movedim(dim, -1).reshape(rows, tensor.shape[dim])


def bound_values(tensor, rows, default):
    """把标量广播或逐行区间转换为 CPU 标杆所需的 Python 整数。"""
    if tensor is None:
        return [default] * rows
    values = tensor.cpu().reshape(-1).tolist()
    return values * rows if len(values) == 1 else values


def check_result(
    input,
    outputs,
    k,
    *,
    dim=-1,
    largest=True,
    sorted=False,
    begin=None,
    end=None,
    output_idx_offset=None,
    idx_oob_fill_value=2**31 - 1,
    value_oob_fill_value=float("-inf"),
    indices_type=torch.int64,
    return_value=True,
    return_indices=True,
    **unused,
):
    """核对真实索引、逐位值配对、区间/偏移/填充及数值 TopK，不改写被测输出。"""
    values, indices = outputs
    assert (values is not None) == return_value
    assert (indices is not None) == return_indices
    shape = list(input.shape)
    shape[dim] = k
    if values is not None:
        assert list(values.shape) == shape and values.dtype == input.dtype
    if indices is not None:
        assert list(indices.shape) == shape and indices.dtype == indices_type
    x = row_view(input.cpu(), dim).contiguous()
    v = row_view(values.cpu(), dim).contiguous() if values is not None else None
    idx = row_view(indices.cpu(), dim).contiguous() if indices is not None else None
    rows, axis = x.shape
    begins = bound_values(begin, rows, 0)
    ends = bound_values(end, rows, axis)
    offset = output_idx_offset or 0
    bits_type = torch.int32 if x.dtype == torch.float32 else torch.int16
    fill = torch.tensor(value_oob_fill_value, dtype=torch.float32).to(x.dtype)
    for row in range(rows):
        first = min(axis, max(0, begins[row]))
        last = min(axis, max(0, ends[row]))
        valid = min(k, max(0, last - first))
        actual = v[row, :valid] if v is not None else None
        if idx is not None:
            chosen = [value - offset for value in idx[row, :valid].tolist()]
            assert len(set(chosen)) == valid
            assert all(first <= value < last for value in chosen)
            gathered = x[row, chosen]
            if actual is not None:
                assert torch.equal(actual.view(bits_type), gathered.view(bits_type)), (
                    "value bits do not match indices"
                )
            actual = gathered
            assert torch.all(idx[row, valid:] == idx_oob_fill_value), (
                "fill index was changed or offset"
            )
        if v is not None:
            assert torch.equal(
                v[row, valid:].view(bits_type),
                fill.expand(k - valid).contiguous().view(bits_type),
            )
        if valid:
            expected = torch.topk(
                x[row, first:last], valid, largest=largest, sorted=True
            ).values
            actual_ordered = torch.sort(actual, descending=largest).values
            torch.testing.assert_close(
                actual_ordered, expected, rtol=0, atol=0, equal_nan=True
            )
            if sorted:
                torch.testing.assert_close(
                    actual, expected, rtol=0, atol=0, equal_nan=True
                )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "largest,sorted", [(True, False), (True, True), (False, False), (False, True)]
)
@pytest.mark.parametrize("layout", ["last", "non_last", "non_contiguous"])
def test_standard(device, dtype, largest, sorted, layout):
    """覆盖三种值类型、四组极值/排序参数，以及末轴、非末轴和非连续视图。"""
    torch.manual_seed(20261103)
    base = torch.randn((3, 257, 5), dtype=dtype).to(device)
    if layout == "last":
        x, dim = base[:, :, 0].contiguous(), -1
    elif layout == "non_last":
        x, dim = base, 1
    else:
        x, dim = base.transpose(0, 2), 1
        assert not x.is_contiguous()
    args = dict(dim=dim, largest=largest, sorted=sorted)
    check_result(x, select_topk(x, 17, **args), 17, **args)


@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
@pytest.mark.parametrize("mode", ["both", "values", "indices"])
@pytest.mark.parametrize("dim", [-1, 1])
def test_intervals_offsets_and_fill(device, indices_type, mode, dim):
    """有效索引使用原轴坐标加标量偏移，填充不加偏移，非末轴和单输出均覆盖。"""
    x = torch.randn((2, 11, 3), generator=torch.Generator().manual_seed(39)).to(device)
    rows = row_view(x, dim).shape[0]
    begin = torch.tensor(
        [(-3, 2, 5)[r % 3] for r in range(rows)], dtype=torch.int32
    ).to(device)
    end_base = torch.empty(rows * 2, dtype=torch.int32, device=device)
    end = end_base[::2]
    end.copy_(
        torch.tensor([(30, 7, 1)[r % 3] for r in range(rows)], dtype=torch.int32).to(
            device
        )
    )
    args = dict(
        dim=dim,
        begin=begin,
        end=end,
        indices_type=indices_type,
        output_idx_offset=10,
        idx_oob_fill_value=12,
        value_oob_fill_value=-13.0,
        sorted=True,
        return_value=mode != "indices",
        return_indices=mode != "values",
    )
    check_result(x, select_topk(x, 7, **args), 7, **args)


@pytest.mark.parametrize(
    "shape,k,dim",
    [
        ((2, 0, 3), 4, 1),
        ((0, 7), 3, -1),
        ((3, 7), 0, -1),
        ((2, 1, 3), 4, 1),
        ((3, 7), 10, -1),
    ],
)
def test_empty_and_padding(device, shape, k, dim):
    """区分无输出、空排序轴及 K>N 的填充，不用空行替代实际填充检查。"""
    x = torch.randn(shape, generator=torch.Generator().manual_seed(17)).to(device)
    args = dict(dim=dim, sorted=True, output_idx_offset=3)
    check_result(x, select_topk(x, k, **args), k, **args)


@pytest.mark.parametrize(
    "offset,indices_type", [(0, torch.int32), (7, torch.int64), (2**33, torch.int64)]
)
def test_index_buffer_and_wide_offset(device, offset, indices_type):
    """复用带 padding/存储偏移的索引输出，并覆盖非末轴的 Cast 和直接 INT64 路径。"""
    x = torch.randn((2, 17, 3), generator=torch.Generator().manual_seed(18)).to(device)
    sentinel = -73
    base = torch.full((2, 7, 3), sentinel, dtype=indices_type, device=device)
    out = base[:, 1:6, :]
    args = dict(
        dim=1,
        output_idx=out,
        output_idx_offset=offset,
        indices_type=indices_type,
        sorted=True,
    )
    result = select_topk(x, 5, **args)
    assert result[1] is out
    check_result(x, result, 5, **args)
    assert torch.all(base[:, 0, :].cpu() == sentinel)
    assert torch.all(base[:, -1, :].cpu() == sentinel)


@pytest.mark.parametrize(
    "shape,k,dim",
    [((16385, 32), 8192, 0), ((8192, 32), 8192, 0), ((1, 257, 129), 128, 1)],
)
def test_full_l2_routes(device, shape, k, dim):
    """覆盖非末轴大K、全K及融合布局的完整 L2 恢复路径。"""
    x = torch.randn(
        shape, dtype=torch.float16, generator=torch.Generator().manual_seed(27)
    ).to(device)
    args = dict(dim=dim, sorted=True)
    check_result(x, select_topk(x, k, **args), k, **args)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_nonfinite_and_signed_zero(device, dtype):
    """检查 NaN/无穷/有符号零的值与实际索引逐位配对，保留接口规定的 NaN 处理语义。"""
    x = torch.tensor(
        [[float("nan"), float("inf"), float("-inf"), -0.0, 0.0, 5.0, -2.0]], dtype=dtype
    ).to(device)
    check_result(x, select_topk(x, 5, sorted=True), 5, sorted=True)


def test_broadcast_bounds_and_current_stream(device):
    """在非默认流上生产输入、调用接口和同步，验证区间单值广播及流依赖。"""
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        x = torch.arange(33, dtype=torch.float32, device=device).reshape(3, 11)
        begin = torch.tensor(2, dtype=torch.int32).to(device)
        end = torch.tensor([9], dtype=torch.int32).to(device)
        result = select_topk(x, 9, begin=begin, end=end, return_value=False)
    stream.synchronize()
    check_result(x, result, 9, begin=begin, end=end, return_value=False)
