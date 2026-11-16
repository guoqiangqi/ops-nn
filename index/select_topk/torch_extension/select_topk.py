# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""通过仓库 OpBuilder 注册 SelectTopK；Meta 推形不触发设备构建或执行。"""

from typing import Optional, Tuple, Union

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library

MAX_INPUT_RANK = 8
MAX_AXIS_SIZE = torch.iinfo(torch.int32).max
MAX_ADDRESS_ITEMS = torch.iinfo(torch.int64).max // torch.int64.itemsize
DEFAULT_INDEX_FILL = MAX_AXIS_SIZE
TORCH_INT64_SCALAR_TYPE = 4  # PyTorch Schema 的 int64 ScalarType 枚举值。


def _check(condition, message):
    """统一元数据错误，并兼容符号形状的条件检查。"""
    torch._check(condition, lambda: message)


def _check_options(sorted_index, hint, offset, abort_when_nan_found):
    """在 dispatcher 归一化参数之前拒绝当前不支持的公开选项。"""
    if sorted_index:
        raise NotImplementedError("select_topk does not support sorted_index=True")
    if hint is not None:
        raise NotImplementedError("select_topk does not support hint")
    if abort_when_nan_found is not None:
        raise NotImplementedError(
            "select_topk requires abort_when_nan_found=None (aclnn semantics)"
        )
    if isinstance(offset, torch.Tensor):
        raise NotImplementedError("select_topk does not support per-row Tensor offsets")
    if offset is not None and (isinstance(offset, bool) or not isinstance(offset, int)):
        raise TypeError("output_idx_offset must be an integer or None")


def _check_output(input, output, begin, end, shape, dtype):
    """检查索引缓冲形状、步长及输入别名，防止输出写坏尚未读取的数据。"""
    _check(
        output.device == input.device
        and output.dtype == dtype
        and output.layout == torch.strided,
        "output_idx must match indices_type and input.device",
    )
    _check(
        tuple(output.shape) == tuple(shape), "output_idx must match the output shape"
    )
    if output.numel() > 0:
        extent = 1
        for stride, size in sorted(
            (output.stride(i), output.size(i))
            for i in range(output.dim())
            if output.size(i) > 1
        ):
            _check(
                stride >= extent,
                "output_idx must have non-overlapping positive strides",
            )
            extent += stride * (size - 1)
            _check(
                extent <= torch.iinfo(torch.int64).max,
                "output_idx storage span overflows int64",
            )
    _check(not torch._C._is_alias_of(output, input), "output_idx must not alias input")
    for bounds in (begin, end):
        _check(
            bounds is None or not torch._C._is_alias_of(output, bounds),
            "output_idx must not alias begin/end",
        )


def _meta(
    input,
    topk,
    sorted=False,
    begin=None,
    end=None,
    indices_type=torch.int64,
    sorted_index=False,
    hint=None,
    output_idx=None,
    output_idx_offset=None,
    idx_oob_fill_value=DEFAULT_INDEX_FILL,
    value_oob_fill_value=None,
    return_value=True,
    abort_when_nan_found=None,
    *,
    dim=-1,
    largest=True,
    return_indices=True,
):
    """与 ACLNN/C++ 校验一致地推导可选输出，保留调用者提供的索引缓冲。"""
    _check(not sorted_index, "select_topk does not support sorted_index=True")
    _check(hint is None, "select_topk does not support hint")
    _check(
        abort_when_nan_found is None,
        "select_topk requires abort_when_nan_found=None (aclnn semantics)",
    )
    _check(
        return_value or return_indices,
        "select_topk must return values, indices, or both",
    )
    _check(
        return_indices or output_idx is None, "output_idx requires return_indices=True"
    )
    _check(1 <= input.dim() <= MAX_INPUT_RANK, "select_topk supports ranks 1 through 8")
    _check(-input.dim() <= dim < input.dim(), "select_topk dim is out of range")
    _check(0 <= topk <= MAX_AXIS_SIZE, "select_topk topk must be in [0, INT32_MAX]")
    _check(input.layout == torch.strided, "select_topk requires a strided input")
    _check(
        input.dtype in (torch.float16, torch.bfloat16, torch.float32),
        "select_topk supports float16, bfloat16 and float32",
    )
    _check(
        indices_type in (torch.int32, torch.int64),
        "indices_type must be int32 or int64",
    )
    _check(
        not isinstance(value_oob_fill_value, complex),
        "value_oob_fill_value must be real",
    )
    _check(
        not torch.is_grad_enabled() or not input.requires_grad,
        "select_topk is forward-only",
    )
    dim %= input.dim()
    axis = input.shape[dim]
    _check(axis <= MAX_AXIS_SIZE, "select_topk axis exceeds INT32_MAX")
    rows = 1
    for i, size in enumerate(input.shape):
        if i != dim:
            rows *= size
            _check(
                rows <= torch.iinfo(torch.int64).max,
                "select_topk shape product overflows int64",
            )
    _check(
        rows * axis <= MAX_ADDRESS_ITEMS and rows * topk <= MAX_ADDRESS_ITEMS,
        "select_topk address range overflows int64",
    )
    limits = torch.iinfo(indices_type)
    offset = output_idx_offset if output_idx_offset is not None else 0
    _check(
        limits.min <= offset <= limits.max - max(axis - 1, 0),
        "output_idx_offset makes an original-axis index unrepresentable",
    )
    _check(
        limits.min <= idx_oob_fill_value <= limits.max,
        "idx_oob_fill_value does not fit indices_type",
    )
    for bounds in (begin, end):
        if bounds is not None:
            _check(
                bounds.device == input.device
                and bounds.dtype == torch.int32
                and bounds.layout == torch.strided,
                "begin/end must be strided int32 tensors on input.device",
            )
            _check(
                bounds.numel() == 1 or bounds.numel() == rows,
                "begin/end must contain one element or one element per row",
            )
    shape = list(input.shape)
    shape[dim] = topk
    if output_idx is not None:
        _check_output(input, output_idx, begin, end, shape, indices_type)
    values = input.new_empty(shape) if return_value else None
    indices = (
        (
            output_idx
            if output_idx is not None
            else input.new_empty(shape, dtype=indices_type)
        )
        if return_indices
        else None
    )
    return values, indices


class SelectTopKOpBuilder(OpBuilder):
    """使用统一的构建、Schema 和 Meta 注册流程加载 SelectTopK。"""

    def __init__(self):
        """注册公开算子名称；仓库目录使用 select_topk。"""
        super().__init__("select_topk")

    def sources(self):
        """列出打包器收集的单个 C++ 适配文件。"""
        return [self.resolve_source("select_topk.cpp")]

    def schema(self):
        """保留可选输出及索引缓冲的写入别名声明。"""
        return (
            "select_topk(Tensor input, int topk, bool sorted=False, Tensor? begin=None, Tensor? end=None, "
            f"ScalarType indices_type={TORCH_INT64_SCALAR_TYPE}, bool sorted_index=False, Tensor? hint=None, "
            "Tensor(a!)? output_idx=None, "
            f"int? output_idx_offset=None, int idx_oob_fill_value={DEFAULT_INDEX_FILL}, "
            "Scalar? value_oob_fill_value=None, bool return_value=True, bool? abort_when_nan_found=None, "
            "*, int dim=-1, bool largest=True, bool return_indices=True) -> (Tensor?, Tensor(a!)?)"
        )

    def register_meta(self):
        """只注册 Python 元数据实现，无需先编译 C++ 或启动 NPU。"""
        impl(get_as_library(), self.name, "Meta")(_meta)


builder = SelectTopKOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def _select_topk_npu(
    input,
    topk,
    sorted=False,
    begin=None,
    end=None,
    indices_type=torch.int64,
    sorted_index=False,
    hint=None,
    output_idx=None,
    output_idx_offset=None,
    idx_oob_fill_value=DEFAULT_INDEX_FILL,
    value_oob_fill_value=None,
    return_value=True,
    abort_when_nan_found=None,
    *,
    dim=-1,
    largest=True,
    return_indices=True,
):
    """首次设备执行时 JIT 构建，参数原样传入 C++ 的 ACLNN_CMD 封装。"""
    return builder.load().select_topk(
        input,
        topk,
        sorted,
        begin,
        end,
        indices_type,
        sorted_index,
        hint,
        output_idx,
        output_idx_offset,
        idx_oob_fill_value,
        value_oob_fill_value,
        return_value,
        abort_when_nan_found,
        dim,
        largest,
        return_indices,
    )


# 不提供梯度；Meta 和 C++ 入口在启用梯度且输入 requires_grad 时明确报错。
get_as_library().impl(builder.name, torch.library.fallthrough_kernel, "Autograd")


def select_topk(
    input: torch.Tensor,
    topk: int,
    sorted: bool = False,
    begin: Optional[torch.Tensor] = None,
    end: Optional[torch.Tensor] = None,
    indices_type: torch.dtype = torch.int64,
    sorted_index: bool = False,
    hint: Optional[torch.Tensor] = None,
    output_idx: Optional[torch.Tensor] = None,
    output_idx_offset: Optional[int] = None,
    idx_oob_fill_value: int = DEFAULT_INDEX_FILL,
    value_oob_fill_value: Union[int, float] = float("-inf"),
    return_value: bool = True,
    abort_when_nan_found: Optional[bool] = None,
    *,
    dim: int = -1,
    largest: bool = True,
    return_indices: bool = True,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """沿 dim 选择区间内的 TopK，返回 (values 或 None, indices 或 None)。

    begin/end 是同设备 int32 标量或逐行端点，截断到 [0,N]。有效索引加
    output_idx_offset，填充索引不加偏移。仅支持前向；未实现选项明确拒绝。
    """
    _check_options(sorted_index, hint, output_idx_offset, abort_when_nan_found)
    return torch.ops.cann_ops_nn.select_topk(
        input,
        topk,
        sorted,
        begin,
        end,
        indices_type,
        sorted_index,
        hint,
        output_idx,
        output_idx_offset,
        idx_oob_fill_value,
        value_oob_fill_value,
        return_value,
        abort_when_nan_found,
        dim=dim,
        largest=largest,
        return_indices=return_indices,
    )


# 保留参数预检入口，避免公开包直接导出 dispatcher 后丢失原始 Python 类型。
select_topk._cann_ops_nn_public_entry_ = True
