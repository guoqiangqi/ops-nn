# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Strided input adaptation and real ACLNN output-view writeback."""

import ctypes as C
import os
from pathlib import Path

import pytest
import torch

from precision_cases import golden, to_npu
from precision_metrics import _judge, REQUIRED_MATCHED_RATIO, MAX_ABS_ERROR_LIMIT
from test_chunk_loss_grad_schedule import make_args

SHAPES = [(129, 17, 257), (128, 128, 1024)]
DTYPES = [torch.float16, torch.bfloat16]
SENTINEL = 29


def make_view(value, kind):
    """Build the view on NPU so copying from CPU cannot hide its strides."""
    shape = tuple(value.shape)
    if kind == "transpose" and value.ndim == 2:
        backing_shape = (shape[1] + 1, shape[0] + 2)
        index = (slice(1, None), slice(0, shape[0]))
        transpose = True
    elif kind == "gap" and value.ndim == 2:
        backing_shape = (shape[0] + 2, shape[1] + 3)
        index = (slice(1, shape[0] + 1), slice(1, shape[1] + 1))
        transpose = False
    else:
        backing_shape = tuple(2 * dim + 1 for dim in shape)
        index = tuple(slice(1, 1 + 2 * dim, 2) for dim in shape)
        transpose = False
    backing = torch.full(
        backing_shape, SENTINEL, dtype=value.dtype, device=value.device
    )
    view = backing[index].T if transpose else backing[index]
    view.copy_(value)
    touched = torch.zeros(backing_shape, dtype=torch.bool, device=value.device)
    touched[index] = True
    assert view.shape == value.shape and view.storage_offset() > 0
    # A length-one grad_output is contiguous regardless of its recorded stride.
    if value.numel() > 1:
        assert not view.is_contiguous()
    return view, backing, touched


def check_result(actual, expected, dtype):
    ratio, error = _judge(actual, expected, dtype)
    assert torch.isfinite(actual).all()
    assert ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[dtype], (
        ratio,
        error,
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("index", [0, 1, 2, 4, 5, 6])
def test_each_strided_input(dtype, shape, index):
    cpu = list(make_args(shape, dtype))
    cpu[2][::3] = -100
    args = list(to_npu(cpu))
    args[index], backing, _ = make_view(args[index], "step")
    before = backing.clone()
    actual = torch.ops.npu.chunk_loss_grad(*args).cpu()
    check_result(actual, golden(cpu), dtype)
    assert torch.equal(backing, before)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kind", ["transpose", "step", "gap"])
def test_all_strided_inputs(dtype, shape, kind):
    cpu = list(make_args(shape, dtype))
    cpu[2][::3] = -100
    args = list(to_npu(cpu))
    for index in (0, 1, 2, 4, 5, 6):
        args[index], _, _ = make_view(args[index], kind)
    actual = torch.ops.npu.chunk_loss_grad(*args)
    assert actual.is_contiguous()
    check_result(actual.cpu(), golden(cpu), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_expanded_readonly_inputs(dtype, shape):
    cpu = list(make_args(shape, dtype))
    cpu[0] = cpu[0][:1].expand_as(cpu[0]).clone()
    cpu[2].zero_()
    logits = cpu[0].float() @ cpu[1].float().T
    cpu[4] = logits.amax(1)
    cpu[5] = (logits - cpu[4][:, None]).exp().sum(1)
    args = list(to_npu(cpu))
    for index in (0, 2, 4, 5):
        args[index] = args[index][:1].expand_as(args[index])
        assert args[index].stride(0) == 0
    actual = torch.ops.npu.chunk_loss_grad(*args).cpu()
    check_result(actual, golden(cpu), dtype)


@pytest.fixture(scope="module")
def aclnn():
    """Use base storage, actual view strides and offsets in ACL descriptors."""
    p, i64, u64 = C.c_void_p, C.c_int64, C.c_uint64
    base = C.CDLL("libnnopbase.so", mode=C.RTLD_GLOBAL)
    lib = C.CDLL(
        str(Path(os.environ["ASCEND_CUSTOM_OPP_PATH"]) / "op_api/lib/libcust_opapi.so"),
        mode=C.RTLD_GLOBAL,
    )
    create = base.aclCreateTensor
    create.restype = p
    create.argtypes = [
        C.POINTER(i64),
        u64,
        C.c_int,
        C.POINTER(i64),
        i64,
        C.c_int,
        C.POINTER(i64),
        u64,
        p,
    ]
    base.aclDestroyTensor.argtypes = [p]
    get = lib.aclnnChunkLossBackwardGetWorkspaceSize
    get.argtypes = [p, p, p, C.c_double, p, p, p, i64, p, C.POINTER(u64), C.POINTER(p)]
    get.restype = C.c_int
    run = lib.aclnnChunkLossBackward
    run.argtypes = [p, u64, p, p]
    run.restype = C.c_int

    def invoke(args, out):
        tensors = [t for index, t in enumerate(args) if index != 3] + [out]
        handles = []
        try:
            for tensor in tensors:
                dims = (i64 * tensor.ndim)(*tensor.shape)
                strides = (i64 * tensor.ndim)(*tensor.stride())
                storage = tensor.untyped_storage()
                storage_dims = (i64 * 1)(storage.nbytes() // tensor.element_size())
                dtype = {
                    torch.float16: 1,
                    torch.bfloat16: 27,
                    torch.float32: 0,
                    torch.int64: 9,
                }[tensor.dtype]
                handle = create(
                    dims,
                    tensor.ndim,
                    dtype,
                    strides,
                    tensor.storage_offset(),
                    2,
                    storage_dims,
                    1,
                    p(storage.data_ptr()),
                )
                assert handle
                handles.append(handle)
            size, executor = u64(), p()
            assert (
                get(
                    *handles[:3],
                    args[3],
                    *handles[3:6],
                    -100,
                    handles[6],
                    C.byref(size),
                    C.byref(executor),
                )
                == 0
            )
            scratch = torch.empty(size.value, dtype=torch.uint8, device=args[0].device)
            stream = p(torch.npu.current_stream(args[0].device).npu_stream)
            assert run(p(scratch.data_ptr()), size, executor, stream) == 0
            torch.npu.synchronize(args[0].device)
        finally:
            for handle in handles:
                base.aclDestroyTensor(handle)

    return invoke


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kind", ["transpose", "step", "gap"])
def test_aclnn_strided_output(aclnn, dtype, shape, kind):
    cpu = list(make_args(shape, dtype))
    cpu[2][::3] = -100
    args = list(to_npu(cpu))
    for index in (0, 1, 2, 4, 5, 6):
        args[index], _, _ = make_view(args[index], "step")
    output, backing, touched = make_view(torch.zeros_like(args[1]), kind)
    metadata = (output.data_ptr(), output.stride(), output.storage_offset())
    aclnn(args, output)
    check_result(output.cpu(), golden(cpu), dtype)
    assert metadata == (output.data_ptr(), output.stride(), output.storage_offset())
    assert torch.all(backing[~touched] == SENTINEL)
