#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 hardware regressions for dense FP32 aclnnScatterAdd accumulation.

Source the selected custom vendor's environment first, then run:
  python test_aclnn_scatter_add_precision.py --opapi /path/to/libcust_opapi.so --device 0
No installation or environment mutation is performed by this test.
"""
import argparse
import ctypes as ct

import torch
import torch_npu  # noqa: F401


class ScatterAdd:
    def __init__(self, library):
        self.lib = ct.CDLL(library)
        p, i, u = ct.c_void_p, ct.c_int64, ct.c_uint64
        self.lib.aclCreateTensor.restype = p
        self.lib.aclCreateTensor.argtypes = [ct.POINTER(i), u, ct.c_int, ct.POINTER(i), i,
                                           ct.c_int, ct.POINTER(i), u, p]
        self.lib.aclDestroyTensor.argtypes = [p]
        self.lib.aclnnScatterAddGetWorkspaceSize.argtypes = [p, i, p, p, p, ct.POINTER(u), ct.POINTER(p)]
        self.lib.aclnnScatterAdd.argtypes = [p, u, p, p]

    def __call__(self, x, index, src):
        tensors = [x.npu(), index.npu(), src.npu(), torch.empty_like(x, device='npu')]
        handles = []
        try:
            for tensor in tensors:
                shape = (ct.c_int64 * tensor.ndim)(*tensor.shape)
                stride = (ct.c_int64 * tensor.ndim)(*tensor.stride())
                dtype = {torch.float32: 0, torch.float16: 1, torch.int32: 3,
                         torch.int64: 9, torch.bfloat16: 27}[tensor.dtype]
                handle = self.lib.aclCreateTensor(shape, tensor.ndim, dtype, stride, 0, 2,
                                                 shape, tensor.ndim, tensor.data_ptr())
                assert handle, 'aclCreateTensor failed'
                handles.append(handle)
            size, executor = ct.c_uint64(), ct.c_void_p()
            code = self.lib.aclnnScatterAddGetWorkspaceSize(
                handles[0], -1, handles[1], handles[2], handles[3], ct.byref(size), ct.byref(executor))
            assert code == 0, f'GetWorkspaceSize failed: {code}'
            workspace = torch.empty(size.value, dtype=torch.uint8, device='npu')
            code = self.lib.aclnnScatterAdd(workspace.data_ptr(), size, executor,
                                           torch.npu.current_stream().npu_stream)
            assert code == 0, f'aclnnScatterAdd failed: {code}'
            torch.npu.synchronize()
            return tensors[3].cpu()
        finally:
            for handle in handles:
                self.lib.aclDestroyTensor(handle)


def check_deep_accumulation(scatter):
    # Unit increments are lost by serial FP32 addition to 2**24. The exact result
    # is known, including the final round-to-nearest for an odd update count.
    # The long row also checks correction persistence across update chunks.
    for shape, updates in [((64,), 1024), ((65,), 2049), ((64,), 65537),
                           ((3, 64), 1024), ((1000, 65), 1041)]:
        for index_dtype in (torch.int32, torch.int64):
            x = torch.full(shape, 2**24, dtype=torch.float32)
            src = torch.ones((*shape[:-1], updates), dtype=torch.float32)
            index = torch.zeros(src.shape, dtype=index_dtype)
            expected = x.double().scatter_add(-1, index.long(), src.double()).float()
            actual = scatter(x, index, src)
            assert torch.equal(actual, expected), (shape, updates, index_dtype, actual, expected)


def check_nonfinite_values(scatter):
    x = torch.zeros(64)
    maximum = torch.finfo(torch.float32).max
    x[:5] = torch.tensor([float('inf'), -float('inf'), float('nan'), maximum, 0])
    index = torch.arange(1024, dtype=torch.int64) % 5
    src = torch.ones(1024)
    src[3] = maximum
    actual = scatter(x, index, src)
    expected = x.scatter_add(0, index, src)
    for classify in (torch.isnan, torch.isposinf, torch.isneginf):
        assert torch.equal(classify(actual), classify(expected)), classify.__name__
    finite = torch.isfinite(expected)
    assert torch.equal(actual[finite], expected[finite])


def check_dtype_and_sparse_controls(scatter):
    generator = torch.Generator().manual_seed(6071)
    for updates in (64, 2048):
        index = torch.randint(0, 64, (updates,), generator=generator)
        values = torch.randint(-2, 3, (updates,), generator=generator)
        for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.int32):
            x = (torch.arange(64) % 3).to(dtype)
            src = values.to(dtype)
            expected = x.double().scatter_add(0, index, src.double()).to(dtype)
            actual = scatter(x, index, src)
            assert torch.equal(actual, expected), (dtype, updates)


def check_grouping_overflow_fallback(scatter):
    # Serial +/-MAX cancels exactly. Splitting by update position overflows two
    # independent banks; the grouped path must replay rather than return NaNs.
    x = torch.zeros(64)
    index = torch.zeros(1024, dtype=torch.int64)
    src = torch.zeros(1024)
    src[::16] = torch.finfo(torch.float32).max
    src[1::16] = -torch.finfo(torch.float32).max
    assert torch.equal(scatter(x, index, src), x)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opapi', required=True)
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    scatter_add = ScatterAdd(args.opapi)
    check_deep_accumulation(scatter_add)
    check_nonfinite_values(scatter_add)
    check_dtype_and_sparse_controls(scatter_add)
    check_grouping_overflow_fallback(scatter_add)
    print('PASS: dense accumulation, chunk boundaries, padding, multiple rows, nonfinite values and dtype controls')
