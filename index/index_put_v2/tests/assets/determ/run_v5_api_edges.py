#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise input normalization through the installed ACLNN API directly."""

import argparse
import ctypes
import os
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from golden import deterministic_e2e_golden

DEFAULT_REPEAT_COUNT = 3
DATA_PERIOD = 17
DATA_CENTER = 8
DATA_SCALE = 8
MIXED_SELF_SHAPE = (7, 11, 65)
MIXED_FIRST_INDEX = ((1,), (-1,), (1,))
MIXED_SECOND_INDEX = ((2, 3, 2, -1, 0),)
MIXED_VALUES_SHAPE = (65,)
STRIDED_SELF_SHAPE = (65, 13)
STRIDED_INDICES = (3, 1, 7, 3)
STRIDED_VALUES_SHAPE = (65, 4)
ACL_FORMAT_ND = 2
ACL_DTYPES = {torch.float32: 0, torch.int32: 3, torch.int64: 9}


def inputs(kind, device):
    def data(shape):
        count = 1
        for dim in shape:
            count *= dim
        return (
            (torch.arange(count, device=device).reshape(shape) % DATA_PERIOD).float()
            - DATA_CENTER
        ) / DATA_SCALE

    if kind == "mixed_broadcast":
        x = data(MIXED_SELF_SHAPE)
        indices = [
            torch.tensor(MIXED_FIRST_INDEX, dtype=torch.int32, device=device),
            torch.tensor(MIXED_SECOND_INDEX, dtype=torch.int64, device=device),
        ]
        return x, indices, data(MIXED_VALUES_SHAPE)
    if kind == "strided_self_and_values":
        x = data(STRIDED_SELF_SHAPE).t()
        return (
            x,
            [torch.tensor(STRIDED_INDICES, device=device)],
            data(STRIDED_VALUES_SHAPE).t(),
        )
    raise ValueError(f"unknown normalization case: {kind}")


class DirectAclnn:
    """Call the installed ACLNN ABI directly with disjoint self and values."""

    def __init__(self, vendor):
        self.meta = ctypes.CDLL("libnnopbase.so")
        self.api = ctypes.CDLL(str(vendor / "op_api/lib/libcust_opapi.so"))
        self.runtime = ctypes.CDLL("libascendcl.so")
        self.runtime.aclrtCtxSetSysParamOpt.argtypes = [ctypes.c_int, ctypes.c_int64]
        status = self.runtime.aclrtCtxSetSysParamOpt(0, 1)  # ACL_OPT_DETERMINISTIC
        if status:
            raise RuntimeError(f"aclrtCtxSetSysParamOpt returned {status}")
        ptr, i64, u64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
        self.meta.aclCreateTensor.argtypes = [
            ctypes.POINTER(i64),
            u64,
            ctypes.c_int,
            ctypes.POINTER(i64),
            i64,
            ctypes.c_int,
            ctypes.POINTER(i64),
            u64,
            ptr,
        ]
        self.meta.aclCreateTensor.restype = ptr
        self.meta.aclCreateTensorList.argtypes = [ctypes.POINTER(ptr), u64]
        self.meta.aclCreateTensorList.restype = ptr
        for name in ("aclDestroyTensor", "aclDestroyTensorList"):
            getattr(self.meta, name).argtypes = [ptr]
        self.api.aclnnIndexPutImplGetWorkspaceSize.argtypes = [
            ptr,
            ptr,
            ptr,
            ctypes.c_bool,
            ctypes.c_bool,
            ctypes.POINTER(u64),
            ctypes.POINTER(ptr),
        ]
        self.api.aclnnIndexPutImpl.argtypes = [ptr, u64, ptr, ptr]

    def tensor(self, tensor, tensor_format=ACL_FORMAT_ND):
        def array(values):
            return (ctypes.c_int64 * len(values))(*values)

        storage = tensor.untyped_storage()
        dims = array(tuple(tensor.shape))
        strides = array(tensor.stride())
        storage_shape = (
            (storage.nbytes() // tensor.element_size(),)
            if tensor_format == ACL_FORMAT_ND
            else tuple(tensor.shape)
        )
        storage_dims = array(storage_shape)
        dtype = ACL_DTYPES[tensor.dtype]
        result = self.meta.aclCreateTensor(
            dims,
            tensor.ndim,
            dtype,
            strides,
            tensor.storage_offset(),
            tensor_format,
            storage_dims,
            len(storage_shape),
            storage.data_ptr(),
        )
        if not result:
            raise RuntimeError("aclCreateTensor failed")
        return result

    def __call__(self, work, indices, values, accumulate, tensor_format=ACL_FORMAT_ND):
        tensor = self.tensor(work, tensor_format)
        updates = self.tensor(values, tensor_format)
        entries = (ctypes.c_void_p * len(indices))(*(self.tensor(i) for i in indices))
        index_list = self.meta.aclCreateTensorList(entries, len(indices))
        if not index_list:
            raise RuntimeError("aclCreateTensorList failed")
        try:
            size, executor = ctypes.c_uint64(), ctypes.c_void_p()
            status = self.api.aclnnIndexPutImplGetWorkspaceSize(
                tensor,
                index_list,
                updates,
                accumulate,
                False,
                ctypes.byref(size),
                ctypes.byref(executor),
            )
            if status:
                raise RuntimeError(f"GetWorkspaceSize returned {status}")
            workspace = torch.empty(size.value, dtype=torch.uint8, device=work.device)
            stream = torch.npu.current_stream()
            status = self.api.aclnnIndexPutImpl(
                workspace.data_ptr(), size.value, executor, stream.npu_stream
            )
            if status:
                raise RuntimeError(f"aclnnIndexPutImpl returned {status}")
            stream.synchronize()
        finally:
            self.meta.aclDestroyTensorList(index_list)  # owns the index tensor handles
            self.meta.aclDestroyTensor(updates)
            self.meta.aclDestroyTensor(tensor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    configured_vendor = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":")[0]
    parser.add_argument(
        "--vendor",
        type=Path,
        default=Path(configured_vendor) if configured_vendor else None,
    )
    args = parser.parse_args()
    if args.vendor is None:
        parser.error("set ASCEND_CUSTOM_OPP_PATH or pass --vendor")
    torch.npu.set_device(args.device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.use_deterministic_algorithms(True)
    api = DirectAclnn(args.vendor)
    results = []
    for kind in (
        "mixed_broadcast",
        "strided_self_and_values",
    ):
        for accumulate in (False, True):
            name = f"{kind}_{'add' if accumulate else 'first'}"
            try:
                x, indices, values = inputs(kind, "cpu")
                expected = deterministic_e2e_golden(
                    x.clone(), indices, values.clone(), accumulate
                )[0]
                previous = None
                for _ in range(DEFAULT_REPEAT_COUNT):
                    work, npu_indices, npu_values = inputs(kind, f"npu:{args.device}")
                    api(work, npu_indices, npu_values, accumulate)
                    actual = work.cpu()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    bits = actual.contiguous().view(torch.uint8)
                    if previous is not None and not torch.equal(bits, previous):
                        raise AssertionError("repeat outputs differ bitwise")
                    previous = bits.clone()
                result = {
                    "name": name,
                    "status": "PASS",
                    "repetitions": DEFAULT_REPEAT_COUNT,
                }
            except Exception as error:
                result = {"name": name, "status": "FAIL", "error": str(error)}
            results.append(result)
            print(json.dumps(result), flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    failed = sum(row["status"] != "PASS" for row in results)
    print(f"PASS {len(results) - failed}/{len(results)}", flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
