#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise normalization and values snapshots through the installed ACLNN API directly."""

import argparse
import ctypes
import os
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from golden import deterministic_e2e_golden


def inputs(kind, device):
    def data(shape):
        count = 1
        for dim in shape:
            count *= dim
        return (
            (torch.arange(count, device=device).reshape(shape) % 17).float() - 8
        ) / 8

    if kind == "mixed_broadcast":
        x = data((7, 11, 65))
        indices = [
            torch.tensor([[1], [-1], [1]], dtype=torch.int32, device=device),
            torch.tensor([[2, 3, 2, -1, 0]], dtype=torch.int64, device=device),
        ]
        return x, indices, data((65,))
    if kind == "strided_self_and_values":
        x = data((65, 13)).t()
        return x, [torch.tensor([3, 1, 7, 3], device=device)], data((65, 4)).t()
    x = data((13, 65))
    if kind == "full_values_alias":
        return x, [torch.arange(12, -1, -1, device=device)], x
    return x, [torch.tensor([7, 0, 2, 4], device=device)], x[1:5]


class DirectAclnn:
    """PyTorch rejects aliased values before dispatch; call the ACLNN ABI for those cases."""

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

    def tensor(self, tensor):
        def array(values):
            return (ctypes.c_int64 * len(values))(*values)

        storage = tensor.untyped_storage()
        dims = array(tuple(tensor.shape))
        strides = array(tensor.stride())
        storage_dims = array((storage.nbytes() // tensor.element_size(),))
        dtype = {torch.float32: 0, torch.int32: 3, torch.int64: 9}[tensor.dtype]
        result = self.meta.aclCreateTensor(
            dims,
            tensor.ndim,
            dtype,
            strides,
            tensor.storage_offset(),
            2,
            storage_dims,
            1,
            storage.data_ptr(),
        )
        if not result:
            raise RuntimeError("aclCreateTensor failed")
        return result

    def __call__(self, work, indices, values, accumulate):
        tensor = self.tensor(work)
        updates = self.tensor(values)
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
        "full_values_alias",
        "view_values_alias",
    ):
        for accumulate in (False, True):
            name = f"{kind}_{'add' if accumulate else 'first'}"
            try:
                x, indices, values = inputs(kind, "cpu")
                expected = deterministic_e2e_golden(
                    x.clone(), indices, values.clone(), accumulate
                )[0]
                previous = None
                for _ in range(3):
                    work, npu_indices, npu_values = inputs(kind, f"npu:{args.device}")
                    api(work, npu_indices, npu_values, accumulate)
                    actual = work.cpu()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    bits = actual.contiguous().view(torch.uint8)
                    if previous is not None and not torch.equal(bits, previous):
                        raise AssertionError("repeat outputs differ bitwise")
                    previous = bits.clone()
                result = {"name": name, "status": "PASS", "repetitions": 3}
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
