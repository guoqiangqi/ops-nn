#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify ACLNN in-place updates, including fallback views and untouched storage.

Run with a built API library, for example:
    python test_noncontiguous_writeback.py --opapi-library /path/to/libopapi.so
"""

import argparse
import ctypes as ct
import itertools
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


ACL_DTYPES = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 27,
    torch.int32: 3,
    torch.int64: 9,
}
LAYOUTS = {
    "contiguous": (3, 1),
    "direct_stride": (6, 1),
    "fallback_inner_stride": (6, 2),
    "fallback_transpose": (1, 2),
}


class ScatterNdUpdate:
    def __init__(self, library):
        self.lib = ct.CDLL(library)
        int64_ptr = ct.POINTER(ct.c_int64)
        self.lib.aclCreateTensor.argtypes = [
            int64_ptr,
            ct.c_uint64,
            ct.c_int,
            int64_ptr,
            ct.c_int64,
            ct.c_int,
            int64_ptr,
            ct.c_uint64,
            ct.c_void_p,
        ]
        self.lib.aclCreateTensor.restype = ct.c_void_p
        self.lib.aclDestroyTensor.argtypes = [ct.c_void_p]
        self.lib.aclDestroyTensor.restype = ct.c_int32
        self.lib.aclnnScatterNdUpdateGetWorkspaceSize.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.POINTER(ct.c_uint64),
            ct.POINTER(ct.c_void_p),
        ]
        self.lib.aclnnScatterNdUpdateGetWorkspaceSize.restype = ct.c_int32
        self.lib.aclnnScatterNdUpdate.argtypes = [
            ct.c_void_p,
            ct.c_uint64,
            ct.c_void_p,
            ct.c_void_p,
        ]
        self.lib.aclnnScatterNdUpdate.restype = ct.c_int32

    def descriptor(self, tensor):
        shape = (ct.c_int64 * tensor.ndim)(*tensor.shape)
        strides = (ct.c_int64 * tensor.ndim)(*tensor.stride())
        storage = tensor.untyped_storage()
        storage_shape = (ct.c_int64 * 1)(storage.nbytes() // tensor.element_size())
        descriptor = self.lib.aclCreateTensor(
            shape,
            tensor.ndim,
            ACL_DTYPES[tensor.dtype],
            strides,
            tensor.storage_offset(),
            2,
            storage_shape,
            1,
            storage.data_ptr(),
        )
        if not descriptor:
            raise RuntimeError("aclCreateTensor returned null")
        return descriptor

    def __call__(self, var, indices, updates):
        handles = []
        try:
            for tensor in (var, indices, updates):
                handles.append(self.descriptor(tensor))
            size = ct.c_uint64()
            executor = ct.c_void_p()
            status = self.lib.aclnnScatterNdUpdateGetWorkspaceSize(
                *handles,
                ct.byref(size),
                ct.byref(executor),
            )
            result = {"query_status": status, "workspace_bytes": size.value}
            if status:
                return result
            workspace = torch.empty(size.value, dtype=torch.uint8, device=var.device)
            result["execute_status"] = self.lib.aclnnScatterNdUpdate(
                workspace.data_ptr() if size.value else None,
                size.value,
                executor,
                torch.npu.current_stream().npu_stream,
            )
            # Keep descriptors and workspace alive until all operations finish.
            torch.npu.synchronize()
            return result
        finally:
            for descriptor in handles:
                self.lib.aclDestroyTensor(descriptor)


def run_case(api, layout, dtype, index_dtype, offset, strided_inputs=False):
    strides = LAYOUTS[layout]
    shape = (3, 3) if strided_inputs else (2, 3)
    rows = [2, 0] if strided_inputs else [1]
    storage_size = (
        offset + sum((dim - 1) * step for dim, step in zip(shape, strides)) + 6
    )
    initial = (torch.arange(storage_size, dtype=torch.float32) - 20).to(dtype)
    expected = initial.clone()
    updates_cpu = (
        torch.arange(70, 70 + len(rows) * 3, dtype=torch.float32)
        .to(dtype)
        .reshape(-1, 3)
    )
    # CPU tensor assignment is the independent reference. Compare the complete
    # storage, including untouched rows, gaps, and the prefix/suffix of the view.
    expected.as_strided(shape, strides, offset)[rows] = updates_cpu

    backing = initial.npu()
    var = backing.as_strided(shape, strides, offset)
    if strided_inputs:
        indices_cpu = torch.full((len(rows), 2), -1, dtype=index_dtype)
        indices_cpu[:, 0] = torch.tensor(rows, dtype=index_dtype)
        indices = indices_cpu.npu()[:, :1]
        updates_storage = torch.full((len(rows), 6), -1, dtype=dtype)
        updates_storage[:, ::2] = updates_cpu
        updates = updates_storage.npu()[:, ::2]
        assert not indices.is_contiguous() and not updates.is_contiguous()
    else:
        indices = torch.tensor(rows, dtype=index_dtype).reshape(-1, 1).npu()
        updates = updates_cpu.npu()
    original_layout = (
        var.data_ptr(),
        tuple(var.shape),
        var.stride(),
        var.storage_offset(),
    )
    torch.npu.synchronize()
    result = {
        "layout": layout,
        "shape": shape,
        "stride": strides,
        "offset": offset,
        "dtype": str(dtype),
        "index_dtype": str(index_dtype),
        "strided_inputs": strided_inputs,
        **api(var, indices, updates),
    }
    actual = backing.cpu()
    result["storage_byte_mismatches"] = torch.count_nonzero(
        actual.view(torch.uint8) != expected.view(torch.uint8)
    ).item()
    result["layout_preserved"] = original_layout == (
        var.data_ptr(),
        tuple(var.shape),
        var.stride(),
        var.storage_offset(),
    )
    result["passed"] = (
        result["query_status"] == 0
        and result.get("execute_status") == 0
        and result["storage_byte_mismatches"] == 0
        and result["layout_preserved"]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opapi-library", default="libopapi.so")
    parser.add_argument("--layout", choices=LAYOUTS)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    api = ScatterNdUpdate(args.opapi_library)
    report = {
        "library": args.opapi_library,
        "device": torch.npu.get_device_name(),
        "cases": [],
    }
    layouts = (args.layout,) if args.layout else LAYOUTS
    for layout, dtype, index_dtype, offset in itertools.product(
        layouts,
        (torch.float32, torch.float16, torch.bfloat16),
        (torch.int32, torch.int64),
        (0, 3),
    ):
        result = run_case(api, layout, dtype, index_dtype, offset)
        report["cases"].append(result)
        print(json.dumps(result), flush=True)
    # Exercise the same fallback with noncontiguous indices and updates too.
    if args.layout is None or args.layout == "fallback_inner_stride":
        for dtype, index_dtype, offset in itertools.product(
            (torch.float32, torch.float16, torch.bfloat16),
            (torch.int32, torch.int64),
            (0, 3),
        ):
            result = run_case(
                api, "fallback_inner_stride", dtype, index_dtype, offset, True
            )
            report["cases"].append(result)
            print(json.dumps(result), flush=True)
    passed = sum(case["passed"] for case in report["cases"])
    report["passed"] = passed == len(report["cases"])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "total": len(report["cases"])}), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
