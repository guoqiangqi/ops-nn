# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run ThresholdBackward through an explicitly selected built ACLNN library on NPU."""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path

import torch
import torch_npu


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class DlInfo(ct.Structure):
    _fields_ = [
        ("filename", ct.c_char_p),
        ("base", ct.c_void_p),
        ("symbol", ct.c_char_p),
        ("address", ct.c_void_p),
    ]


class NativeThreshold:
    """Use real ACL tensor metadata and the caller's NPU buffers; no fallback dispatch."""

    def __init__(self, library):
        self.path = Path(library).resolve(strict=True)
        self.lib = ct.CDLL(str(self.path))
        void, i64, u64 = ct.c_void_p, ct.c_int64, ct.c_uint64
        signatures = {
            "aclCreateTensor": (
                [
                    ct.POINTER(i64),
                    u64,
                    ct.c_int,
                    ct.POINTER(i64),
                    i64,
                    ct.c_int,
                    ct.POINTER(i64),
                    u64,
                    void,
                ],
                void,
            ),
            "aclCreateScalar": ([void, ct.c_int], void),
            "aclDestroyTensor": ([void], ct.c_int),
            "aclDestroyScalar": ([void], ct.c_int),
            "aclnnThresholdBackwardGetWorkspaceSize": (
                [void, void, void, void, ct.POINTER(u64), ct.POINTER(void)],
                ct.c_int,
            ),
            "aclnnThresholdBackward": ([void, u64, void, void], ct.c_int),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = arguments, result
        info = DlInfo()
        loader = ct.CDLL("libdl.so.2")
        loader.dladdr.argtypes = [void, ct.POINTER(DlInfo)]
        loader.dladdr.restype = ct.c_int
        address = ct.cast(self.lib.aclnnThresholdBackwardGetWorkspaceSize, void)
        require(
            loader.dladdr(address, ct.byref(info)),
            "Cannot resolve native symbol library",
        )
        require(
            Path(info.filename.decode()).resolve() == self.path,
            "Native symbol used another library",
        )

    def tensor(self, value, handles, metadata):
        dims = (ct.c_int64 * value.ndim)(*value.shape)
        strides = (ct.c_int64 * value.ndim)(*value.stride())
        storage = (ct.c_int64 * 1)(value.numel())
        metadata.extend([dims, strides, storage])
        dtype = {
            torch.float32: 0,
            torch.float16: 1,
            torch.bfloat16: 27,
            torch.int8: 2,
            torch.uint8: 4,
            torch.int32: 3,
            torch.int64: 9,
        }[value.dtype]
        handle = self.lib.aclCreateTensor(
            dims,
            value.ndim,
            dtype,
            strides,
            0,
            2,
            storage,
            1,
            ct.c_void_p(value.data_ptr()),
        )
        require(handle, "aclCreateTensor failed")
        handles.append(handle)
        return handle

    def __call__(self, grad, features, threshold):
        require(
            grad.is_contiguous() and features.is_contiguous(),
            "Smoke inputs must be contiguous",
        )
        output = torch.empty_like(grad)
        handles, metadata = [], []
        scalar_value = ct.c_float(threshold)
        scalar = self.lib.aclCreateScalar(ct.byref(scalar_value), 0)  # ACL_FLOAT
        require(scalar, "aclCreateScalar failed")

        try:
            gh = self.tensor(grad, handles, metadata)
            fh = self.tensor(features, handles, metadata)
            oh = self.tensor(output, handles, metadata)
            size, executor = ct.c_uint64(), ct.c_void_p()
            status = self.lib.aclnnThresholdBackwardGetWorkspaceSize(
                gh, fh, scalar, oh, ct.byref(size), ct.byref(executor)
            )
            require(status == 0, f"GetWorkspaceSize returned {status}")
            workspace = (
                torch.empty(size.value, dtype=torch.uint8, device=grad.device)
                if size.value
                else None
            )
            stream = ct.c_void_p(torch.npu.current_stream().npu_stream)
            pointer = (
                ct.c_void_p(workspace.data_ptr()) if workspace is not None else None
            )
            status = self.lib.aclnnThresholdBackward(
                pointer, size.value, executor, stream
            )
            require(status == 0, f"Execute returned {status}")
            torch.npu.synchronize()
            return output.cpu()
        finally:
            for handle in handles:
                self.lib.aclDestroyTensor(handle)
            self.lib.aclDestroyScalar(scalar)


def floating_cases(dtype):
    boundary = 0.7997 if dtype == torch.float16 else 0.8
    return [
        ("decimal_boundary", [0.8, 0.8125], [1, 1], boundary),
        ("negative_boundary", [-0.8125, -0.8], [2, 3], -0.8),
        (
            "nonfinite_selection",
            [-1, -0.0, 0.0, 1, float("nan")],
            [float("inf"), float("nan"), -float("inf"), 2, 3],
            0,
        ),
        ("signed_zero", [-1, 0, 1], [-0.0, -0.0, -0.0], 0),
        ("finite", [-2, -0.25, 0.25, 2], [1, 2, 3, 4], 0.125),
    ]


def run_cases(native):
    rows = []
    for dtype in [torch.float16, torch.bfloat16, torch.float32]:
        for name, values, gradients, threshold in floating_cases(dtype):
            features, grad = (
                torch.tensor(values, dtype=dtype),
                torch.tensor(gradients, dtype=dtype),
            )
            expected = torch.ops.aten.threshold_backward.default(
                grad.float(),
                features.float(),
                torch.tensor(threshold, dtype=torch.float32).item(),
            ).to(dtype)
            actual = native(grad.npu(), features.npu(), threshold)
            equal = torch.equal(actual, expected)
            zeros = expected == 0
            signs = torch.equal(
                torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
            )
            rows.append(
                {
                    "name": name,
                    "dtype": str(dtype),
                    "passed": equal and signs,
                    "expected": expected.float().tolist(),
                    "actual": actual.float().tolist(),
                }
            )
    for dtype in [torch.int8, torch.uint8, torch.int32, torch.int64]:
        features = torch.tensor([0, 1, 2], dtype=dtype)
        grad = torch.tensor([1, 2, 3], dtype=dtype)
        expected = torch.ops.aten.threshold_backward.default(grad, features, 0)
        actual = native(grad.npu(), features.npu(), 0)
        rows.append(
            {
                "name": "integer_zero_control",
                "dtype": str(dtype),
                "passed": torch.equal(actual, expected),
                "expected": expected.tolist(),
                "actual": actual.tolist(),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opapi-library",
        required=True,
        help="Explicit built op_api library, never a framework fallback",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    require(torch.npu.is_available(), "A real NPU is required")
    torch.npu.set_device(0)
    native = NativeThreshold(args.opapi_library)
    rows = run_cases(native)
    result = {
        "library": str(native.path),
        "library_sha256": hashlib.sha256(native.path.read_bytes()).hexdigest(),
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "cases": rows,
        "all_passed": all(row["passed"] for row in rows),
    }
    text = json.dumps(result, indent=2)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
