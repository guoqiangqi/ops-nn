#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Execute an AfcV475102 single-op OM with ctypes and validate the output.

The target machine needs only Python 3 and the CANN runtime.  It does not need
the ops-nn source tree, a compiler, NumPy, EasyASC, or an installed AFC OPP.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path


ACL_SUCCESS = 0
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_FORMAT_ND = 2

ACL_DTYPE = {"float32": 0, "float16": 1, "int8": 2, "uint8": 4}
DTYPE_BYTES = {"float32": 4, "float16": 2, "int8": 1, "uint8": 1}

_ACL = None


def recent_error() -> str:
    if _ACL is None:
        return ""
    function = getattr(_ACL, "aclGetRecentErrMsg", None)
    if function is None:
        return ""
    message = function()
    if not message:
        return ""
    return "\n---- aclGetRecentErrMsg ----\n" + message.decode(errors="replace")


def fail(message: str) -> None:
    raise RuntimeError(message + recent_error())


def check(code: int, operation: str) -> None:
    if code != ACL_SUCCESS:
        fail(f"{operation} failed: {code}")


def load_acl():
    try:
        acl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
    except OSError as error:
        fail(f"cannot load libascendcl.so: {error}; source the CANN runtime environment first")

    void_p = ctypes.c_void_p
    int32 = ctypes.c_int32
    integer = ctypes.c_int
    size = ctypes.c_size_t
    char_p = ctypes.c_char_p
    required = [
        ("aclInit", [char_p], integer),
        ("aclFinalize", [], integer),
        ("aclrtSetDevice", [int32], integer),
        ("aclrtResetDevice", [int32], integer),
        ("aclrtCreateStream", [ctypes.POINTER(void_p)], integer),
        ("aclrtDestroyStream", [void_p], integer),
        ("aclrtSynchronizeStream", [void_p], integer),
        ("aclrtMalloc", [ctypes.POINTER(void_p), size, integer], integer),
        ("aclrtFree", [void_p], integer),
        ("aclrtMemcpy", [void_p, size, void_p, size, integer], integer),
        ("aclCreateTensorDesc", [integer, integer, ctypes.POINTER(ctypes.c_int64), integer], void_p),
        ("aclDestroyTensorDesc", [void_p], None),
        ("aclCreateDataBuffer", [void_p, size], void_p),
        ("aclDestroyDataBuffer", [void_p], integer),
        ("aclopCreateAttr", [], void_p),
        ("aclopSetAttrInt", [void_p, char_p, ctypes.c_int64], integer),
        ("aclopDestroyAttr", [void_p], None),
        (
            "aclopExecuteV2",
            [
                char_p,
                integer,
                ctypes.POINTER(void_p),
                ctypes.POINTER(void_p),
                integer,
                ctypes.POINTER(void_p),
                ctypes.POINTER(void_p),
                void_p,
                void_p,
            ],
            integer,
        ),
    ]
    optional = [
        ("aclopLoad", [void_p, size], integer),
        ("aclopSetModelDir", [char_p], integer),
        ("aclGetRecentErrMsg", [], char_p),
    ]
    for name, arguments, result in required:
        function = getattr(acl, name, None)
        if function is None:
            fail(f"libascendcl.so does not export {name}")
        function.argtypes = arguments
        function.restype = result
    for name, arguments, result in optional:
        function = getattr(acl, name, None)
        if function is not None:
            function.argtypes = arguments
            function.restype = result
    global _ACL
    _ACL = acl
    return acl


def element_count(shape: list[int]) -> int:
    result = 1
    for value in shape:
        result *= value
    return result


def report_times(values: list[float]) -> None:
    ordered = sorted(values)
    deviation = statistics.pstdev(ordered) if len(ordered) > 1 else 0.0
    print(
        "host latency: n=%d min=%.3f us p50=%.3f us mean=%.3f us max=%.3f us stdev=%.3f us"
        % (
            len(ordered),
            ordered[0],
            statistics.median(ordered),
            sum(ordered) / len(ordered),
            ordered[-1],
            deviation,
        )
    )


def run(case_dir: Path, om_path: Path, device: int, repeat: int, warmup: int, tolerance: float | None) -> None:
    metadata = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    if metadata.get("op") != "AfcV475102":
        fail(f"unexpected op in case.json: {metadata.get('op')!r}")
    if len(metadata.get("inputs", [])) != 5:
        fail("case.json must contain exactly five inputs")
    if repeat < 1 or warmup < 0:
        fail("repeat must be >= 1 and warmup must be >= 0")

    inputs = []
    for entry in metadata["inputs"]:
        dtype = entry["dtype"]
        shape = entry["shape"]
        data = (case_dir / entry["file"]).read_bytes()
        expected = element_count(shape) * DTYPE_BYTES[dtype]
        if len(data) != expected:
            fail(f"{entry['file']} has {len(data)} bytes, expected {expected}")
        inputs.append((dtype, shape, data))

    output_shape = metadata["output"]["shape"]
    output_elements = element_count(output_shape)
    reference_blob = (case_dir / metadata["reference"]).read_bytes()
    if len(reference_blob) != output_elements * 4:
        fail("reference_out.bin size does not match the output shape")
    reference = struct.unpack(f"<{output_elements}f", reference_blob)
    relative_tolerance = tolerance if tolerance is not None else float(metadata["relative_tolerance"])

    acl = load_acl()
    stream = ctypes.c_void_p()
    initialized = False
    device_set = False
    attr = None
    descriptions = []
    buffers = []
    device_pointers = []
    host_keepalive = []
    om_keepalive = None
    try:
        check(acl.aclInit(None), "aclInit")
        initialized = True

        om_blob = om_path.read_bytes()
        if not om_blob:
            fail(f"OM is empty: {om_path}")
        load_model = getattr(acl, "aclopLoad", None)
        if load_model is not None:
            om_keepalive = ctypes.create_string_buffer(om_blob, len(om_blob))
            check(load_model(ctypes.cast(om_keepalive, ctypes.c_void_p), len(om_blob)), "aclopLoad")
        else:
            set_model_dir = getattr(acl, "aclopSetModelDir", None)
            if set_model_dir is None:
                fail("CANN runtime exports neither aclopLoad nor aclopSetModelDir")
            siblings = list(om_path.parent.glob("*.om"))
            if len(siblings) != 1:
                fail("aclopSetModelDir fallback requires exactly one OM in the model directory")
            check(set_model_dir(str(om_path.parent).encode()), "aclopSetModelDir")

        check(acl.aclrtSetDevice(device), f"aclrtSetDevice({device})")
        device_set = True
        check(acl.aclrtCreateStream(ctypes.byref(stream)), "aclrtCreateStream")

        def add_tensor(dtype: str, shape: list[int], data: bytes) -> None:
            pointer = ctypes.c_void_p()
            check(acl.aclrtMalloc(ctypes.byref(pointer), len(data), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")
            host = ctypes.create_string_buffer(data, len(data))
            host_keepalive.append(host)
            check(
                acl.aclrtMemcpy(
                    pointer,
                    len(data),
                    ctypes.cast(host, ctypes.c_void_p),
                    len(data),
                    ACL_MEMCPY_HOST_TO_DEVICE,
                ),
                "aclrtMemcpy(H2D)",
            )
            dimensions = (ctypes.c_int64 * len(shape))(*shape)
            description = acl.aclCreateTensorDesc(ACL_DTYPE[dtype], len(shape), dimensions, ACL_FORMAT_ND)
            if not description:
                fail("aclCreateTensorDesc returned null")
            buffer = acl.aclCreateDataBuffer(pointer, len(data))
            if not buffer:
                fail("aclCreateDataBuffer returned null")
            device_pointers.append(pointer)
            descriptions.append(description)
            buffers.append(buffer)

        for dtype, shape, data in inputs:
            add_tensor(dtype, shape, data)
        sentinel = struct.pack("<I", 0x7FC00000) * output_elements
        add_tensor("float32", output_shape, sentinel)

        input_count = len(inputs)
        input_desc = (ctypes.c_void_p * input_count)(*descriptions[:input_count])
        input_buffers = (ctypes.c_void_p * input_count)(*buffers[:input_count])
        output_desc = (ctypes.c_void_p * 1)(descriptions[input_count])
        output_buffers = (ctypes.c_void_p * 1)(buffers[input_count])

        attr = acl.aclopCreateAttr()
        if not attr:
            fail("aclopCreateAttr returned null")
        for name in ("nch", "ntile", "ngrp"):
            check(acl.aclopSetAttrInt(attr, name.encode(), int(metadata["attrs"][name])), f"set attr {name}")

        durations = []
        for iteration in range(warmup + repeat):
            started = time.perf_counter()
            result = acl.aclopExecuteV2(
                metadata["op"].encode(),
                input_count,
                input_desc,
                input_buffers,
                1,
                output_desc,
                output_buffers,
                attr,
                stream,
            )
            if result != ACL_SUCCESS:
                fail(
                    "aclopExecuteV2 failed with %d. Verify that op type, all five shapes/dtypes, and "
                    "nch/ntile/ngrp exactly match case/singleop.json." % result
                )
            check(acl.aclrtSynchronizeStream(stream), "aclrtSynchronizeStream")
            elapsed = (time.perf_counter() - started) * 1e6
            if iteration >= warmup:
                durations.append(elapsed)

        result_blob = ctypes.create_string_buffer(output_elements * 4)
        check(
            acl.aclrtMemcpy(
                ctypes.cast(result_blob, ctypes.c_void_p),
                output_elements * 4,
                device_pointers[input_count],
                output_elements * 4,
                ACL_MEMCPY_DEVICE_TO_HOST,
            ),
            "aclrtMemcpy(D2H)",
        )
        actual = struct.unpack(f"<{output_elements}f", result_blob.raw)
        if any(math.isnan(value) for value in actual):
            fail("output still contains the NaN sentinel; the kernel did not write every element")

        maximum_reference = max(abs(value) for value in reference)
        maximum_error = max(abs(got - want) for got, want in zip(actual, reference))
        relative_error = maximum_error / maximum_reference if maximum_reference else maximum_error
        report_times(durations)
        print(
            "[afc-v47-5102] valid=%d/%d max_abs=%.6e rel=%.6e tol=%.6e %s"
            % (
                output_elements,
                output_elements,
                maximum_error,
                relative_error,
                relative_tolerance,
                "OK" if relative_error < relative_tolerance else "FAIL",
            )
        )
        print("actual[:8]   =", list(actual[:8]))
        print("reference[:8]=", list(reference[:8]))
        if relative_error >= relative_tolerance:
            raise SystemExit(2)
    finally:
        if attr:
            acl.aclopDestroyAttr(attr)
        for buffer in reversed(buffers):
            acl.aclDestroyDataBuffer(buffer)
        for description in reversed(descriptions):
            acl.aclDestroyTensorDesc(description)
        for pointer in reversed(device_pointers):
            acl.aclrtFree(pointer)
        if stream.value:
            acl.aclrtDestroyStream(stream)
        if device_set:
            acl.aclrtResetDevice(device)
        if initialized:
            acl.aclFinalize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--om", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--tolerance", type=float)
    args = parser.parse_args()
    try:
        run(args.case_dir.resolve(), args.om.resolve(), args.device, args.repeat, args.warmup, args.tolerance)
    except RuntimeError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
