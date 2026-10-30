# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Direct ACLNN checks for the PR1+PR2 workspace path on A2/A3.

Use --library with a matching integrated or diagnostic API and vendor package.
--suite public checks the unchanged PR1 production restrictions.
"""

import argparse
import ctypes as C
import gc
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch_npu


def check(status, operation):
    if status:
        raise RuntimeError(f"{operation} returned {status}")


class Aclnn:
    def __init__(self, library):
        self.base = C.CDLL("libnnopbase.so", mode=C.RTLD_GLOBAL)
        self.library = C.CDLL(library, mode=C.RTLD_LOCAL)
        self.base.aclCreateTensor.argtypes = [
            C.POINTER(C.c_int64),
            C.c_uint64,
            C.c_int,
            C.POINTER(C.c_int64),
            C.c_int64,
            C.c_int,
            C.POINTER(C.c_int64),
            C.c_uint64,
            C.c_void_p,
        ]
        self.base.aclCreateTensor.restype = C.c_void_p
        self.base.aclDestroyTensor.argtypes = [C.c_void_p]
        self.base.aclDestroyTensor.restype = C.c_int
        common = [C.c_void_p, C.c_int64, C.c_void_p, C.c_void_p, C.c_int64, C.c_bool]
        for inplace in [False, True]:
            name = "aclnnInplaceScatterReduce" if inplace else "aclnnScatterReduce"
            query = getattr(self.library, name + "GetWorkspaceSize")
            query.argtypes = (
                common
                + ([] if inplace else [C.c_void_p])
                + [C.POINTER(C.c_uint64), C.POINTER(C.c_void_p)]
            )
            query.restype = C.c_int
            execute = getattr(self.library, name)
            execute.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_void_p]
            execute.restype = C.c_int

    def descriptor(self, tensor):
        dims = (C.c_int64 * tensor.dim())(*tensor.shape)
        strides = (C.c_int64 * tensor.dim())(*tensor.stride())
        storage = (C.c_int64 * 1)(
            tensor.untyped_storage().nbytes() // tensor.element_size()
        )
        dtype = {
            torch.float32: 0,
            torch.float16: 1,
            torch.int32: 3,
            torch.int64: 9,
            torch.bfloat16: 27,
        }[tensor.dtype]
        pointer = self.base.aclCreateTensor(
            dims,
            tensor.dim(),
            dtype,
            strides,
            tensor.storage_offset(),
            2,
            storage,
            1,
            tensor.untyped_storage().data_ptr(),
        )
        if not pointer:
            raise RuntimeError("aclCreateTensor returned null")
        return pointer

    def run_case(
        self, x, index, src, dim=0, include=False, inplace=False, out=None, mode=1
    ):
        torch.npu.current_stream().synchronize()
        start = time.perf_counter()
        before = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        if out is None:
            out = (
                x
                if inplace
                else torch.empty_like(x, memory_format=torch.contiguous_format)
            )
        tensors = [x, index, src] + ([] if inplace else [out])
        descriptors = [self.descriptor(t) for t in tensors]
        name = "aclnnInplaceScatterReduce" if inplace else "aclnnScatterReduce"
        size, executor = C.c_uint64(), C.c_void_p()
        args = [descriptors[0], dim, descriptors[1], descriptors[2], mode, include]
        args += ([] if inplace else [descriptors[3]]) + [
            C.byref(size),
            C.byref(executor),
        ]
        try:
            status = getattr(self.library, name + "GetWorkspaceSize")(*args)
            result = {"query_status": status, "workspace_bytes": size.value}
            if status:
                return result, None
            workspace = torch.empty(size.value, dtype=torch.uint8, device=x.device)
            execution_start = time.perf_counter()
            check(
                getattr(self.library, name)(
                    workspace.data_ptr() if size.value else None,
                    size.value,
                    executor,
                    torch.npu.current_stream().npu_stream,
                ),
                name,
            )
            torch.npu.current_stream().synchronize()
            end = time.perf_counter()
            result.update(
                total_ms=(end - start) * 1000,
                execute_ms=(end - execution_start) * 1000,
                peak_extra_bytes=torch.npu.max_memory_allocated() - before,
            )
            return result, out
        finally:
            for descriptor in descriptors:
                check(self.base.aclDestroyTensor(descriptor), "aclDestroyTensor")


def offset_tensor(tensor):
    storage = torch.empty(tensor.numel() + 16, dtype=tensor.dtype, device=tensor.device)
    view = storage[16:].view(tensor.shape)
    view.copy_(tensor)
    return view


def make_case(n, e, f, layout, dtype, special=False, offset=False):
    initial = (torch.arange(n * f).reshape(n, f) % 11).float() + 100
    source = (torch.arange(e * f).reshape(e, f) % 9).float() - 4
    rows = (torch.arange(e) * 17) % max(1, n - 3)
    if layout == "expanded":
        index = rows[:, None].expand(e, f)
    else:
        index = (rows[:, None] + torch.arange(f)[None, :] * 7) % max(1, n - 3)
    if special:
        initial[0:3] = float("nan")
        source[0] = float("nan")
        source[1] = float("inf")
        source[2] = -float("inf")
    x, src = initial.npu(), source.npu()
    if layout == "expanded":
        row_device = rows.to(dtype=dtype, device="npu")
        if offset:
            row_device = offset_tensor(row_device)
        idx = row_device[:, None].expand(e, f)
    else:
        idx = index.to(dtype=dtype, device="npu")
        if offset:
            idx = offset_tensor(idx)
    if offset:
        x, src = offset_tensor(x), offset_tensor(src)
    return initial, index, source, x, idx, src


def correctness(api, save):
    shapes = [
        (17, 97, 7),
        (1024, 4096, 64),
        (65536, 131072, 64),
        (65536, 262144, 64),
        (32771, 131075, 65),
    ]
    for n, e, f in shapes:
        for layout in ("expanded", "independent"):
            for dtype in (torch.int32, torch.int64):
                special = n == 32771
                initial, index, source, x, idx, src = make_case(
                    n, e, f, layout, dtype, special=special, offset=special
                )
                for include in (False, True):
                    expected = initial.scatter_reduce(
                        0, index, source, "sum", include_self=include
                    )
                    for inplace in (False, True):
                        x.copy_(initial)
                        result, out = api.run_case(
                            x, idx, src, -2 if special else 0, include, inplace
                        )
                        check(result["query_status"], "query")
                        torch.testing.assert_close(
                            out.cpu(), expected, rtol=0, atol=0, equal_nan=True
                        )
                        if not inplace and not include:
                            torch.testing.assert_close(
                                x.cpu(), initial, rtol=0, atol=0, equal_nan=True
                            )
                        save(
                            dict(
                                case="numerical",
                                n=n,
                                e=e,
                                f=f,
                                layout=layout,
                                dtype=str(dtype),
                                include_self=include,
                                inplace=inplace,
                                special=special,
                                self_preserved=torch.allclose(
                                    x.cpu(), initial, rtol=0, atol=0, equal_nan=True
                                ),
                                passed=True,
                                **result,
                            )
                        )
                        del out
    # Empty inputs and unsupported layouts retain the existing execution path.
    for dim in (0, 1, -1):
        for inplace in (False, True):
            shape, source_shape = ((19, 7), (0, 7)) if dim == 0 else ((7, 19), (7, 0))
            x = torch.randn(shape, device="npu")
            src = torch.empty(source_shape, device="npu")
            idx = torch.empty(source_shape, dtype=torch.int64, device="npu")
            result, out = api.run_case(x, idx, src, dim, False, inplace)
            check(result["query_status"], "empty query")
            torch.testing.assert_close(out, x, rtol=0, atol=0)
            save(dict(case="empty", dim=dim, inplace=inplace, passed=True, **result))
    initial, index, source, x, idx, src = make_case(
        65536, 262144, 64, "expanded", torch.int64
    )
    expected = initial.scatter_reduce(0, index, source, "sum", include_self=False)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        x.copy_(initial)
        result, out = api.run_case(x, idx, src, include=False)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    save(dict(case="non_default_stream", passed=True, **result))
    del out
    # Repeated calls own and release their executor/workspace independently.
    result, out = api.run_case(x, idx, src, inplace=True)
    del out
    gc.collect()
    before = torch.npu.memory_allocated()
    for _ in range(100):
        result, out = api.run_case(x, idx, src, inplace=True)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        del out
    gc.collect()
    after = torch.npu.memory_allocated()
    assert after == before, (before, after)
    save(dict(case="repeat_100", active_before=before, active_after=after, passed=True))


def fallbacks(api, save):
    for case in (
        "self_strided",
        "source_strided",
        "index_strided",
        "output_strided",
        "self_output_partial_alias",
        "source_output_alias",
        "index_output_alias",
    ):
        initial, index, source, x, idx, src = make_case(
            32768, 262144, 32, "independent", torch.int32
        )
        expected = initial.scatter_reduce(0, index, source, "sum", include_self=False)
        out = None
        if case == "self_strided":
            x = x.t().contiguous().t()
        elif case == "source_strided":
            src = src.t().contiguous().t()
        elif case == "index_strided":
            idx = idx.t().contiguous().t()
        elif case == "output_strided":
            out = torch.empty(x.shape[1], x.shape[0], device="npu").t()
        elif case == "self_output_partial_alias":
            storage = torch.empty(x.numel() + 16, device="npu")
            x = storage[:-16].view_as(x)
            x.copy_(initial)
            out = storage[16:].view_as(x)
        elif case == "source_output_alias":
            out = src[: x.shape[0]]
        else:
            out = idx.view(torch.float32)[: x.shape[0]]
        result, actual = api.run_case(x, idx, src, out=out)
        check(result["query_status"], "fallback query")
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        save(dict(case=case, passed=True, **result))
        del actual, out


def benchmark(api, save, warmup, samples):
    for layout in ("expanded", "independent"):
        for include in (False, True):
            for inplace in (False, True):
                initial, index, source, x, idx, src = make_case(
                    65536, 262144, 64, layout, torch.int64
                )
                expected = initial.scatter_reduce(
                    0, index, source, "sum", include_self=include
                )
                records = []
                for iteration in range(warmup + samples):
                    x.copy_(initial)
                    result, out = api.run_case(
                        x, idx, src, include=include, inplace=inplace
                    )
                    check(result["query_status"], "benchmark query")
                    if iteration == 0 or iteration == warmup + samples - 1:
                        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
                    if iteration >= warmup:
                        records.append(result)
                    del out
                summary = {}
                for metric in ("total_ms", "execute_ms"):
                    values = [record[metric] for record in records]
                    summary[metric + "_median"] = statistics.median(values)
                    summary[metric + "_p95"] = sorted(values)[
                        int(0.95 * (len(values) - 1))
                    ]
                save(
                    dict(
                        case="benchmark",
                        layout=layout,
                        include_self=include,
                        inplace=inplace,
                        warmup=warmup,
                        samples=samples,
                        records=records,
                        workspace_bytes=records[-1]["workspace_bytes"],
                        peak_extra_bytes=max(
                            record["peak_extra_bytes"] for record in records
                        ),
                        passed=True,
                        **summary,
                    )
                )


def public(api, save):
    for mode in (1, 2, 3, 4, 5):
        for include in (False, True):
            for inplace in (False, True):
                x = torch.ones(17, 3, device="npu")
                idx = torch.zeros(97, 3, dtype=torch.int64, device="npu")
                src = torch.ones(97, 3, device="npu")
                result, out = api.run_case(
                    x, idx, src, include=include, inplace=inplace, mode=mode
                )
                expected_status = 0 if mode == 1 and include else 161002
                assert result["query_status"] == expected_status, result
                save(
                    dict(
                        case="public_gate",
                        mode=mode,
                        include_self=include,
                        inplace=inplace,
                        passed=True,
                        **result,
                    )
                )
                del out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--suite",
        choices=("correctness", "benchmark", "public", "fallbacks"),
        default="correctness",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=50)
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 2:
        parser.error("warmup must be nonnegative and samples must be at least 2")
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(20261030)
    results = []

    def save(result):
        results.append(result)
        print(
            json.dumps({k: v for k, v in result.items() if k != "records"}), flush=True
        )
        args.output.write_text(
            json.dumps(
                dict(
                    library=args.library,
                    vendor=os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
                    visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                    torch=torch.__version__,
                    torch_npu=torch_npu.__version__,
                    results=results,
                ),
                indent=2,
            )
            + "\n"
        )

    api = Aclnn(args.library)
    if args.suite == "benchmark":
        benchmark(api, save, args.warmup, args.samples)
    elif args.suite == "public":
        public(api, save)
    elif args.suite == "fallbacks":
        fallbacks(api, save)
    else:
        correctness(api, save)


if __name__ == "__main__":
    main()
