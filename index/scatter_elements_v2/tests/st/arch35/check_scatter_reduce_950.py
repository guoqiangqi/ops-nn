#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise both public entry points on NPU 0 with CPU PyTorch references."""

import ctypes as C
import itertools
import sys
from contextlib import ExitStack

import numpy as np
import torch

P, L, U = C.c_void_p, C.c_int64, C.c_uint64
acl = C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
base = C.CDLL("libnnopbase.so", mode=C.RTLD_GLOBAL)
C.CDLL("libopapi.so", mode=C.RTLD_GLOBAL)
ops = C.CDLL(sys.argv[1] if len(sys.argv) > 1 else "libopapi.so")
ip = C.POINTER(L)
base.aclCreateTensor.argtypes = [ip, U, C.c_int, ip, L, C.c_int, ip, U, P]
base.aclCreateTensor.restype = P


def check(code):
    if code:
        raise RuntimeError(f"ACL status {code}")


def device_alloc(nbytes, cleanup):
    addr = P()
    check(acl.aclrtMalloc(C.byref(addr), U(max(nbytes, 4)), 0))
    cleanup.callback(acl.aclrtFree, addr)
    return addr


def tensor(arr, dtype, cleanup, view=None):
    addr = device_alloc(arr.nbytes, cleanup)
    if arr.nbytes:
        check(
            acl.aclrtMemcpy(addr, U(arr.nbytes), P(arr.ctypes.data), U(arr.nbytes), 1)
        )
    dims = (L * arr.ndim)(*arr.shape)
    view = arr if view is None else view
    shape = (L * view.ndim)(*view.shape)
    strides = (L * view.ndim)(*(s // arr.itemsize for s in view.strides))
    handle = base.aclCreateTensor(
        shape, view.ndim, dtype, strides, 0, 2, dims, arr.ndim, addr
    )
    if not handle:
        raise RuntimeError("aclCreateTensor failed")
    cleanup.callback(base.aclDestroyTensor, P(handle))
    return P(handle), addr


def execute(
    x,
    dtype,
    axis,
    ids,
    src,
    mode,
    include,
    inplace,
    stream,
    view=None,
    invalid=False,
    workspace_sizes=None,
):
    with ExitStack() as cleanup:
        h, data = tensor(x, dtype, cleanup)
        ix, _ = tensor(ids, 9 if ids.dtype == np.int64 else 3, cleanup, view)
        updates = h if src is x else tensor(src, dtype, cleanup)[0]
        args = [h, L(axis), ix, updates, L(mode), C.c_bool(include)]
        dest = data
        if not inplace:
            out, dest = tensor(np.zeros_like(x), dtype, cleanup)
            args.append(out)
        name = "aclnn" + ("Inplace" if inplace else "") + "ScatterReduce"
        size, executor = U(), P()
        code = getattr(ops, name + "GetWorkspaceSize")(
            *args, C.byref(size), C.byref(executor)
        )
        if invalid:
            assert code == 161002, (name, code)
            return
        check(code)
        if workspace_sizes is not None:
            workspace_sizes.append(size.value)
        ws = device_alloc(size.value, cleanup) if size.value else P()
        check(getattr(ops, name)(ws, size, executor, stream))
        check(acl.aclrtSynchronizeStream(stream))
        result = np.empty_like(x)
        check(
            acl.aclrtMemcpy(
                P(result.ctypes.data), U(result.nbytes), dest, U(result.nbytes), 2
            )
        )
        if not inplace:
            original = np.empty_like(x)
            check(
                acl.aclrtMemcpy(
                    P(original.ctypes.data),
                    U(original.nbytes),
                    data,
                    U(original.nbytes),
                    2,
                )
            )
            np.testing.assert_array_equal(original, x)
        return result


def stored(t, dtype):
    return (t.view(torch.uint16) if dtype == 27 else t).numpy()


def check_parallel_max(stream):
    # Duplicate hits arrive from different SIMT lanes. Self and the first source
    # carry distinct zero signs or NaN payloads, observable in the returned bits.
    edges, rows, cols = 257, 5, 9
    for dtype, bits, sign, inf in [
        (0, np.uint32, 0x80000000, 0x7F800000),
        (1, np.uint16, 0x8000, 0x7C00),
        (27, np.uint16, 0x8000, 0x7F80),
    ]:
        x = np.full((rows, cols), sign, dtype=bits)
        x[:, 1::3] = inf | 3
        src = np.zeros((edges, cols), dtype=bits)
        src[1::2, 0::3] = sign
        src[:, 1::3] = np.where(np.arange(edges)[:, None] % 2, inf | 1, sign | inf | 2)
        src[:, 2::3] = np.arange(edges, dtype=bits)[:, None] + 1
        for compact in (False, True):
            idx = np.arange(edges, dtype=np.int64) % (rows - 1)
            if compact:
                view = np.broadcast_to(idx[:, None], src.shape)
            else:
                idx = (idx[:, None] + np.arange(cols)) % (rows - 1)
                view = idx
            for include, inplace in itertools.product((False, True), repeat=2):
                want = x.copy()
                for r, c in np.ndindex(rows - 1, cols):
                    hits = src[view[:, c] == r, c]
                    if c % 3 == 2:
                        want[r, c] = hits.max()
                    elif not include:
                        want[r, c] = hits[0]
                out = execute(x, dtype, 0, idx, src, 3, include, inplace, stream, view)
                np.testing.assert_array_equal(out, want)
    print("24 parallel max cases passed bitwise", flush=True)


def check_broadcast_sum(stream):
    rows, edges = 512, 4096
    # Only even rows receive updates. Each is hit more than once.
    row_ids = 2 * (np.arange(edges, dtype=np.int64) % (rows // 2))
    for include, inplace in itertools.product((False, True), repeat=2):
        sizes = []
        for columns in (16, 512):
            x = np.full((rows, columns), 3, dtype=np.float32)
            src = np.ones((edges, columns), dtype=np.float32)
            index = np.broadcast_to(row_ids[:, None], src.shape)
            result = execute(
                x,
                0,
                0,
                row_ids,
                src,
                1,
                include,
                inplace,
                stream,
                index,
                workspace_sizes=sizes,
            )
            expected = x.copy()
            expected[::2] = (3 if include else 0) + edges // (rows // 2)
            np.testing.assert_array_equal(result, expected)
        # Allow a wider private output copy, while rejecting an edges-by-columns INT64 index allocation.
        assert sizes[1] - sizes[0] <= x.nbytes, sizes
    x = np.arange(65 * 17, dtype=np.float32).reshape(65, 17)
    row_ids = np.arange(len(x), dtype=np.int64) % 13
    index = np.broadcast_to(row_ids[:, None], x.shape)
    for include in (False, True):
        expected = x.copy()
        if not include:
            expected[row_ids] = 0
        np.add.at(expected, row_ids, x)
        result = execute(x, 0, 0, row_ids, x, 1, include, True, stream, index)
        np.testing.assert_array_equal(result, expected)
    print(
        "Broadcast sum values, shared updates, and workspace growth passed", flush=True
    )


def run(stream):
    check_broadcast_sum(stream)
    rng = np.random.default_rng(318)
    count = 0
    for mode, dtype, include, inplace, layout, empty in itertools.product(
        (1, 3),
        (0, 1, 27),
        (True, False),
        (True, False),
        ("1d", "columns", "expand"),
        (True, False),
    ):
        if mode == 1 and dtype != 0:
            continue
        rank = 1 if layout == "1d" else 2
        columns = (7,) if rank == 2 else ()
        xshape = (5,) + columns
        sshape = (0 if empty else 13,) + columns
        idshape = sshape[:1] if layout == "expand" else sshape
        for itype in [np.int64, np.int32] if mode == 1 else [np.int64]:
            ids = rng.integers(0, 4, idshape, dtype=itype)
            view = np.broadcast_to(ids[:, None], sshape) if layout == "expand" else ids
            typ = {0: torch.float32, 1: torch.float16, 27: torch.bfloat16}[dtype]
            x = torch.from_numpy(rng.integers(-8, 9, xshape)).to(typ)
            src = torch.from_numpy(rng.integers(-8, 9, sshape)).to(typ)
            expected = x.scatter_reduce(
                0,
                torch.from_numpy(view.copy()).long(),
                src,
                "sum" if mode == 1 else "amax",
                include_self=include,
            )
            result = execute(
                stored(x, dtype),
                dtype,
                -rank if inplace else 0,
                ids,
                stored(src, dtype),
                mode,
                include,
                inplace,
                stream,
                view,
            )
            np.testing.assert_array_equal(result, stored(expected, dtype))
            count += 1
    for rank in range(1, 9):
        for axis in range(rank):
            shape = [2] * rank
            shape[axis] = 4
            srcshape = shape.copy()
            srcshape[axis] = 7
            x = torch.from_numpy(rng.integers(-9, 10, shape)).float()
            src = torch.from_numpy(rng.integers(-9, 10, srcshape)).float()
            ids = rng.integers(0, 3, srcshape)
            expected = x.scatter_reduce(
                axis, torch.from_numpy(ids), src, "sum", include_self=False
            )
            for inplace in [False, True]:
                res = execute(
                    x.numpy(),
                    0,
                    axis - rank,
                    ids,
                    src.numpy(),
                    1,
                    False,
                    inplace,
                    stream,
                )
                np.testing.assert_array_equal(res, expected.numpy())
                count += 1
    print(f"{count} ACLNN cases matched PyTorch", flush=True)

    # NaN, signed-zero tie and unhit positions. Check the raw bit pattern of every lane.
    for dtype, bits, sign, inf in [
        (0, np.uint32, 0x80000000, 0x7F800000),
        (1, np.uint16, 0x8000, 0x7C00),
        (27, np.uint16, 0x8000, 0x7F80),
    ]:
        x = np.array(
            [[0, sign, inf, inf | sign, 0], [sign, 0, inf | sign, inf, 0]], dtype=bits
        )
        src = np.array(
            [[sign, 0, inf | sign, inf, inf | 1], [0, sign, inf | sign, inf, 0]],
            dtype=bits,
        )
        idx = np.zeros(src.shape, dtype=np.int64)
        for include, inplace in itertools.product([False, True], repeat=2):
            want = x.copy()
            want[0] = [0, sign, inf, inf, inf | 1] if include else src[0]
            result = execute(x, dtype, 0, idx, src, 3, include, inplace, stream)
            np.testing.assert_array_equal(result, want)
    print("12 ACLNN special-value cases passed", flush=True)
    check_parallel_max(stream)

    x = np.ones((3, 4), np.float32)
    ids = np.ones((2, 4), np.int64)
    src = np.ones((2, 4), np.float32)
    for inplace in [False, True]:
        for axis, idx, updates in [
            (1, ids, src),
            (0, ids.astype(np.int32), src),
            (0, ids[:, :3].copy(), src),
        ]:
            execute(x, 0, axis, idx, updates, 3, False, inplace, stream, invalid=True)
        execute(
            np.ones((3, 4, 5), np.float32),
            0,
            0,
            np.ones((2, 2, 5), np.int64),
            np.ones((2, 4, 5), np.float32),
            1,
            False,
            inplace,
            stream,
            invalid=True,
        )
        execute(
            x.astype(np.float16),
            1,
            0,
            ids,
            src.astype(np.float16),
            1,
            False,
            inplace,
            stream,
            invalid=True,
        )
        execute(x, 0, 0, ids, src, 2, False, inplace, stream, invalid=True)
        execute(x, 0, 0, ids[:0], src[:0], 2, False, inplace, stream, invalid=True)
    print("14 invalid-parameter cases passed", flush=True)

    # Unique destinations make none and mul exact and independent of update order.
    ids = np.array([[2, 0, 1, 2], [1, 2, 0, 0]], dtype=np.int64)
    src = np.arange(2, 10, dtype=np.float32).reshape(2, 4)
    for deterministic in [0, 1]:
        check(acl.aclrtSetSysParamOpt(0, L(deterministic)))
        for mode in [0, 1, 2, 3] if not deterministic else [0, 1, 3]:
            for inplace in [False, True]:
                for include in [False, True] if mode in [1, 3] else [True]:
                    want = x.copy()
                    for r, c in np.ndindex(src.shape):
                        dest = (ids[r, c], c)
                        if mode == 0 or not include:
                            want[dest] = src[r, c]
                        elif mode == 1:
                            want[dest] += src[r, c]
                        elif mode == 2:
                            want[dest] *= src[r, c]
                        else:
                            want[dest] = max(want[dest], src[r, c])
                    np.testing.assert_array_equal(
                        execute(x, 0, 0, ids, src, mode, include, inplace, stream), want
                    )
    print("existing reductions and deterministic configurations passed", flush=True)


if __name__ == "__main__":
    check(acl.aclInit(None))
    check(acl.aclrtSetDevice(0))
    stream = P()
    check(acl.aclrtCreateStream(C.byref(stream)))
    try:
        run(stream)
    finally:
        check(acl.aclrtDestroyStream(stream))
        check(acl.aclrtResetDevice(0))
        check(acl.aclFinalize())
