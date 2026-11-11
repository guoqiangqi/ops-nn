# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Execute the real two-stage ACLNN API using torch_npu storage (no forward op needed).
Usage: python run_backward.py --library /path/to/libcust_opapi.so --dtype fp16
The matching custom OPP must already be discoverable via ASCEND_CUSTOM_OPP_PATH.
"""

import argparse
import ctypes as C
import torch
import torch_npu
from reference import forward_cache, autograd_weight_gradient

P = C.c_void_p
I64 = C.c_int64
U64 = C.c_uint64


def check(code, operation):
    if code:
        raise RuntimeError(f"{operation} failed: {code}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--shape", type=int, nargs=3, metavar=("N", "H", "V"), default=(129, 17, 257)
    )
    parser.add_argument("--alpha", type=float, default=13.0)
    parser.add_argument("--grad-output", type=float, default=-2.0)
    parser.add_argument("--ignore-index", type=int, default=-100)
    args = parser.parse_args()
    n, hsize, v = args.shape
    if min(args.shape) <= 0 or not args.alpha > 0:
        parser.error("N/H/V and alpha must be positive")
    torch_npu.npu.set_device(args.device)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    base = C.CDLL("libnnopbase.so", mode=C.RTLD_GLOBAL)
    lib = C.CDLL(args.library, mode=C.RTLD_GLOBAL)
    base.aclCreateTensor.restype = P
    base.aclCreateTensor.argtypes = [
        C.POINTER(I64),
        U64,
        C.c_int,
        C.POINTER(I64),
        I64,
        C.c_int,
        C.POINTER(I64),
        U64,
        P,
    ]
    base.aclDestroyTensor.argtypes = [P]
    get = lib.aclnnChunkLossBackwardGetWorkspaceSize
    get.argtypes = [P, P, P, C.c_double, P, P, P, I64, P, C.POINTER(U64), C.POINTER(P)]
    get.restype = C.c_int
    run = lib.aclnnChunkLossBackward
    run.argtypes = [P, U64, P, P]
    run.restype = C.c_int
    torch.manual_seed(31)
    # Both token and vocab tails; generate caches without the production forward.
    h = (torch.randn(n, hsize) * 0.1).to(dtype)
    w = (torch.randn(v, hsize) * 0.1).to(dtype)
    labels = torch.randint(v, (n,))
    labels[0], labels[-1] = 0, v - 1
    maximum, denominator = forward_cache(h, w)
    a, u = torch.tensor([args.alpha]), torch.tensor([args.grad_output])
    expected = autograd_weight_gradient(
        h, w, labels, a[0], u[0], ignore_index=args.ignore_index
    )
    tensors = [t.npu() for t in (h, w, labels, maximum, denominator, u)]
    tensors.append(torch.empty_like(tensors[1]))
    dtype_ids = {torch.float32: 0, torch.float16: 1, torch.int64: 9, torch.bfloat16: 27}
    handles = []
    try:
        for tensor in tensors:
            dims = (I64 * tensor.ndim)(*tensor.shape)
            strides = (I64 * tensor.ndim)(*tensor.stride())
            handle = base.aclCreateTensor(
                dims,
                tensor.ndim,
                dtype_ids[tensor.dtype],
                strides,
                0,
                2,
                dims,
                tensor.ndim,
                P(tensor.data_ptr()),
            )
            if not handle:
                raise RuntimeError("aclCreateTensor failed")
            handles.append(handle)
        workspace_size, executor = U64(), P()
        check(
            get(
                *handles[:3],
                args.alpha,
                *handles[3:6],
                args.ignore_index,
                handles[6],
                C.byref(workspace_size),
                C.byref(executor),
            ),
            "GetWorkspaceSize",
        )
        scratch = torch.empty(
            workspace_size.value, dtype=torch.uint8, device=tensors[0].device
        )
        stream = P(torch_npu.npu.current_stream().npu_stream)
        check(
            run(P(scratch.data_ptr()), workspace_size, executor, stream),
            "ChunkLossBackward",
        )
        torch_npu.npu.synchronize()
        actual = tensors[-1].cpu().float()
        # Provisional smoke thresholds, not a substitute for the formal dual-reference L2 gate.
        atol, rtol = (0.002, 0.02) if dtype == torch.float16 else (0.012, 0.08)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        print(
            f"PASS: {args.dtype}, shape={args.shape}, workspace={workspace_size.value}, "
            f"max_abs={(actual - expected).abs().max()}"
        )
    finally:
        for handle in handles:
            base.aclDestroyTensor(handle)


if __name__ == "__main__":
    main()
