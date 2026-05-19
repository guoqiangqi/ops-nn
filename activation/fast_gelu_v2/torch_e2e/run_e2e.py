#!/usr/bin/env python3
"""
FastGeluV2 torch-npu E2E verification.

Calls aclnnFastGeluV2 via ctypes (two-phase aclnn pattern) and verifies
the output against a CPU golden implementation.

Usage:
    source ~/Ascend/cann-9.0.0/bin/setenv.bash
    export LD_LIBRARY_PATH=~/Ascend/cann-9.0.0/opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH
    python run_e2e.py
"""
import os
import ctypes
from ctypes import c_void_p, c_uint64, c_int64, c_int32, POINTER, byref

os.environ.setdefault("ASCEND_GLOBAL_LOG_LEVEL", "1")
os.environ.setdefault("ASCEND_SLOG_PRINT_TO_STDOUT", "1")

import torch
import torch_npu

torch.npu.set_device(0)
device = "npu"

ACL_FLOAT = 0
ACL_FLOAT16 = 1
ACL_BF16 = 27
ACL_FORMAT_ND = 2

DTYPE_MAP = {
    torch.float32: ACL_FLOAT,
    torch.float16: ACL_FLOAT16,
    torch.bfloat16: ACL_BF16,
}

libopapi = ctypes.CDLL("libopapi.so")
libcust = ctypes.CDLL("libcust_opapi.so")

aclCreateTensor = libopapi.aclCreateTensor
aclCreateTensor.restype = c_void_p
aclCreateTensor.argtypes = [
    POINTER(c_int64), c_uint64, c_int32,
    POINTER(c_int64), c_int64, c_int32,
    POINTER(c_int64), c_uint64, c_void_p,
]

aclDestroyTensor = libopapi.aclDestroyTensor
aclDestroyTensor.restype = c_int32
aclDestroyTensor.argtypes = [c_void_p]

aclnnGetWS = libcust.aclnnFastGeluV2GetWorkspaceSize
aclnnGetWS.restype = c_int32
aclnnGetWS.argtypes = [c_void_p, c_void_p, POINTER(c_uint64), POINTER(c_void_p)]

aclnnExec = libcust.aclnnFastGeluV2
aclnnExec.restype = c_int32
aclnnExec.argtypes = [c_void_p, c_uint64, c_void_p, c_void_p]


def torch_to_acl_tensor(t):
    ndim = t.dim()
    shape = (c_int64 * ndim)(*t.shape)
    strides = (c_int64 * ndim)(*t.stride())
    storage_shape = (c_int64 * ndim)(*t.shape)
    acl_dtype = DTYPE_MAP[t.dtype]
    return aclCreateTensor(
        shape, ndim, acl_dtype,
        strides, 0, ACL_FORMAT_ND,
        storage_shape, ndim, c_void_p(t.data_ptr()),
    )


def fast_gelu_v2_golden(x):
    x_f32 = x.float()
    eps = 1e-12
    x_eps = x_f32 + eps
    abs_x_eps = torch.abs(x_eps)
    sgn_x = x_eps / abs_x_eps
    abs_x = torch.abs(x_f32)
    scaled_x = 0.7071 * abs_x
    clipped_x = torch.clamp(scaled_x, max=1.769)
    diff = clipped_x - 1.769
    sq = diff * diff
    inner = -0.1444 * sq + 0.5
    bracket = sgn_x * inner + 0.5
    result = x_f32 * bracket
    return result.to(x.dtype)


def test_fast_gelu_v2(shape, dtype, atol, rtol):
    x_cpu = torch.randn(shape, dtype=dtype)
    golden = fast_gelu_v2_golden(x_cpu)

    x_npu = x_cpu.to(device)
    out_npu = torch.empty_like(x_npu)

    acl_x = torch_to_acl_tensor(x_npu)
    acl_out = torch_to_acl_tensor(out_npu)

    ws_size = c_uint64(0)
    executor = c_void_p(0)
    ret = aclnnGetWS(acl_x, acl_out, byref(ws_size), byref(executor))
    assert ret == 0, f"aclnnFastGeluV2GetWorkspaceSize failed: {ret}"

    ws_ptr = c_void_p(0)
    if ws_size.value > 0:
        ws_tensor = torch.empty(ws_size.value, dtype=torch.uint8, device=device)
        ws_ptr = c_void_p(ws_tensor.data_ptr())

    stream_ptr = torch_npu._C._npu_getCurrentRawStream(0)
    ret = aclnnExec(ws_ptr, ws_size, executor, c_void_p(stream_ptr))
    assert ret == 0, f"aclnnFastGeluV2 failed: {ret}"

    torch.npu.synchronize()

    aclDestroyTensor(acl_x)
    aclDestroyTensor(acl_out)

    out_cpu = out_npu.cpu()
    close = torch.allclose(out_cpu.float(), golden.float(), atol=atol, rtol=rtol)
    max_diff = (out_cpu.float() - golden.float()).abs().max().item()
    print(f"  shape={str(shape):20s} dtype={str(dtype):15s} "
          f"max_diff={max_diff:.6e}  {'PASS' if close else 'FAIL'}")
    return close


print("=" * 70)
print("FastGeluV2 torch-npu E2E Verification")
print("=" * 70)

all_pass = True
for shape, dtype, atol, rtol in [
    ((64,), torch.float32, 1e-5, 1e-4),
    ((8, 16), torch.float32, 1e-5, 1e-4),
    ((4, 8, 16), torch.float32, 1e-5, 1e-4),
    ((16,), torch.float16, 1e-3, 1e-3),
    ((8, 16), torch.float16, 1e-3, 1e-3),
    ((16,), torch.bfloat16, 1e-2, 5e-3),
    ((4, 8), torch.bfloat16, 1e-2, 5e-3),
]:
    if not test_fast_gelu_v2(shape, dtype, atol, rtol):
        all_pass = False

print("=" * 70)
print(f"Result: {'PASS' if all_pass else 'FAIL'}")
print("=" * 70)
