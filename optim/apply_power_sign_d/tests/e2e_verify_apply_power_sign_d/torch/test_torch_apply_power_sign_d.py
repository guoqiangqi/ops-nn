#!/usr/bin/env python3
"""
Torch 通路验证 - ApplyPowerSignD 算子

通过 aclnn 自定义算子 API (libcust_opapi.so) 在 NPU 上执行,
与 CPU golden 比对精度。

ApplyPowerSignD 没有预注册的 torch_npu API，使用 ctypes 直接调用
aclnnApplyPowerSignD 两阶段接口。
"""

import torch
import torch_npu
import sys
import os
import ctypes
import traceback

from golden import compute_golden, test_golden_correctness
from compare import compare_results


def load_libs():
    ascend_path = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.0.0")
    libacl = ctypes.CDLL(os.path.join(ascend_path, "lib64", "libascendcl.so"))
    libnn = ctypes.CDLL(os.path.join(ascend_path, "lib64", "libnnopbase.so"))
    lib_path = os.path.join(ascend_path, "opp/vendors/custom_nn/op_api/lib/libcust_opapi.so")
    if not os.path.exists(lib_path):
        lib_path = os.path.join(ascend_path, "vendors/custom_nn/op_api/lib/libcust_opapi.so")
    lib_custom = ctypes.CDLL(lib_path)
    return libacl, libnn, lib_custom


def torch_tensor_to_acl_tensor(libnn, t):
    """Convert a torch NPU tensor to an aclTensor* via aclCreateTensor."""
    shape = list(t.shape)
    ndim = len(shape)
    strides = list(t.stride())
    offset = t.storage_offset()

    dtype_map = {
        torch.float32: 0,   # ACL_FLOAT
        torch.float16: 1,   # ACL_FLOAT16
        torch.bfloat16: 27, # ACL_BF16
    }
    acl_dtype = dtype_map[t.dtype]
    acl_format = 2  # ACL_FORMAT_ND

    c_shape = (ctypes.c_int64 * ndim)(*shape)
    c_strides = (ctypes.c_int64 * ndim)(*strides)
    c_storage_shape = (ctypes.c_int64 * ndim)(*shape)

    fn = libnn.aclCreateTensor
    fn.restype = ctypes.c_void_p
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_int64),  # shape
        ctypes.c_uint64,                 # ndim
        ctypes.c_int,                    # dtype
        ctypes.POINTER(ctypes.c_int64),  # strides
        ctypes.c_int64,                  # offset
        ctypes.c_int,                    # format
        ctypes.POINTER(ctypes.c_int64),  # storage shape
        ctypes.c_uint64,                 # storage ndim
        ctypes.c_void_p,                 # data ptr
    ]

    data_ptr = t.data_ptr()
    acl_tensor = fn(c_shape, ndim, acl_dtype, c_strides, offset,
                    acl_format, c_storage_shape, ndim,
                    ctypes.c_void_p(data_ptr))
    return acl_tensor


def call_aclnn_apply_power_sign_d(lib_custom, libnn,
                                  var, m, lr, logbase, sign_decay, beta, grad,
                                  var_out, m_out, stream_ptr):
    """Call aclnnApplyPowerSignD via ctypes."""
    t_var = torch_tensor_to_acl_tensor(libnn, var)
    t_m = torch_tensor_to_acl_tensor(libnn, m)
    t_lr = torch_tensor_to_acl_tensor(libnn, lr)
    t_logbase = torch_tensor_to_acl_tensor(libnn, logbase)
    t_sign_decay = torch_tensor_to_acl_tensor(libnn, sign_decay)
    t_beta = torch_tensor_to_acl_tensor(libnn, beta)
    t_grad = torch_tensor_to_acl_tensor(libnn, grad)
    t_var_out = torch_tensor_to_acl_tensor(libnn, var_out)
    t_m_out = torch_tensor_to_acl_tensor(libnn, m_out)

    workspace_size = ctypes.c_uint64(0)
    executor = ctypes.c_void_p(0)

    fn_ws = lib_custom.aclnnApplyPowerSignDGetWorkspaceSize
    fn_ws.restype = ctypes.c_int
    fn_ws.argtypes = [
        ctypes.c_void_p,  # var
        ctypes.c_void_p,  # m
        ctypes.c_void_p,  # lr
        ctypes.c_void_p,  # logbase
        ctypes.c_void_p,  # signDecay
        ctypes.c_void_p,  # beta
        ctypes.c_void_p,  # grad
        ctypes.c_bool,    # useLocking
        ctypes.c_void_p,  # varOutOut
        ctypes.c_void_p,  # mOutOut
        ctypes.POINTER(ctypes.c_uint64),  # workspaceSize
        ctypes.POINTER(ctypes.c_void_p),  # executor
    ]

    ret = fn_ws(t_var, t_m, t_lr, t_logbase, t_sign_decay, t_beta, t_grad,
                False, t_var_out, t_m_out,
                ctypes.byref(workspace_size), ctypes.byref(executor))
    if ret != 0:
        raise RuntimeError(f"aclnnApplyPowerSignDGetWorkspaceSize failed, ret={ret}")

    ws_size = workspace_size.value
    workspace = ctypes.c_void_p(0)
    if ws_size > 0:
        libacl = ctypes.CDLL(
            os.path.join(os.environ.get("ASCEND_HOME_PATH", ""), "lib64", "libascendcl.so"))
        libacl.aclrtMalloc.restype = ctypes.c_int
        libacl.aclrtMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64, ctypes.c_int]
        libacl.aclrtMalloc(ctypes.byref(workspace), ws_size, 0)

    fn_exec = lib_custom.aclnnApplyPowerSignD
    fn_exec.restype = ctypes.c_int
    fn_exec.argtypes = [
        ctypes.c_void_p,  # workspace
        ctypes.c_uint64,  # workspaceSize
        ctypes.c_void_p,  # executor
        ctypes.c_void_p,  # stream
    ]

    ret = fn_exec(workspace, ws_size, executor, ctypes.c_void_p(stream_ptr))
    if ret != 0:
        raise RuntimeError(f"aclnnApplyPowerSignD failed, ret={ret}")


def get_test_cases():
    return [
        {
            "name": "FP32 随机泛化 (8x16)",
            "shape": (8, 16),
            "dtype": torch.float32,
        },
    ]


def run_test(tc, lib_custom, libnn):
    """执行单条测试"""
    print(f"\n测试: {tc['name']}")
    print(f"  Shape: {tc['shape']}, Dtype: {tc['dtype']}")

    if not torch.npu.is_available():
        print("  [SKIP] NPU 不可用")
        return None

    try:
        shape = tc['shape']
        dtype = tc['dtype']

        var = torch.randn(shape, dtype=dtype, device="npu")
        m = torch.randn(shape, dtype=dtype, device="npu")
        grad = torch.randn(shape, dtype=dtype, device="npu")
        lr = torch.tensor([0.01], dtype=dtype, device="npu")
        logbase = torch.tensor([1.0], dtype=dtype, device="npu")
        sign_decay = torch.tensor([0.1], dtype=dtype, device="npu")
        beta = torch.tensor([0.9], dtype=dtype, device="npu")

        var_cpu = var.cpu().clone()
        m_cpu = m.cpu().clone()
        grad_cpu = grad.cpu().clone()
        lr_cpu = lr.cpu().clone()
        logbase_cpu = logbase.cpu().clone()
        sign_decay_cpu = sign_decay.cpu().clone()
        beta_cpu = beta.cpu().clone()

        var_out = var.clone()
        m_out = m.clone()

        stream_ptr = torch_npu._C._npu_getCurrentRawStream(0)

        call_aclnn_apply_power_sign_d(
            lib_custom, libnn,
            var, m, lr, logbase, sign_decay, beta, grad,
            var_out, m_out, stream_ptr)

        torch.npu.synchronize()

        result_var_cpu = var_out.cpu()
        result_m_cpu = m_out.cpu()

        golden_var, golden_m = compute_golden(
            var_cpu, m_cpu, grad_cpu, lr_cpu, logbase_cpu, sign_decay_cpu, beta_cpu)

        passed_var = compare_results(golden_var, result_var_cpu)
        print(f"  var_out 精度: {'PASS' if passed_var else 'FAIL'}")

        passed_m = compare_results(golden_m, result_m_cpu)
        print(f"  m_out 精度: {'PASS' if passed_m else 'FAIL'}")

        passed = passed_var and passed_m
        print(f"  结果: {'PASS' if passed else 'FAIL'}")
        return passed

    except Exception as e:
        print(f"  执行异常: {e}")
        traceback.print_exc()
        return False


def main():
    print("======================================")
    print("Torch 通路验证 - ApplyPowerSignD")
    print("======================================")
    print("")

    print("Golden 正确性自测:")
    golden_passed = test_golden_correctness()
    print(f"\nGolden 自测: {'PASS' if golden_passed else 'FAIL'}")

    if not golden_passed:
        print("错误: Golden 函数自测失败，终止验证")
        return 1

    if not torch.npu.is_available():
        print("\n错误: NPU 设备不可用")
        return 1
    print(f"\nNPU 设备: {torch.npu.get_device_name(0)}")

    _, libnn, lib_custom = load_libs()

    test_cases = get_test_cases()

    passed_count = 0
    failed_count = 0
    skipped_count = 0

    for tc in test_cases:
        result = run_test(tc, lib_custom, libnn)
        if result is None:
            skipped_count += 1
        elif result:
            passed_count += 1
        else:
            failed_count += 1

    print(f"\n======================================")
    print(f"Torch 通路测试汇总:")
    print(f"  通过: {passed_count}")
    print(f"  失败: {failed_count}")
    print(f"  跳过: {skipped_count}")
    print(f"======================================")

    if failed_count > 0:
        print(f"\nTorch 通路: FAIL")
        return 1
    else:
        print(f"\nTorch 通路: PASS")
        return 0


if __name__ == "__main__":
    sys.exit(main())
