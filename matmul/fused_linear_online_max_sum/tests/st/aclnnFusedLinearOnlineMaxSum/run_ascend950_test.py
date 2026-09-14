#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import ctypes
import json
import os
import sys
import time
import numpy as np
import torch

CANN_HOME = os.environ.get("ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/cann-9.2.0")
LIB64 = os.path.join(CANN_HOME, "lib64")
OPAPI_PATH = os.path.join(os.environ.get("ASCEND_OPP_PATH", os.path.join(CANN_HOME, "opp")),
                          "vendors", "customize-nn", "op_api", "libopapi_nn.so")

ACL_FLOAT = 0
ACL_FLOAT16 = 1
ACL_INT32 = 3
ACL_UINT8 = 4
ACL_INT64 = 9
ACL_BF16 = 27
ACL_FORMAT_ND = 2
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2

SYNC_TIMEOUT_MS = int(os.environ.get("SYNC_TIMEOUT_MS", "10000"))
KERNEL_HANG_ERR = 507046
INVALID_HANDLE_ERR = 107017
RUNTIME_ERR = 361001
CONTEXT_NULL_ERR = 107002

DTYPE_SIZE = {ACL_FLOAT: 4, ACL_FLOAT16: 2, ACL_INT32: 4, ACL_UINT8: 1, ACL_INT64: 8, ACL_BF16: 2}
TORCH_FP_DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16}
TORCH_INT_DTYPE = {"int32": torch.int32, "int64": torch.int64}
ACL_FP_DTYPE = {"fp16": ACL_FLOAT16, "bf16": ACL_BF16}
ACL_INT_DTYPE = {"int32": ACL_INT32, "int64": ACL_INT64}
NP_INT_DTYPE = {"int32": np.int32, "int64": np.int64}

test_cases = [
    ("L0_001", 1, 1, 1, "fp16", "int32", 0, 0, True, True),
    ("L0_003", 128, 64, 256, "fp16", "int32", 0, 256, True, False),
    ("L0_004", 128, 64, 256, "bf16", "int64", 0, 256, False, False),
    ("L1_001", 256, 128, 512, "fp16", "int32", 0, 512, True, False),
    ("L1_003", 512, 256, 1024, "fp16", "int32", 0, 1024, True, False),
    ("L1_007", 512, 256, 1024, "bf16", "int64", 0, 0, True, False),
    ("B_001", 0, 4096, 19936, "fp16", "int32", 0, 19936, True, True),
    ("B_005", 127, 63, 255, "fp16", "int32", 0, 255, True, True),
    ("L2_001", 8192, 4096, 19936, "fp16", "int32", 0, 19936, True, False),
    ("L0_005", 128, 64, 256, "fp16", "int64", 0, 128, True, False),
]

# 支持从 gen json 加载泛化用例：python3 run_ascend950_test.py <gen200.json>
if len(sys.argv) > 1:
    if os.environ.get("ST_SKIP_BUILTIN") == "1":
        test_cases = []
    _gen = json.load(open(sys.argv[1]))
    for _c in _gen:
        _i = _c["inputs"]
        _bt, _h = _i[0]["shape"]
        _v = _i[1]["shape"][0]
        test_cases.append((f"GEN_{_c['id']:03d}", _bt, _h, _v, _i[0]["dtype"], _i[2]["dtype"],
                           _i[3]["range_values"], _i[4]["range_values"],
                           bool(_i[5]["range_values"]), _c["is_boundary"]))
    print(f"Loaded {len(_gen)} generalization cases from {sys.argv[1]}")

PRECISION = {
    "logits_max_local": (0.001, 0.001, False),
    "sum_exp_logits_local": (0.01, 0.01, False),
    "predicted_logits_local": (0.01, 0.01, False),
    "target_mask": (0.0, 0.0, False),
    "masked_target": (0.0, 0.0, False),
    "vocab_parallel_logits_out": (0.01, 0.01, True),
}

_libacl = None
_libnnopbase = None
_libopapi = None


def load_libraries():
    global _libacl, _libnnopbase, _libopapi
    lib64 = os.path.normpath(LIB64)
    opapi_path = os.path.normpath(OPAPI_PATH)
    nnopbase_path = os.path.join(lib64, "libnnopbase.so")
    libacl_path = os.path.join(lib64, "libascendcl.so")
    for path in (libacl_path, nnopbase_path, opapi_path):
        if not os.path.isfile(path):
            raise RuntimeError(f"required library not found: {path}")
    preload = ["libascendcl.so", "libplatform.so", "libregister.so", "libruntime.so"]
    for name in preload:
        path = os.path.join(lib64, name)
        if os.path.isfile(path):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    _libnnopbase = ctypes.CDLL(nnopbase_path, mode=ctypes.RTLD_GLOBAL)
    _libopapi = ctypes.CDLL(opapi_path, mode=ctypes.RTLD_GLOBAL)
    _libacl = ctypes.CDLL(libacl_path, mode=ctypes.RTLD_GLOBAL)


def setup_signatures():
    _libacl.aclInit.restype = ctypes.c_int32
    _libacl.aclInit.argtypes = [ctypes.c_char_p]
    _libacl.aclFinalize.restype = ctypes.c_int32
    _libacl.aclrtSetDevice.restype = ctypes.c_int32
    _libacl.aclrtSetDevice.argtypes = [ctypes.c_int32]
    _libacl.aclrtResetDevice.restype = ctypes.c_int32
    _libacl.aclrtResetDevice.argtypes = [ctypes.c_int32]
    _libacl.aclrtResetDeviceForce.restype = ctypes.c_int32
    _libacl.aclrtResetDeviceForce.argtypes = [ctypes.c_int32]
    _libacl.aclrtCreateStream.restype = ctypes.c_int32
    _libacl.aclrtCreateStream.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    _libacl.aclrtDestroyStream.restype = ctypes.c_int32
    _libacl.aclrtDestroyStream.argtypes = [ctypes.c_void_p]
    _libacl.aclrtSynchronizeStreamWithTimeout.restype = ctypes.c_int32
    _libacl.aclrtSynchronizeStreamWithTimeout.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    _libacl.aclrtMalloc.restype = ctypes.c_int32
    _libacl.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int32]
    _libacl.aclrtFree.restype = ctypes.c_int32
    _libacl.aclrtFree.argtypes = [ctypes.c_void_p]
    _libacl.aclrtMemcpy.restype = ctypes.c_int32
    _libacl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32]

    _libnnopbase.aclCreateTensor.restype = ctypes.c_void_p
    _libnnopbase.aclCreateTensor.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_void_p,
    ]
    _libnnopbase.aclDestroyTensor.restype = ctypes.c_int32
    _libnnopbase.aclDestroyTensor.argtypes = [ctypes.c_void_p]

    _libopapi.aclnnFusedLinearOnlineMaxSumGetWorkspaceSize.restype = ctypes.c_int32
    _libopapi.aclnnFusedLinearOnlineMaxSumGetWorkspaceSize.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p),
    ]
    _libopapi.aclnnFusedLinearOnlineMaxSum.restype = ctypes.c_int32
    _libopapi.aclnnFusedLinearOnlineMaxSum.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p,
    ]


def reset_device():
    _libacl.aclrtResetDeviceForce(0)
    time.sleep(3)
    _libacl.aclrtSetDevice(0)


def make_strides(shape):
    n = len(shape)
    if n == 0:
        return []
    strides = [1] * n
    for i in range(n - 2, -1, -1):
        strides[i] = shape[i + 1] * strides[i + 1]
    return strides


def shape_size(shape):
    s = 1
    for d in shape:
        s *= d
    return s


def to_numpy_bytes(tensor):
    t = tensor.contiguous().cpu()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy()
    return t.numpy()


def create_acl_tensor(shape, acl_dtype, host_data=None):
    numel = shape_size(shape)
    elem_size = DTYPE_SIZE[acl_dtype]
    byte_size = numel * elem_size
    alloc_size = max(byte_size, 32)
    dev_ptr = ctypes.c_void_p(0)
    ret = _libacl.aclrtMalloc(ctypes.byref(dev_ptr), alloc_size, ACL_MEM_MALLOC_HUGE_FIRST)
    if ret != 0:
        raise RuntimeError(f"aclrtMalloc failed: ret={ret}, size={alloc_size}")
    if host_data is not None and byte_size > 0:
        host_ptr = host_data.ctypes.data_as(ctypes.c_void_p)
        ret = _libacl.aclrtMemcpy(dev_ptr, byte_size, host_ptr, byte_size, ACL_MEMCPY_HOST_TO_DEVICE)
        if ret != 0:
            raise RuntimeError(f"aclrtMemcpy H2D failed: ret={ret}")
    strides = make_strides(shape)
    dims_arr = (ctypes.c_int64 * len(shape))(*shape) if len(shape) > 0 else (ctypes.c_int64 * 0)()
    strides_arr = (ctypes.c_int64 * len(strides))(*strides) if len(strides) > 0 else (ctypes.c_int64 * 0)()
    tensor_handle = _libnnopbase.aclCreateTensor(
        dims_arr, len(shape), acl_dtype, strides_arr, 0, ACL_FORMAT_ND,
        dims_arr, len(shape), dev_ptr,
    )
    if not tensor_handle:
        raise RuntimeError("aclCreateTensor returned null")
    return tensor_handle, dev_ptr, byte_size


def copy_d2h(dev_ptr, byte_size, np_dtype):
    if byte_size == 0:
        return np.array([], dtype=np_dtype)
    buf = (ctypes.c_uint8 * byte_size)()
    ret = _libacl.aclrtMemcpy(buf, byte_size, dev_ptr, byte_size, ACL_MEMCPY_DEVICE_TO_HOST)
    if ret != 0:
        raise RuntimeError(f"aclrtMemcpy D2H failed: ret={ret}")
    return np.frombuffer(buf, dtype=np_dtype).copy()


def bf16_to_float32(int16_arr):
    if int16_arr.size == 0:
        return np.array([], dtype=np.float32)
    t = torch.from_numpy(int16_arr.astype(np.int16)).view(torch.bfloat16)
    return t.to(torch.float32).numpy()


def compute_golden(input_t, weight_t, target_t, vocab_start, vocab_end, flag, torch_fp_dtype):
    vpl = torch.matmul(input_t.to(torch.float32), weight_t.t().to(torch.float32))
    logits_max_local = torch.max(vpl, dim=-1)[0]
    logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)
    target_mask = (target_t < vocab_start) | (target_t >= vocab_end)
    masked_target = target_t.clone() - vocab_start
    masked_target[target_mask] = 0
    bt = target_t.shape[0]
    pad_num = (bt + 7) // 8 * 8 - bt
    if pad_num > 0:
        target_pad = torch.nn.functional.pad(target_t, (0, pad_num), "constant", 0)
        target_mask_pad = (target_pad < vocab_start) | (target_pad >= vocab_end)
    else:
        target_mask_pad = target_mask.clone()
    tm_uint8 = target_mask_pad.to(torch.uint8).cpu().numpy().reshape([-1, 8])
    tm_flip = np.flip(tm_uint8, axis=1)
    target_mask_out = np.packbits(tm_flip, axis=1).reshape(-1)
    partition_vocab_size = vpl.size()[-1]
    logits_2d = logits_sub.view(-1, partition_vocab_size)
    masked_target_1d = masked_target.view(-1)
    arange_1d = torch.arange(start=0, end=logits_2d.size()[0])
    predicted_logits_1d = logits_2d[arange_1d, masked_target_1d]
    predicted_logits_1d = predicted_logits_1d.clone().contiguous()
    predicted_logits = predicted_logits_1d.view_as(target_t)
    predicted_logits[target_mask] = 0.0
    logits_exp = torch.exp(logits_sub)
    sum_exp_logits = torch.sum(logits_exp, dim=-1)
    results = {
        "logits_max_local": logits_max_local.numpy().astype(np.float32),
        "sum_exp_logits_local": sum_exp_logits.numpy().astype(np.float32),
        "predicted_logits_local": predicted_logits.numpy().astype(np.float32),
        "target_mask": target_mask_out.astype(np.uint8),
        "masked_target": masked_target.numpy(),
    }
    if flag:
        results["vocab_parallel_logits_out"] = vpl.to(torch_fp_dtype)
    return results


def check_precision(npu_out, golden, atol, rtol, allclose=False):
    if npu_out.size == 0 and golden.size == 0:
        return True, 0.0, 0.0
    if npu_out.size != golden.size:
        return False, float("inf"), float("inf")
    npu_f = npu_out.astype(np.float64).ravel()
    golden_f = golden.astype(np.float64).ravel()
    abs_diff = np.abs(npu_f - golden_f)
    rel_diff = abs_diff / (np.abs(golden_f) + 1e-8)
    max_abs = float(np.max(abs_diff))
    max_rel = float(np.max(rel_diff))
    if allclose:
        passed = bool(np.all(abs_diff <= atol + rtol * np.abs(golden_f)))
    else:
        passed = max_abs <= atol and max_rel <= rtol
    return passed, max_abs, max_rel


def run_case(case):
    name, bt, h, v, fp_str, int_str, vs, ve, flag, is_boundary = case
    torch.manual_seed(42)
    np.random.seed(42)
    torch_fp = TORCH_FP_DTYPE[fp_str]
    torch_int = TORCH_INT_DTYPE[int_str]
    acl_fp = ACL_FP_DTYPE[fp_str]
    acl_int = ACL_INT_DTYPE[int_str]
    np_int = NP_INT_DTYPE[int_str]

    if bt == 0:
        input_t = torch.zeros(0, h, dtype=torch_fp)
    else:
        input_t = torch.randn(bt, h, dtype=torch.float32).to(torch_fp)
    weight_t = torch.randn(v, h, dtype=torch.float32).to(torch_fp)
    if v == 0 or bt == 0:
        target_t = torch.zeros(bt, dtype=torch_int)
    else:
        target_t = torch.randint(0, v, (bt,), dtype=torch_int)

    golden = compute_golden(input_t, weight_t, target_t, vs, ve, flag, torch_fp)

    input_bytes = to_numpy_bytes(input_t)
    weight_bytes = to_numpy_bytes(weight_t)
    target_bytes = target_t.numpy()

    input_shape = [bt, h]
    weight_shape = [v, h]
    target_shape = [bt]
    lmax_shape = [bt]
    sexp_shape = [bt]
    plog_shape = [bt]
    tmask_shape = [(bt + 7) // 8]
    mtgt_shape = [bt]
    vpl_shape = [bt, v]

    allocated = []
    workspace_ptr = ctypes.c_void_p(0)
    executor = ctypes.c_void_p(0)
    stream = ctypes.c_void_p(0)
    device_hung = False

    try:
        ret = _libacl.aclrtCreateStream(ctypes.byref(stream))
        if ret != 0:
            return name, False, f"CreateStream failed ret={ret}", {}

        in_t, in_d, _ = create_acl_tensor(input_shape, acl_fp, input_bytes)
        allocated.append(("input", in_t, in_d))
        wt_t, wt_d, _ = create_acl_tensor(weight_shape, acl_fp, weight_bytes)
        allocated.append(("weight", wt_t, wt_d))
        tg_t, tg_d, _ = create_acl_tensor(target_shape, acl_int, target_bytes)
        allocated.append(("target", tg_t, tg_d))

        lm_t, lm_d, lm_b = create_acl_tensor(lmax_shape, ACL_FLOAT)
        allocated.append(("lmax", lm_t, lm_d))
        se_t, se_d, se_b = create_acl_tensor(sexp_shape, ACL_FLOAT)
        allocated.append(("sexp", se_t, se_d))
        pl_t, pl_d, pl_b = create_acl_tensor(plog_shape, ACL_FLOAT)
        allocated.append(("plog", pl_t, pl_d))
        tm_t, tm_d, tm_b = create_acl_tensor(tmask_shape, ACL_UINT8)
        allocated.append(("tmask", tm_t, tm_d))
        mt_t, mt_d, mt_b = create_acl_tensor(mtgt_shape, acl_int)
        allocated.append(("mtgt", mt_t, mt_d))

        vpl_t = None
        vpl_d = None
        vpl_b = 0
        if flag:
            vpl_t, vpl_d, vpl_b = create_acl_tensor(vpl_shape, acl_fp)
            allocated.append(("vpl", vpl_t, vpl_d))

        vpl_arg = vpl_t if flag else ctypes.c_void_p(0)

        ws_size = ctypes.c_uint64(0)
        ret = _libopapi.aclnnFusedLinearOnlineMaxSumGetWorkspaceSize(
            in_t, wt_t, tg_t, ctypes.c_int64(vs), ctypes.c_int64(ve),
            lm_t, se_t, pl_t, tm_t, mt_t, vpl_arg,
            ctypes.byref(ws_size), ctypes.byref(executor),
        )
        if ret != 0:
            return name, False, f"GetWorkspaceSize failed ret={ret}", {}

        if ws_size.value > 0:
            ret = _libacl.aclrtMalloc(ctypes.byref(workspace_ptr), ws_size.value, ACL_MEM_MALLOC_HUGE_FIRST)
            if ret != 0:
                return name, False, f"workspace malloc failed ret={ret}", {}

        ret = _libopapi.aclnnFusedLinearOnlineMaxSum(workspace_ptr, ws_size.value, executor, stream)
        if ret != 0:
            return name, False, f"aclnnFusedLinearOnlineMaxSum failed ret={ret}", {}

        ret = _libacl.aclrtSynchronizeStreamWithTimeout(stream, SYNC_TIMEOUT_MS)
        if ret != 0:
            device_hung = True
            if ret == KERNEL_HANG_ERR:
                return name, False, f"KERNEL HANG (timeout {SYNC_TIMEOUT_MS}ms, err={ret})", {}
            return name, False, f"SynchronizeStream failed ret={ret}", {}

        lm_out = copy_d2h(lm_d, lm_b, np.float32)
        se_out = copy_d2h(se_d, se_b, np.float32)
        pl_out = copy_d2h(pl_d, pl_b, np.float32)
        tm_out = copy_d2h(tm_d, tm_b, np.uint8)
        mt_out = copy_d2h(mt_d, mt_b, np_int)

        checks = {}
        checks["logits_max_local"] = check_precision(lm_out, golden["logits_max_local"], *PRECISION["logits_max_local"])
        checks["sum_exp_logits_local"] = check_precision(se_out, golden["sum_exp_logits_local"], *PRECISION["sum_exp_logits_local"])
        checks["predicted_logits_local"] = check_precision(pl_out, golden["predicted_logits_local"], *PRECISION["predicted_logits_local"])
        checks["target_mask"] = check_precision(tm_out, golden["target_mask"], *PRECISION["target_mask"])
        checks["masked_target"] = check_precision(mt_out, golden["masked_target"], *PRECISION["masked_target"])

        if flag:
            if fp_str == "fp16":
                vpl_out = copy_d2h(vpl_d, vpl_b, np.float16).astype(np.float32)
            else:
                vpl_int16 = copy_d2h(vpl_d, vpl_b, np.int16)
                vpl_out = bf16_to_float32(vpl_int16)
            golden_vpl = golden["vocab_parallel_logits_out"].to(torch.float32).numpy()
            checks["vocab_parallel_logits_out"] = check_precision(vpl_out, golden_vpl, *PRECISION["vocab_parallel_logits_out"])

        all_pass = all(c[0] for c in checks.values())
        _dump_dir = os.environ.get("ST_DUMP_DIR")
        if _dump_dir:
            os.makedirs(_dump_dir, exist_ok=True)
            np.save(f"{_dump_dir}/{name}_target.npy", target_t.numpy())
            np.save(f"{_dump_dir}/{name}_npu_mask.npy", tm_out)
            np.save(f"{_dump_dir}/{name}_golden_mask.npy", golden["target_mask"])
            np.save(f"{_dump_dir}/{name}_npu_mtarget.npy", mt_out)
            np.save(f"{_dump_dir}/{name}_golden_mtarget.npy", golden["masked_target"].numpy() if hasattr(golden["masked_target"], "numpy") else np.asarray(golden["masked_target"]))
            np.save(f"{_dump_dir}/{name}_meta.npy", np.array([vs, ve, v], dtype=np.int64))
        detail = {}
        for k, (p, ma, mr) in checks.items():
            detail[k] = (p, ma, mr)
        return name, all_pass, "", detail

    finally:
        if device_hung:
            reset_device()
        else:
            if stream.value:
                try:
                    _libacl.aclrtDestroyStream(stream)
                except Exception:
                    pass
            for _, t_handle, d_ptr in allocated:
                if t_handle:
                    _libnnopbase.aclDestroyTensor(t_handle)
                if d_ptr:
                    _libacl.aclrtFree(d_ptr)
            if workspace_ptr.value:
                _libacl.aclrtFree(workspace_ptr)


def main():
    print("=" * 90)
    print("FusedLinearOnlineMaxSum ascend950 ACL Test")
    print("=" * 90)
    print(f"CANN_HOME: {CANN_HOME}")
    print(f"OPAPI:     {OPAPI_PATH}")
    print(f"Sync timeout: {SYNC_TIMEOUT_MS}ms ({SYNC_TIMEOUT_MS // 1000}s)")
    print()

    load_libraries()
    setup_signatures()

    ret = _libacl.aclInit(None)
    if ret != 0:
        print(f"FATAL: aclInit failed ret={ret}")
        sys.exit(1)
    ret = _libacl.aclrtSetDevice(0)
    if ret != 0:
        print(f"FATAL: aclrtSetDevice failed ret={ret}")
        sys.exit(1)
    print("ACL environment initialized (device=0)")
    print()

    header = f"{'STATUS':<8} {'CASE':<10} {'BT':>6} {'H':>6} {'V':>6} {'DTYPE':<12} {'VS':>5} {'VE':>5} {'FLAG':<5} {'MAX_ABS':>12} {'MAX_REL':>12}"
    print(header)
    print("-" * len(header))

    passed_count = 0
    failed_cases = []
    for case in test_cases:
        name, bt, h, v, fp_str, int_str, vs, ve, flag, _ = case
        dtype_str = f"{fp_str}/{int_str}"
        t0 = time.time()
        try:
            cname, ok, err, detail = run_case(case)
        except Exception as e:
            cname, ok, err, detail = name, False, str(e), {}
            reset_device()
        elapsed = time.time() - t0

        if ok:
            passed_count += 1
            status = "PASS"
        else:
            failed_cases.append(name)
            status = "FAIL"

        max_abs_all = 0.0
        max_rel_all = 0.0
        for k, (p, ma, mr) in detail.items():
            if ma > max_abs_all:
                max_abs_all = ma
            if mr > max_rel_all:
                max_rel_all = mr

        if not detail:
            max_abs_str = "N/A"
            max_rel_str = "N/A"
        else:
            max_abs_str = f"{max_abs_all:.6e}"
            max_rel_str = f"{max_rel_all:.6e}"

        print(f"{status:<8} {name:<10} {bt:>6} {h:>6} {v:>6} {dtype_str:<12} {vs:>5} {ve:>5} {str(flag):<5} {max_abs_str:>12} {max_rel_str:>12}")

        if not ok:
            if err:
                print(f"         ERROR: {err}")
            for k, (p, ma, mr) in detail.items():
                at, rt, ac = PRECISION.get(k, (0, 0, False))
                mode = "allclose" if ac else "max"
                tag = "OK" if p else "FAIL"
                print(f"         [{tag}] {k:<30} max_abs={ma:.6e} max_rel={mr:.6e} ({mode}: atol={at} rtol={rt})")
        print(f"         elapsed: {elapsed:.2f}s")

    print()
    print("=" * 90)
    total = len(test_cases)
    print(f"Summary: {passed_count}/{total} passed, {total - passed_count}/{total} failed")
    if failed_cases:
        print(f"Failed: {', '.join(failed_cases)}")
    print("=" * 90)

    _libacl.aclrtResetDevice(0)
    _libacl.aclFinalize()

    sys.exit(0 if passed_count == total else 1)


if __name__ == "__main__":
    main()
