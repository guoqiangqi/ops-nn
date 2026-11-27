#!/usr/bin/env python3
"""DynamicBlockMxQuant 真机 ST：ctypes 调用 aclnn + golden 比对。"""
import ctypes as C
import os, sys, math
import numpy as np

CAN = "/home/p00940163/Ascend-NvFp4/cann-9.3.0"
sys.path.insert(0, "/home/p00940163/2612DynamicBlockMxQuant/ops-nn/quant/dynamic_block_mx_quant/tests/assets")
import golden  # noqa

ACL = C.CDLL(os.path.join(CAN, "aarch64-linux/lib64/libascendcl.so"), mode=C.RTLD_GLOBAL)
NNOP = C.CDLL(os.path.join(CAN, "aarch64-linux/lib64/libnnopbase.so"), mode=C.RTLD_GLOBAL)
OP = C.CDLL(os.path.join(CAN, "opp/vendors/custom_nn/op_api/lib/libcust_opapi.so"), mode=C.RTLD_GLOBAL)

ACL_FLOAT16, ACL_FLOAT32, ACL_BF16 = 1, 0, 27
ACL_FLOAT8_E5M2, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0 = 35, 36, 37
ACL_FLOAT4_E2M1, ACL_FLOAT4_E1M2 = 40, 41
ACL_FORMAT_ND = 2
ACL_MEMCPY_HOST_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST = 1, 2
ACL_MEM_MALLOC_HUGE_FIRST = 0

def check(ret, msg):
    if ret != 0:
        raise RuntimeError(f"{msg} failed ret={ret}")

class Device:
    def __init__(self, dev_id):
        check(ACL.aclInit(None), "aclInit")
        check(ACL.aclrtSetDevice(dev_id), "aclrtSetDevice")
        self.stream = C.c_void_p()
        check(ACL.aclrtCreateStream(C.byref(self.stream)), "aclrtCreateStream")

    def malloc(self, nbytes):
        ptr = C.c_void_p()
        check(ACL.aclrtMalloc(C.byref(ptr), C.c_size_t(max(int(nbytes), 512)), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")
        return ptr

    def free(self, ptr):
        ACL.aclrtFree(ptr)

    def h2d(self, ptr, arr):
        raw = arr.tobytes() if isinstance(arr, np.ndarray) else bytes(arr)
        if len(raw) == 0:
            return
        buf = (C.c_char * len(raw)).from_buffer_copy(raw)
        check(ACL.aclrtMemcpy(ptr, C.c_size_t(len(raw)), buf, C.c_size_t(len(raw)), ACL_MEMCPY_HOST_TO_DEVICE), "h2d")

    def d2h(self, ptr, nbytes):
        buf = (C.c_char * nbytes)()
        check(ACL.aclrtMemcpy(buf, C.c_size_t(nbytes), ptr, C.c_size_t(nbytes), ACL_MEMCPY_DEVICE_TO_HOST), "d2h")
        return bytes(buf)

    def sync(self):
        check(ACL.aclrtSynchronizeStream(self.stream), "sync")


NNOP.aclCreateTensor.restype = C.c_void_p
NNOP.aclCreateTensor.argtypes = [C.POINTER(C.c_int64), C.c_uint64, C.c_int, C.POINTER(C.c_int64), C.c_int64,
                                 C.c_int, C.POINTER(C.c_int64), C.c_uint64, C.c_void_p]
NNOP.aclDestroyTensor.argtypes = [C.c_void_p]
NNOP.aclDestroyTensor.restype = C.c_int


def create_tensor(dims, acl_dtype, dev_ptr):
    n = len(dims)
    dims_arr = (C.c_int64 * n)(*dims)
    strides = (C.c_int64 * n)(*[int(np.prod(dims[i + 1:], dtype=np.int64)) if i + 1 < n else 1 for i in range(n)])
    t = NNOP.aclCreateTensor(dims_arr, C.c_uint64(n), acl_dtype, strides, 0, ACL_FORMAT_ND, dims_arr,
                             C.c_uint64(n), dev_ptr)
    if not t:
        raise RuntimeError("aclCreateTensor returned null")
    return t, dims_arr, strides


def bound(name, argtypes):
    f = getattr(OP, name)
    f.argtypes = argtypes
    f.restype = C.c_int
    return f

gw = bound("aclnnDynamicBlockMxQuantGetWorkspaceSize",
           [C.c_void_p, C.c_char_p, C.c_int64, C.c_int64, C.c_double] + [C.c_void_p]*3 + [C.POINTER(C.c_uint64), C.POINTER(C.c_void_p)])
run = bound("aclnnDynamicBlockMxQuant", [C.c_void_p, C.c_uint64, C.c_void_p, C.c_void_p])


def np_dtype_of(name):
    if name == "float16":
        return np.float16
    if name == "float32":
        return np.float32
    if name == "bfloat16":
        from ml_dtypes import bfloat16
        return bfloat16
    raise ValueError(name)


def run_case(dev, name, x_dtype, dst_type, alg, dtmax, shape, x_range, check_y_inf_nan=False):
    x_np = np.random.default_rng(2026).uniform(x_range[0], x_range[1], size=shape).astype(np_dtype_of(x_dtype))
    y_exp, s1_exp, s2_exp = golden.dynamic_block_mx_quant_golden(
        x_np, round_mode="rint", dst_type=dst_type, scale_alg=alg, dst_type_max=dtmax)
    y_exp = np.nan_to_num(np.asarray(y_exp), nan=0.0)
    s1_bytes = np.asarray(s1_exp).view(np.uint8).ravel()
    s2_bytes = np.asarray(s2_exp).view(np.uint8).ravel()

    x_bytes = x_np.tobytes()
    x_ptr = dev.malloc(len(x_bytes)); dev.h2d(x_ptr, x_np)
    n_elem = int(np.prod(shape))
    # y: 按 1 字节/元素 申请（fp4 实际只写前 n/2 字节）
    y_bytes = n_elem
    y_ptr = dev.malloc(y_bytes)
    s1_ptr = dev.malloc(len(s1_bytes)); dev.h2d(s1_ptr, bytes(len(s1_bytes)))
    s2_ptr = dev.malloc(len(s2_bytes)); dev.h2d(s2_ptr, bytes(len(s2_bytes)))

    acl_x = ACL_FLOAT16 if x_dtype == "float16" else (ACL_FLOAT32 if x_dtype == "float32" else ACL_BF16)
    y_acl = {40: ACL_FLOAT4_E2M1, 41: ACL_FLOAT4_E1M2, 35: ACL_FLOAT8_E5M2, 36: ACL_FLOAT8_E4M3FN}[dst_type]
    shapes = [list(shape), list(np.asarray(s1_exp).shape), list(np.asarray(s2_exp).shape)]
    tx, dx, sx = create_tensor(shapes[0], acl_x, x_ptr)
    ty, dy, sy = create_tensor(shapes[0], y_acl, y_ptr)
    t1, d1, st1 = create_tensor(shapes[1], ACL_FLOAT8_E8M0, s1_ptr)
    t2, d2, st2 = create_tensor(shapes[2], ACL_FLOAT8_E8M0, s2_ptr)

    ws = C.c_uint64(0)
    ex = C.c_void_p()
    ret = gw(tx, b"rint", dst_type, alg, float(dtmax), ty, t1, t2, C.byref(ws), C.byref(ex))
    if ret != 0:
        return name, False, f"GetWorkspaceSize ret={ret}"
    ws_ptr = dev.malloc(ws.value) if ws.value > 0 else C.c_void_p()
    ret = run(ws_ptr, ws.value, ex, dev.stream)
    if ret != 0:
        return name, False, f"aclnn run ret={ret}"
    dev.sync()

    y_got = dev.d2h(y_ptr, y_bytes)
    s1_got = dev.d2h(s1_ptr, len(s1_bytes))
    s2_got = dev.d2h(s2_ptr, len(s2_bytes))

    # fp4：golden 是 1 byte/elem，设备侧是 2 个元素/byte（低 nibble 在前）
    y_np = np.asarray(y_exp)
    if y_acl in (ACL_FLOAT4_E2M1, ACL_FLOAT4_E1M2):
        codes = (y_np.view(np.uint8).ravel() & 0x0F).astype(np.uint16)
        codes = codes.reshape(-1, 2)
        y_raw = ((codes[:, 1] << 4) | codes[:, 0]).astype(np.uint8)
    else:
        y_raw = y_np.view(np.uint8).ravel()
    y_cmp = min(len(y_raw), y_bytes)
    y_diff = int(np.count_nonzero(np.frombuffer(y_got[:y_cmp], dtype=np.uint8) != y_raw[:y_cmp]))
    s1_diff = int(np.count_nonzero(np.frombuffer(s1_got, dtype=np.uint8) != s1_bytes))
    s2_diff = int(np.count_nonzero(np.frombuffer(s2_got, dtype=np.uint8) != s2_bytes))
    good = (y_diff == 0 and s1_diff == 0 and s2_diff == 0)
    info = f"y_diff={y_diff}/{y_cmp} s1_diff={s1_diff}/{len(s1_bytes)} s2_diff={s2_diff}/{len(s2_bytes)}"
    if not good:
        idx = np.nonzero(np.frombuffer(s1_got, dtype=np.uint8) != s1_bytes)[0][:5]
        info += f" s1_first_bad_idx={idx.tolist()} got={[int(s1_got[i]) for i in idx]} exp={[int(s1_bytes[i]) for i in idx]}"
    for t in (tx, ty, t1, t2):
        NNOP.aclDestroyTensor(t)
    for p in (x_ptr, y_ptr, s1_ptr, s2_ptr):
        dev.free(p)
    return name, good, info


CASES = [
    ("fp16_e5m2_alg0", "float16", 35, 0, 0.0, (128, 256), (-1000.0, 1000.0)),
    ("bf16_e4m3_alg1", "bfloat16", 36, 1, 0.0, (128, 256), (-100.0, 100.0)),
    ("fp32_e5m2_alg1", "float32", 35, 1, 0.0, (256, 512), (-1000.0, 1000.0)),
    ("fp32_e4m3_alg0", "float32", 36, 0, 0.0, (128, 256), (-500.0, 500.0)),
    ("fp32_e2m1_alg2_m0", "float32", 40, 2, 0.0, (256, 512), (-20.0, 20.0)),
    ("fp32_e2m1_alg2_m6", "float32", 40, 2, 6.0, (200, 96), (-6.0, 6.0)),
    ("fp32_e2m1_alg2_m7", "float32", 40, 2, 7.0, (64, 64), (0.0001, 20.0)),
    ("fp16_e2m1_alg2", "float16", 40, 2, 0.0, (512, 640), (-30.0, 30.0)),
    ("bf16_e2m1_alg2", "bfloat16", 40, 2, 0.0, (512, 640), (-30.0, 30.0)),
    ("fp32_e1m2_alg0", "float32", 41, 0, 0.0, (130, 200), (-1.5, 1.5)),
    ("fp32_e2m1_alg0", "float32", 40, 0, 0.0, (64, 64), (-4.5, 4.5)),
    ("fp32_e5m2_alg1_3d", "float32", 35, 1, 0.0, (16, 200, 96), (-500.0, 500.0)),
    ("fp32_e4m3_alg1_large", "float32", 36, 1, 0.0, (512, 640), (-1000.0, 1000.0)),
    ("fp16_e5m2_alg0_odd", "float16", 35, 0, 0.0, (33, 65), (-65500.0, 65500.0)),
    ("fp32_e4m3_alg0_smallrows", "float32", 36, 0, 0.0, (20, 40), (-100.0, 100.0)),
]

if __name__ == "__main__":
    dev_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    dev = Device(dev_id)
    npass = nfail = 0
    for name, xd, dst, alg, dtmax, shape, rng in CASES:
        try:
            n, good, info = run_case(dev, name, xd, dst, alg, dtmax, shape, rng)
        except Exception as e:
            n, good, info = name, False, f"EXC {e}"
        print(("PASS " if good else "FAIL ") + n + "  " + info, flush=True)
        npass += 1 if good else 0
        nfail += 0 if good else 1
    print(f"SUMMARY pass={npass} fail={nfail} total={npass+nfail}")
