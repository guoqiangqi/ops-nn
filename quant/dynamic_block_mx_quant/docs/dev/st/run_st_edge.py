#!/usr/bin/env python3
"""特殊值 ST：全零块 / inf / nan / 次正规数。"""
import sys, ctypes as C, numpy as np
sys.path.insert(0, '.')
import run_st as R
import golden

dev = R.Device(0)

def run_special(name, x, dst_type, alg, dtmax=0.0):
    x = np.ascontiguousarray(x)
    y_exp, s1, s2 = golden.dynamic_block_mx_quant_golden(x, round_mode="rint", dst_type=dst_type,
                                                         scale_alg=alg, dst_type_max=dtmax)
    y_exp = np.nan_to_num(np.asarray(y_exp), nan=0.0)
    shape = list(x.shape)
    n_elem = int(np.prod(shape))
    s1_b = np.asarray(s1).view(np.uint8).ravel(); s2_b = np.asarray(s2).view(np.uint8).ravel()
    xd = {np.dtype('float16'): R.ACL_FLOAT16, np.dtype('float32'): R.ACL_FLOAT32}.get(x.dtype)
    if xd is None:
        from ml_dtypes import bfloat16
        xd = R.ACL_BF16
    y_acl = {40: R.ACL_FLOAT4_E2M1, 41: R.ACL_FLOAT4_E1M2, 35: R.ACL_FLOAT8_E5M2, 36: R.ACL_FLOAT8_E4M3FN}[dst_type]
    xp = dev.malloc(x.nbytes); dev.h2d(xp, x)
    yp = dev.malloc(n_elem); s1p = dev.malloc(len(s1_b)); s2p = dev.malloc(len(s2_b))
    dev.h2d(s1p, bytes(len(s1_b))); dev.h2d(s2p, bytes(len(s2_b)))
    tx,_,_ = R.create_tensor(shape, xd, xp)
    ty,_,_ = R.create_tensor(shape, y_acl, yp)
    t1,_,_ = R.create_tensor(list(np.asarray(s1).shape), R.ACL_FLOAT8_E8M0, s1p)
    t2,_,_ = R.create_tensor(list(np.asarray(s2).shape), R.ACL_FLOAT8_E8M0, s2p)
    ws = C.c_uint64(0); ex = C.c_void_p()
    ret = R.gw(tx, b"rint", dst_type, alg, float(dtmax), ty, t1, t2, C.byref(ws), C.byref(ex))
    if ret != 0:
        print("FAIL", name, "gw ret", ret); return
    wsp = dev.malloc(ws.value) if ws.value else C.c_void_p()
    ret = R.run(wsp, ws.value, ex, dev.stream)
    if ret != 0:
        print("FAIL", name, "run ret", ret); return
    dev.sync()
    y_got = dev.d2h(yp, n_elem)
    s1_got = dev.d2h(s1p, len(s1_b)); s2_got = dev.d2h(s2p, len(s2_b))
    if y_acl in (R.ACL_FLOAT4_E2M1, R.ACL_FLOAT4_E1M2):
        codes = (y_exp.view(np.uint8).ravel() & 0x0F).astype(np.uint16).reshape(-1, 2)
        y_raw = ((codes[:, 1] << 4) | codes[:, 0]).astype(np.uint8)
    else:
        y_raw = y_exp.view(np.uint8).ravel()
    yd = int(np.count_nonzero(np.frombuffer(y_got[:len(y_raw)], np.uint8) != y_raw))
    d1 = int(np.count_nonzero(np.frombuffer(s1_got, np.uint8) != s1_b))
    d2 = int(np.count_nonzero(np.frombuffer(s2_got, np.uint8) != s2_b))
    ok = (yd == 0 and d1 == 0 and d2 == 0)
    print(("PASS " if ok else "FAIL ") + name, f"y={yd}/{len(y_raw)} s1={d1}/{len(s1_b)} s2={d2}/{len(s2_b)}")
    if d1:
        idx = np.nonzero(np.frombuffer(s1_got, np.uint8) != s1_b)[0][:4]
        print("   s1 bad idx", idx.tolist(), "got", [hex(s1_got[i]) for i in idx], "exp", [hex(int(s1_b[i])) for i in idx])

def mk(dtype, M=64, N=64):
    return np.zeros((M, N), dtype=dtype)

from ml_dtypes import bfloat16

for dt, tag in ((np.float32, "f32"), (np.float16, "f16"), (bfloat16, "bf16")):
    # 全零
    x = mk(dt); run_special(f"{tag}_alg0_e5m2_zeros", x, 35, 0)
    # 一个块含 inf / nan，另一个块正常
    x = mk(dt); x[0, 0] = np.inf; x[1, 1] = np.nan; x[40, 40] = 3.0
    run_special(f"{tag}_alg0_e5m2_infnan", x, 35, 0)
    # 极小值（次正规）
    tiny = np.finfo(np.float32).tiny / 4 if dt == np.float32 else (65504 * 2**-24 if dt == np.float16 else 1e-38)
    x = np.full((64, 64), tiny, dtype=dt)
    run_special(f"{tag}_alg0_e4m3_tiny", x, 36, 0)
    run_special(f"{tag}_alg1_e4m3_tiny", x, 36, 1)

# fp32 alg2 的极小值
x = np.full((64, 64), np.finfo(np.float32).tiny / 8, dtype=np.float32)
run_special("f32_alg2_e2m1_tiny", x, 40, 2)
# 极大值
x = np.full((64, 64), 1e38, dtype=np.float32)
run_special("f32_alg2_e2m1_huge", x, 40, 2)
run_special("f32_alg1_e5m2_huge", x, 35, 1)
