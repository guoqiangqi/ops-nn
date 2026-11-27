import sys, ctypes as C, numpy as np
sys.path.insert(0,'.'); import run_st as R
from ml_dtypes import bfloat16
dev=R.Device(0)
def blockscale(amax, dst, alg, dtmax=0.0):
    x=np.full((32,32), amax, dtype=np.float32)
    xp=dev.malloc(x.nbytes); dev.h2d(xp,x); yp=dev.malloc(1024); s1p=dev.malloc(8); s2p=dev.malloc(128)
    dev.h2d(s1p, bytes(8)); dev.h2d(s2p, bytes(128))
    ya={35:R.ACL_FLOAT8_E5M2,36:R.ACL_FLOAT8_E4M3FN}[dst]
    tx,_,_=R.create_tensor([32,32], R.ACL_FLOAT32, xp)
    ty,_,_=R.create_tensor([32,32], ya, yp)
    t1,_,_=R.create_tensor([32,1,2], R.ACL_FLOAT8_E8M0, s1p)
    t2,_,_=R.create_tensor([1,32,2], R.ACL_FLOAT8_E8M0, s2p)
    ws=C.c_uint64(0); ex=C.c_void_p()
    R.gw(tx,b"rint",dst,alg,float(dtmax),ty,t1,t2,C.byref(ws),C.byref(ex))
    wsp=dev.malloc(ws.value) if ws.value else C.c_void_p()
    R.run(wsp,ws.value,ex,dev.stream); dev.sync()
    return list(dev.d2h(s1p,2)), dev.d2h(yp,4)

print("E4M3 alg1: S=amax/448；2^-126=", 2**-126)
for amax in (4e-36, 1e-38, 7.05e-38, 1e-30, 1.0):
    s,y = blockscale(amax, 36, 1)
    S = amax/448.0
    print(f"  amax={amax:.3e} S={S:.3e} ({'subnormal' if S<2**-126 else 'normal'}) -> dev s1={s[0]} y0=0x{y[0]:02x}")
print("E5M2 alg1: S=amax/57344")
for amax in (1e-33, 1e-38):
    s,y = blockscale(amax, 35, 1)
    S=amax/57344.0
    print(f"  amax={amax:.3e} S={S:.3e} ({'subnormal' if S<2**-126 else 'normal'}) -> dev s1={s[0]} y0=0x{y[0]:02x}")
