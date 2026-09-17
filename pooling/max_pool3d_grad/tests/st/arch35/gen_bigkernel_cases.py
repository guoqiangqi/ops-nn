#!/usr/bin/env python3
# P0-39 大kernel模板全覆盖用例生成器 v3
# 约束: kv∈[128,4096)+overlap+INT32; 预算(记账=实绑, 与 tiling TryPlaneSplit 同源)
# ≤poolCap 252416 (= FloorAlign(min(ubRaw,253952)-1024-256, 256), 真机口径);
# 反向队列深度1/前向 inputQue 深度2; 兼容旧tiling(无CALC非对称);
# fp16 arange≤65504; bf16 grads≤8192; dtype显式确定。
import math
TRUSTED_UB = 253952          # soc ini 架构值 (ST GetCoreMemSize 过报的防御封顶)
POOL_CAP = (TRUSTED_UB - 1024 - 256) // 256 * 256   # 252416

def simulate(dtype, N, D, H, W, C, k, s, mode, pads):
    b = {"float32": 4, "float16": 2, "bfloat16": 2}[dtype]
    kd, kh, kw = k; sd, sh, sw = s
    p6 = pads if mode == "CALCULATED" else [0]*6
    def pooled(X, kk, ss, pf, pb):
        if mode == "VALID": return (X-kk)//ss+1
        if mode == "SAME": return -(-X//ss)
        return (X+pf+pb-kk)//ss+1
    dA = pooled(D, kd, sd, p6[0], p6[1]); hA = pooled(H, kh, sh, p6[2], p6[3]); wA = pooled(W, kw, sw, p6[4], p6[5])
    if min(dA, hA, wA) < 1: return None, "pooled<1"
    kv = kd*kh*kw
    if not (128 <= kv < 4096): return None, f"kv={kv}"
    if not (kd > sd or kh > sh or kw > sw): return None, "非交叠"
    if N*C*D*H*W > 2**31: return None, "INT32"
    cLimit = 256 // b
    cInner = min(C, cLimit); cOuter = -(-C // cInner)
    align = max(32 // b, 8)
    cA = -(-cInner // align) * align
    merge = max(cA, 64) * 4
    blocksBefore = N * cOuter
    can = [dA >= 8, hA >= 8, wA >= 8]
    pooledL = [dA, hA, wA]
    if not any(can) or blocksBefore >= 64:
        # 本op big kernel tiling恒置nOutputInner=1(IsCapable:238/DoOpTiling:308)
        # → 大N=更多block=核内循环, 预算与N无关
        inB = kv * cA * b
        gradB = dA*hA*wA * cA * b
        outB = plane = D*H*W * cA * 4
        argB = dA*hA*wA * cInner * 4
        budget = argB + max(inB*2 + merge, gradB + outB)   # 前向×2/反向×1(记账=实绑)
        tag = "unsplit"; detail = (1, 1, 1)
    else:
        target = -(-64 // blocksBefore)
        caps = [(pooledL[i]+1)//2 if can[i] else 1 for i in range(3)]
        axes = sorted([i for i in range(3) if can[i]], key=lambda i: (-pooledL[i], i))
        take = [1, 1, 1]; needed = target
        for i in axes:
            if needed <= 1: break
            take[i] = min(caps[i], needed); needed = -(-needed // take[i])
        pI = [-(-pooledL[i] // take[i]) for i in range(3)]
        rfD = min(D, (pI[0]-1)*sd + kd); rfH = min(H, (pI[1]-1)*sh + kh); rfW = min(W, (pI[2]-1)*sw + kw)
        outB = rfD*rfH*rfW * cA * 4
        gradB = pI[0]*pI[1]*pI[2] * cA * b
        argB = pI[0]*pI[1]*pI[2] * cInner * 4
        rfT = rfD*rfH*rfW * cA * b
        kvW = kv * cA * b
        bwd = gradB + outB                                    # 反向队列深度1
        fwdRes = rfT*2 + merge                                # 前向 inputQue 深度2
        inBuf = rfT if (fwdRes <= bwd or fwdRes <= POOL_CAP - argB) else kvW
        budget = argB + max(inBuf*2 + merge, bwd)
        tag = "split" + "".join(a for a, c in zip("DHW", can) if c)
        detail = tuple(pI)
    if budget > POOL_CAP: return None, f"预算{budget}"
    if dtype == "float16" and (N*D*H*W*C > 65504 or N*dA*hA*wA*C > 65504):
        return None, "fp16溢出"
    if dtype == "bfloat16" and N*dA*hA*wA*C > 8192:
        return None, "bf16幅值"
    return (budget, tag, detail, (dA, hA, wA), cA, kv), None

CAND = []
def add(name, dtype, N, dims, C, k, s, mode, pads=None):
    CAND.append((name, dtype, N, dims, C, k, s, mode, pads or [0]*6))

F16, F32, BF16 = "float16", "float32", "bfloat16"
# A. 单轴深 SAME 奇/偶 pad × dtype (fp16 用小C控size)
for dt, cW, cH, cD in ((F16, 19, 4, 4), (F32, 19, 16, 16), (BF16, 16, 8, 8)):
    add(f"bk_wdeep_odd_{dt}", dt, 1, (6, 2, 180), cW, (4, 2, 68), (6, 2, 15), "SAME")
    add(f"bk_hdeep_odd_{dt}", dt, 1, (3, 505, 5), cH, (2, 52, 4), (3, 42, 5), "SAME")
    add(f"bk_ddeep_odd_{dt}", dt, 1, (505, 3, 5), cD, (60, 4, 4), (42, 3, 3), "SAME")
    add(f"bk_wdeep_even_{dt}", dt, 1, (6, 2, 100), 8, (4, 2, 68), (6, 2, 15), "SAME")
    add(f"bk_hdeep_even_{dt}", dt, 1, (3, 504, 5), cH, (2, 52, 4), (3, 42, 5), "SAME")
    add(f"bk_ddeep_even_{dt}", dt, 1, (504, 3, 5), cD, (60, 4, 4), (42, 3, 3), "SAME")
# C. SAME padNeed=0
for dt in (F16, F32, BF16):
    add(f"bk_wdeep_zeropad_{dt}", dt, 1, (6, 2, 180), 16, (4, 4, 15), (3, 4, 15), "SAME")
    add("bk_triple_zeropad_bf16", BF16, 1, (7, 60, 180), 8, (6, 4, 15), (3, 4, 15), "SAME")
# D. VALID 单轴深 (H/W ≥ k)
for dt, cW, cH in ((F16, 8, 4), (F32, 19, 16), (BF16, 16, 8)):
    add(f"bk_wdeep_valid_{dt}", dt, 1, (6, 2, 212), cW, (4, 2, 68), (6, 2, 15), "VALID")
    add(f"bk_hdeep_valid_{dt}", dt, 1, (3, 550, 6), cH, (2, 52, 4), (3, 42, 5), "VALID")
    add(f"bk_ddeep_valid_{dt}", dt, 1, (550, 5, 6), 2 if dt == F16 else cH, (60, 4, 4), (42, 3, 3), "VALID")
    add(f"bk_wdeep_valid_tail_{dt}", dt, 1, (6, 2, 213), cW, (4, 2, 68), (6, 2, 15), "VALID")
# E. CALC 对称 (op 契约: 前pad*2 ≤ k 各轴 — simt_tiling:185 终端兜底硬校验)
for dt, cW in ((F16, 8), (F32, 16), (BF16, 16)):
    for p in (1, 2, 3):
        add(f"bk_wdeep_calc{p}_{dt}", dt, 1, (6, 6, 190), cW, (6, 6, 68), (6, 6, 15), "CALCULATED", [p]*6)
    add(f"bk_wdeep_calc5_{dt}", dt, 1, (6, 6, 190), cW, (13, 13, 20), (6, 4, 15), "CALCULATED", [5]*6)
# F. kv=128 边界 (统一 W-deep 几何)
KV128 = [(2, 8, 8), (8, 4, 4), (4, 4, 8), (2, 4, 16), (16, 4, 2), (2, 2, 32), (32, 2, 2), (4, 2, 16), (1, 8, 16), (8, 2, 8), (16, 2, 4), (4, 16, 2)]
for i, k in enumerate(KV128):
    dt = (F16, F32, BF16)[i % 3]
    add(f"bk_kv128_{i}_{dt}", dt, 1, (6, 2, 190), 16, k, (3, 2, 15), "SAME")
# G. 大kv 单大轴 (W-deep, 预算可控)
BIGKV = [(8, 8, 60), (8, 8, 32), (12, 12, 24), (16, 16, 15), (10, 10, 28), (8, 16, 24), (16, 8, 24), (12, 16, 20)]
for i, k in enumerate(BIGKV):
    dt = (F16, F32, BF16)[i % 3]
    add(f"bk_bigkv_{i}_{dt}", dt, 1, (6, 2, 190), 16, k, (3, 2, 15), "SAME")
for i, k in enumerate(((15, 16, 17), (15, 15, 16))):
    add(f"bk_bigkv_max_{i}_fp32", F32, 1, (6, 2, 190), 8, k, (3, 2, 15), "SAME")
# H. 双轴/三轴 (kv≥128)
DUAL = [
    ((30, 30, 6), (5, 5, 6), (2, 2, 2), "dh"), ((30, 6, 30), (5, 6, 5), (2, 2, 2), "dw"),
    ((6, 30, 30), (6, 5, 5), (2, 2, 2), "hw"), ((17, 17, 17), (6, 6, 6), (2, 2, 2), "dhw"),
    ((25, 17, 6), (6, 5, 6), (2, 2, 2), "dh"), ((25, 6, 17), (6, 5, 5), (2, 2, 2), "dw"),
    ((6, 25, 17), (5, 6, 5), (2, 2, 2), "hw"), ((33, 33, 33), (8, 8, 8), (3, 3, 3), "dhw"),
    ((41, 6, 6), (6, 4, 6), (4, 2, 2), "d"), ((6, 41, 6), (6, 6, 4), (2, 4, 2), "h"),
    ((6, 6, 41), (4, 6, 6), (2, 2, 4), "w"), ((65, 9, 9), (8, 8, 4), (6, 2, 2), "d"),
    ((9, 65, 9), (8, 4, 8), (2, 6, 2), "h"), ((9, 9, 65), (4, 8, 8), (2, 2, 6), "w"),
    ((21, 21, 21), (5, 5, 6), (2, 2, 2), "dhw"), ((13, 25, 31), (6, 5, 6), (2, 2, 2), "dhw"),
]
for i, (dims, k, s, ax) in enumerate(DUAL):
    dt = (F16, F32, BF16)[i % 3]
    C = 16
    if dt == F16 and dims[0]*dims[1]*dims[2]*16 > 65504: C = 4
    if dt == BF16:
        pp = [ -(-dims[j]//s[j]) for j in range(3) ]
        while C > 1 and pp[0]*pp[1]*pp[2]*C > 8192: C -= 1
    add(f"bk_ax{ax}_{i}_{dt}", dt, 1, dims, C, k, s, "SAME")
# I. C 扫描
for dt in (F16, BF16):
    for C in (1, 2, 3, 7, 8, 16, 19):
        add(f"bk_csweep_c{C}_{dt}", dt, 1, (6, 2, 180), C, (4, 2, 68), (6, 2, 15), "SAME")
    for C in (32, 63, 64):
        add(f"bk_csweep_c{C}_{dt}", dt, 1, (4, 2, 120), C, (4, 2, 32), (6, 2, 15), "SAME")
for C in (1, 2, 7, 8, 16, 19, 32, 48, 64):
    add(f"bk_csweep_c{C}_fp32", F32, 1, (6, 2, 180), C, (4, 2, 68), (6, 2, 15), "SAME")
# I2. C-tile (>cLimit): 小rf几何 (2,2,60) k=(2,2,32) s=(1,1,8)
for dt in (F16, BF16):
    for C in (129, 130, 144, 192, 256):
        add(f"bk_ctile_c{C}_{dt}", dt, 1, (2, 2, 60), C, (2, 2, 32), (1, 1, 8), "SAME")
for C in (65, 96, 100, 128, 192):
    add(f"bk_ctile_c{C}_fp32", F32, 1, (6, 2, 180), C, (4, 2, 68), (6, 2, 15), "SAME")
# I3. cLimit 边界族 (fp16/bf16 C=127/128 恰在门内, kW=32 控预算)
add("bk_climit_c127_fp16", F16, 1, (2, 2, 120), 127, (4, 2, 32), (6, 2, 15), "SAME")
add("bk_climit_c128_fp16", F16, 1, (2, 2, 120), 128, (4, 2, 32), (6, 2, 15), "SAME")
for C in (127, 128):
    add(f"bk_climit_c{C}_bf16", BF16, 1, (4, 2, 120), C, (4, 2, 32), (6, 2, 15), "SAME")
# J. N 扫描 (split: N*C<64)
for N in (1, 2, 3, 5, 8, 16, 33, 63):
    add(f"bk_nsweep_n{N}_fp16", F16, N, (6, 2, 80), 1, (4, 2, 68), (6, 2, 15), "SAME")
    add(f"bk_nsweep_n{N}_fp32", F32, N, (6, 2, 180), 1, (4, 2, 68), (6, 2, 15), "SAME")
    add(f"bk_nsweep_n{N}_bf16", BF16, N, (6, 2, 100), 1, (4, 2, 68), (6, 2, 15), "SAME")
# K. 大 shape
LARGE = [
    ("w2000_fp32", F32, 1, (6, 2, 2000), 16, (4, 2, 68), (6, 2, 15), "SAME", None),
    ("w4000_fp32", F32, 1, (6, 2, 4000), 8, (4, 2, 68), (6, 2, 15), "SAME", None),
    ("w2000_bf16", BF16, 1, (6, 2, 2000), 8, (4, 2, 68), (6, 2, 15), "SAME", None),
    ("w1000_fp16", F16, 1, (6, 2, 1000), 4, (4, 2, 68), (6, 2, 15), "SAME", None),
    ("h1008_fp32", F32, 1, (3, 1008, 5), 16, (2, 52, 4), (3, 42, 5), "SAME", None),
    ("h2016_fp32", F32, 1, (3, 2016, 5), 8, (2, 52, 4), (3, 42, 5), "SAME", None),
    ("h1008_bf16", BF16, 1, (3, 1008, 5), 4, (2, 52, 4), (3, 42, 5), "SAME", None),
    ("d1008_fp32", F32, 1, (1008, 3, 5), 16, (60, 4, 4), (42, 3, 3), "SAME", None),
    ("d2016_fp32", F32, 1, (2016, 3, 5), 8, (60, 4, 4), (42, 3, 3), "SAME", None),
    ("d1008_bf16", BF16, 1, (1008, 3, 5), 4, (60, 4, 4), (42, 3, 3), "SAME", None),
    ("w2100_valid_fp32", F32, 1, (6, 2, 2100), 16, (4, 2, 68), (6, 2, 15), "VALID", None),
    ("h1100_valid_fp32", F32, 1, (3, 1100, 6), 16, (2, 52, 4), (3, 42, 5), "VALID", None),
    ("d1100_valid_bf16", BF16, 1, (1100, 5, 6), 8, (60, 4, 4), (42, 3, 3), "VALID", None),
    ("w1000_calc2_fp32", F32, 1, (6, 6, 1000), 16, (6, 6, 68), (6, 6, 15), "CALCULATED", [2]*6),
    ("h1008_calc3_fp32", F32, 1, (9, 1008, 9), 16, (7, 20, 7), (3, 15, 5), "CALCULATED", [3]*6),
    ("triple70_fp32", F32, 1, (70, 70, 70), 8, (6, 6, 6), (5, 8, 8), "SAME", None),
]
for name, dt, N, dims, C, k, s, mode, pads in LARGE:
    add(f"bk_large_{name}", dt, N, dims, C, k, s, mode, pads)
# L. 整平面 unsplit (N*C≥64)
for N, C, dt in ((64, 1, F16), (64, 1, F32), (64, 1, BF16), (32, 2, F32), (64, 2, BF16),
                 (100, 1, BF16), (100, 1, F32), (128, 1, BF16)):
    add(f"bk_unsplit_n{N}c{C}_{dt}", dt, N, (6, 2, 60), C, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_unsplit_smallpool_fp16", F16, 70, (6, 2, 30), 1, (4, 2, 30), (6, 2, 15), "SAME")
add("bk_unsplit_smallpool_bf16", BF16, 80, (6, 2, 30), 1, (4, 2, 30), (6, 2, 15), "SAME")
add("bk_unsplit_valid_fp32", F32, 66, (6, 2, 120), 1, (4, 2, 68), (6, 2, 15), "VALID")
# M. 尾 tile (pooled % pInner ≠ 0)
for pw, Xw, dt in ((13, 180, F16), (17, 60, F32), (11, 170, BF16), (23, 100, F32), (29, 90, F16), (19, 130, BF16)):
    add(f"bk_tail_w{pw}_{dt}", dt, 1, (6, 2, Xw), 16, (8, 2, 8), (3, 2, 15), "SAME")
for ph, Xh, dt in ((13, 505, F32), (11, 420, BF16), (17, 100, F16)):
    add(f"bk_tail_h{ph}_{dt}", dt, 1, (3, Xh, 5), 16, (2, 52, 4), (3, 42, 5), "SAME")
# N. 步长模式
add("bk_stride1_fp16", F16, 1, (17, 17, 17), 8, (6, 6, 6), (1, 1, 1), "SAME")
add("bk_stride1_fp32", F32, 1, (20, 20, 20), 16, (6, 6, 6), (1, 1, 1), "SAME")
add("bk_stride1_bf16", BF16, 1, (10, 10, 10), 8, (6, 6, 6), (1, 1, 1), "SAME")
add("bk_stridak_bf16", BF16, 1, (16, 16, 30), 8, (16, 16, 8), (16, 16, 2), "SAME")
add("bk_stridak_fp32", F32, 1, (30, 30, 30), 16, (16, 8, 8), (16, 2, 2), "SAME")
add("bk_stridgt_fp16", F16, 1, (6, 30, 30), 8, (4, 8, 8), (6, 2, 2), "SAME")
add("bk_stridbig_fp32", F32, 1, (6, 2, 500), 16, (4, 2, 68), (6, 2, 60), "SAME")
# O. N>1 × 深池化
add("bk_n2_wdeep_fp32", F32, 2, (6, 2, 180), 19, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_n2_wdeep_fp16", F16, 2, (6, 2, 180), 8, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_n5_hdeep_bf16", BF16, 5, (3, 505, 5), 8, (2, 52, 4), (3, 42, 5), "SAME")
add("bk_n3_ddeep_fp16", F16, 3, (505, 3, 5), 2, (60, 4, 4), (42, 3, 3), "SAME")
add("bk_n16_triple_fp32", F32, 16, (17, 17, 17), 1, (6, 6, 6), (2, 2, 2), "SAME")
add("bk_n8_dhw_bf16", BF16, 8, (25, 17, 6), 2, (6, 5, 6), (2, 2, 2), "SAME")
add("bk_n33_valid_fp32", F32, 33, (6, 2, 212), 1, (4, 2, 68), (6, 2, 15), "VALID")
# P. 预算边缘 (200-248K)
add("bk_budge_h_c80_fp32", F32, 1, (3, 505, 5), 80, (2, 52, 4), (3, 42, 5), "SAME")
add("bk_budge_h_c72_fp32", F32, 1, (3, 505, 5), 72, (2, 52, 4), (3, 42, 5), "SAME")
add("bk_budge_w_c88_fp32", F32, 1, (6, 2, 180), 88, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_budge_d_c40_fp32", F32, 1, (505, 3, 5), 40, (60, 4, 4), (42, 3, 3), "SAME")
add("bk_budge_h_c40_bf16", BF16, 1, (3, 505, 5), 40, (2, 52, 4), (3, 42, 5), "SAME")
add("bk_budge_w_c32_bf16", BF16, 1, (6, 2, 180), 32, (4, 2, 68), (6, 2, 15), "SAME")

# Q. 大N族 (unsplit, 预算N无关; fp16控x.size, bf16控grads幅值, fp32无限制)
add("bk_bign250_fp16", F16, 250, (6, 2, 20), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_bign500_bf16", BF16, 500, (6, 2, 100), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_bign1000_fp32", F32, 1000, (6, 2, 180), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_bign2000_fp32", F32, 2000, (6, 2, 180), 2, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_bign5000_fp32", F32, 5000, (6, 2, 180), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_bign10000_fp32", F32, 10000, (6, 2, 180), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_bign600_bf16", BF16, 600, (6, 2, 100), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_bign500_valid_fp32", F32, 500, (6, 2, 212), 1, (4, 2, 68), (6, 2, 15), "VALID")
add("bk_bign2000_calc1_fp32", F32, 2000, (6, 2, 190), 1, (4, 2, 68), (6, 2, 15), "CALCULATED", [1]*6)
# R. N×C-tile
add("bk_bign100_c200_fp32", F32, 100, (4, 2, 25), 200, (2, 2, 32), (1, 1, 8), "SAME")
add("bk_bign50_c300_fp32", F32, 50, (4, 2, 25), 300, (2, 2, 32), (1, 1, 8), "SAME")
add("bk_bign30_c600_fp32", F32, 30, (4, 2, 25), 600, (2, 2, 32), (1, 1, 8), "SAME")
# S. 超大空间维
add("bk_w8000_fp32", F32, 1, (6, 2, 8000), 8, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_w16000_fp32", F32, 1, (6, 2, 16000), 8, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_w32000_fp32", F32, 1, (6, 2, 32000), 8, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_h8064_fp32", F32, 1, (3, 8064, 5), 8, (2, 52, 4), (3, 42, 5), "SAME")
add("bk_h16000_fp32", F32, 1, (3, 16000, 5), 8, (2, 52, 4), (3, 42, 5), "SAME")
add("bk_d8064_fp32", F32, 1, (8064, 3, 5), 8, (60, 4, 4), (42, 3, 3), "SAME")
add("bk_w8000_bf16", BF16, 1, (6, 2, 8000), 4, (4, 2, 68), (6, 2, 15), "SAME")
# T. 杂项边界
add("bk_kv3808_fp32", F32, 1, (6, 2, 190), 8, (14, 16, 17), (3, 2, 15), "SAME")
add("bk_ctile_c255_fp16", F16, 1, (2, 2, 60), 255, (2, 2, 32), (1, 1, 8), "SAME")
add("bk_ctile_c257_fp16", F16, 1, (2, 2, 60), 257, (2, 2, 32), (1, 1, 8), "SAME")
add("bk_pool8_gate_fp32", F32, 1, (6, 2, 120), 16, (8, 2, 8), (3, 2, 15), "SAME")
add("bk_pool7_gate_fp32", F32, 1, (6, 2, 105), 16, (8, 2, 8), (3, 2, 15), "SAME")
add("bk_nc63_fp32", F32, 63, (6, 2, 180), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_nc64_fp32", F32, 64, (6, 2, 180), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_nc65_fp32", F32, 65, (6, 2, 180), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_nc32c2_fp32", F32, 32, (6, 2, 180), 2, (4, 2, 68), (6, 2, 15), "SAME")

# U. 每维都大 (三轴同时切分, 默认贪心即过: pooled≤9 使 cap0*cap1<64 三轴都拿到份额)
add("bk_cubic72_fp32", F32, 1, (72, 72, 72), 8, (9, 9, 9), (8, 8, 8), "SAME")
add("bk_cubic72_valid_fp32", F32, 1, (72, 72, 72), 8, (9, 9, 9), (8, 8, 8), "VALID")
add("bk_cubic72_calc2_fp32", F32, 1, (72, 72, 72), 8, (9, 9, 9), (8, 8, 8), "CALCULATED", [2]*6)
add("bk_cubic65_c4_fp32", F32, 1, (65, 65, 65), 4, (9, 9, 9), (8, 8, 8), "SAME")
add("bk_cubic63_fp32", F32, 1, (63, 63, 63), 8, (10, 10, 10), (7, 7, 7), "SAME")
add("bk_cubic48_fp32", F32, 1, (48, 48, 48), 8, (13, 13, 13), (6, 6, 6), "SAME")
add("bk_cubic56_bf16", BF16, 1, (56, 56, 56), 8, (8, 8, 8), (7, 7, 7), "SAME")
add("bk_cubic40_fp16", F16, 1, (40, 40, 40), 1, (8, 8, 8), (5, 5, 5), "SAME")
add("bk_cubic72_tail9_fp32", F32, 1, (71, 71, 71), 8, (9, 9, 9), (8, 8, 8), "SAME")
# V. 双轴大 (H+W / D+W / D+H 同时大)
add("bk_dual_hw200_fp32", F32, 1, (6, 200, 200), 8, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_dual_hw260_fp32", F32, 1, (6, 260, 260), 1, (4, 2, 68), (6, 2, 15), "SAME")
add("bk_dual_dw505150_fp32", F32, 1, (505, 3, 150), 8, (60, 4, 4), (42, 3, 3), "SAME")
add("bk_dual_dh150_fp32", F32, 1, (150, 150, 6), 8, (16, 16, 4), (8, 8, 3), "SAME")
add("bk_dual_hw200_valid_fp32", F32, 1, (6, 214, 214), 8, (4, 2, 68), (6, 2, 15), "VALID")

# W. 非对称三轴大 (贪心构型 (25,8,8)/(17,13,8)/(13,13,13), 体积达正方体包络的 4 倍)
add("bk_a3deep_388x74x48_fp32", F32, 1, (388, 74, 48), 8, (4, 4, 8), (16, 10, 6), "SAME")     # vol 1.38M
add("bk_a3deep_260x124x48_fp32", F32, 1, (260, 124, 48), 8, (4, 4, 8), (16, 10, 6), "SAME")  # vol 1.55M
add("bk_a3deep_434x48x48_fp32", F32, 1, (434, 48, 48), 8, (2, 8, 8), (18, 6, 6), "SAME")     # vol 1.00M
add("bk_a3deep_196x102x39_fp32", F32, 1, (196, 102, 39), 8, (4, 6, 6), (16, 8, 3), "SAME")   # vol 780K
add("bk_a3deep_244x46x48_bf16", BF16, 1, (244, 46, 48), 4, (4, 4, 8), (10, 6, 6), "SAME")    # vol 539K
add("bk_a3deep_388x74x48_valid_fp32", F32, 1, (392, 80, 52), 8, (4, 4, 8), (16, 10, 6), "VALID")
add("bk_a3deep_292x74x48_fp32", F32, 1, (292, 74, 48), 8, (4, 4, 8), (12, 10, 6), "SAME")    # vol 1.04M

# X. 门拒绝负面用例 (验证 IsCapable 拒绝→SIMT 兜底, 精度同样必须过)
#   走 SIMT 路径, 不进大kernel预算模拟 — 形状合法性 + arange 限制单独校验
NEG = [
    ("bk_gate_kv4096_simt_fp32", F32, 1, (128, 128, 128), 8, (16, 16, 16), (8, 8, 8), "SAME", None),   # kv=4096 恰在门外
    ("bk_gate_kv4352_simt_fp32", F32, 1, (64, 64, 64), 8, (16, 16, 17), (8, 8, 8), "SAME", None),     # kv=4352 门外
    ("bk_gate_nooverlap_simt_fp32", F32, 1, (64, 64, 16), 8, (8, 8, 2), (8, 8, 2), "SAME", None),     # kv=128 但 k≤s 全轴 → isOverlap=0
    ("bk_gate_nooverlap_valid_fp32", F32, 1, (66, 66, 18), 8, (8, 8, 2), (8, 8, 2), "VALID", None),   # 同上 VALID 变体
]
NEG_OK = []
for name, dt, N, dims, C, k, ss, mode, pads in NEG:
    D,H,W = dims; kd,kh,kw = k; sd,sh,sw = ss
    if mode == "VALID":
        assert D>=kd and H>=kh and W>=kw, name
        pd = ((D-kd)//sd+1, (H-kh)//sh+1, (W-kw)//sw+1)
    else:
        pd = (-(-D//sd), -(-H//sh), -(-W//sw))
    assert min(pd) >= 1, name
    assert N*D*H*W*C <= 65504 or dt != F16, name
    assert kd*kh*kw >= 4096 or not (kd>sd or kh>sh or kw>sw), name  # 确实会被门拒绝
    NEG_OK.append((name, dt, N, dims, C, k, ss, mode, pads or [0]*6))

# Y. 组合缺口补齐
add("bk_combo_ctile_n2_split_fp16", F16, 2, (2, 2, 60), 129, (2, 2, 32), (1, 1, 8), "SAME")      # split×C-tile×N>1
add("bk_combo_hdeep_ctile_fp32", F32, 1, (3, 505, 5), 65, (2, 52, 4), (3, 42, 5), "SAME")       # H深×C-tile(fp32 cLimit=64)
add("bk_combo_ddeep_ctile_fp32", F32, 1, (505, 3, 5), 33, (60, 4, 4), (42, 3, 3), "SAME")       # D深×C-tile
add("bk_combo_wdeep_ctile_bf16", BF16, 1, (2, 2, 60), 144, (2, 2, 32), (1, 1, 8), "SAME")       # W深×C-tile(bf16)

ok, dropped = [], []
for name, dtype, N, dims, C, k, s, mode, pads in CAND:
    if mode == "CALCULATED":
        assert pads[0]*2 <= k[0] and pads[2]*2 <= k[1] and pads[4]*2 <= k[2], f"{name}: 前pad*2>k 违反simt契约"
    r, err = simulate(dtype, N, *dims, C, k, s, mode, pads)
    (ok if r else dropped).append((name, dtype, N, dims, C, k, s, mode, pads, r) if r else (name, err))
print(f"候选 {len(CAND)} → 通过 {len(ok)} → 淘汰 {len(dropped)}")
for n, e in dropped: print(f"  ✗ {n}: {e}")

from collections import Counter
print("\ndtype:", dict(Counter(c[1] for c in ok)))
print("padding:", dict(Counter(c[7] for c in ok)))
print("切分轴:", dict(Counter(c[9][1] for c in ok)))
print("kv档:", dict(Counter("=128" if c[9][5]==128 else ("2048-4096" if c[9][5]>2048 else ("512-2048" if c[9][5]>=512 else "128-512")) for c in ok)))
print("C-tile(>limit):", sum(1 for c in ok if (c[1]!=F32 and c[4]>128) or (c[1]==F32 and c[4]>64)))
print("N:", dict(Counter("N=1" if c[2]==1 else ("N=2-63" if c[2]<64 else "N>=64") for c in ok)))
print("N>1 unsplit(nOut>1):", sum(1 for c in ok if c[9][1]=="unsplit" and c[2]>=100))
bmax = max(c[9][0] for c in ok)
print("budget max:", bmax, "| 200K+:", sum(1 for c in ok if c[9][0]>200000))

ABSP = {F16: "1e-03", F32: "1e-05", BF16: "1e-02"}
hdr = "testcase_name,op_name,input_dtypes,input_ori_shapes,output_ori_shapes,input_ori_formats,output_ori_formats,attributes,input_shapes,output_dtypes,output_shapes,input_formats,output_formats,input_data_ranges,precision_tolerances,absolute_precision,soc_series"
lines = [hdr]
for name, dtype, N, dims, C, k, s, mode, pads, r in ok:
    D, H, W = dims
    dA, hA, wA = r[3]
    xs = f"({N}, {D}, {H}, {W}, {C})"; ys = f"({N}, {dA}, {hA}, {wA}, {C})"
    attrs = (f"{{'ksize': [1, {k[0]}, {k[1]}, {k[2]}, 1], 'strides': [1, {s[0]}, {s[1]}, {s[2]}, 1], "
             f"'padding': '{mode}', 'pads': [{pads[0]}, {pads[1]}, {pads[2]}, {pads[3]}, {pads[4]}, {pads[5]}], "
             f"'data_format': 'NDHWC'}}")
    lines.append(f'{name},max_pool3d_grad,"(\'{dtype}\', \'{dtype}\', \'{dtype}\')",'
        f'"(({xs}), ({ys}), ({ys}))","(({xs}),)",'
        f'"(\'ND\', \'ND\', \'ND\')","(\'ND\',)",'
        f'"{attrs}",'
        f'"(({xs}), ({ys}), ({ys}))","(\'{dtype}\',)","(({xs}),)",'
        f'"(\'ND\',)","(\'ND\',)",'
        f'"((-100, 100),)",,{ABSP[dtype]},')
def csv_line(name, dtype, N, dims, C, k, s, mode, pads):
    D, H, W = dims
    b = {"float32":4,"float16":2,"bfloat16":2}[dtype]
    if mode == "VALID":
        dA,hA,wA = (D-k[0])//s[0]+1, (H-k[1])//s[1]+1, (W-k[2])//s[2]+1
    elif mode == "SAME":
        dA,hA,wA = -(-D//s[0]), -(-H//s[1]), -(-W//s[2])
    else:
        dA = (D+pads[0]+pads[1]-k[0])//s[0]+1; hA = (H+pads[2]+pads[3]-k[1])//s[1]+1; wA = (W+pads[4]+pads[5]-k[2])//s[2]+1
    xs = f"({N}, {D}, {H}, {W}, {C})"; ys = f"({N}, {dA}, {hA}, {wA}, {C})"
    attrs = (f"{{'ksize': [1, {k[0]}, {k[1]}, {k[2]}, 1], 'strides': [1, {s[0]}, {s[1]}, {s[2]}, 1], "
             f"'padding': '{mode}', 'pads': [{pads[0]}, {pads[1]}, {pads[2]}, {pads[3]}, {pads[4]}, {pads[5]}], "
             f"'data_format': 'NDHWC'}}")
    return (f'{name},max_pool3d_grad,"(\'{dtype}\', \'{dtype}\', \'{dtype}\')",'
        f'"(({xs}), ({ys}), ({ys}))","(({xs}),)",'
        f'"(\'ND\', \'ND\', \'ND\')","(\'ND\',)",'
        f'"{attrs}",'
        f'"(({xs}), ({ys}), ({ys}))","(\'{dtype}\',)","(({xs}),)",'
        f'"(\'ND\',)","(\'ND\',)",'
        f'"((-100, 100),)",,{ABSP[dtype]},')
for neg in NEG_OK:
    lines.append(csv_line(*neg))
out = "/mnt/workspace/gitCode/cann/ops-nn/pooling/max_pool3d_grad/tests/st/arch35/ttk_kernel_max_pool3d_grad_st_bigkernel.csv"
with open(out, "w") as f: f.write("\n".join(lines) + "\n")
print(f"\n写出 {len(lines)-1} 条 (大kernel {len(lines)-1-len(NEG_OK)} + 门拒绝SIMT {len(NEG_OK)}) → {out}")
import csv
bad = [i for i, r in enumerate(csv.reader(open(out))) if len(r) != 17]
print("17列校验:", "OK" if not bad else f"BAD {bad[:5]}")
