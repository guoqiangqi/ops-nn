#!/usr/bin/env python3
import math, sys
import numpy as np
import torch
import torch_npu

def hadamard(n):
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return torch.from_numpy(H / math.sqrt(n)).to(torch.bfloat16)

def npu_golden_quant(x, sign_h_nd, block_size, dst_type=torch_npu.float8_e4m3fn):
    seq, hd = x.shape
    assert hd % block_size == 0
    x_rot = torch.einsum("sbi,bij->sbj",
                         x.reshape(seq, hd // block_size, block_size),
                         sign_h_nd).reshape(seq, hd)
    quant_out, dequant_scale = torch_npu.npu_dynamic_mx_quant(x_rot, dst_type=dst_type)
    return quant_out, dequant_scale

def raw_u8(t):
    t = t.detach().cpu().contiguous()
    try:
        return t.view(torch.uint8).numpy()
    except Exception:
        buf = t.untyped_storage()
        return np.frombuffer(buf, dtype=np.uint8)[: t.numel() * t.element_size()].copy()

def deq_fp8(y, s):
    yf = y.detach().cpu().to(torch.float32).numpy()
    sb = s.detach().cpu().view(torch.uint8).numpy().astype(np.int32)
    scale = np.ldexp(1.0, sb - 127).astype(np.float32)  # [M, blocks, 2]
    M, N = yf.shape
    g = np.repeat(scale.reshape(M, -1), 32, axis=1)[:, :N]
    return yf * g

def run_case(M, N, K, dst_type, name):
    dev = "npu:0"
    torch.manual_seed(0)
    x = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
    Hb = hadamard(K).to(dev)
    sign_h_nd = Hb.unsqueeze(0).repeat(N // K, 1, 1).contiguous()

    gq, gs = npu_golden_quant(x, sign_h_nd, K, dst_type=dst_type)
    y, s = torch_npu.npu_rotate_quant(x, sign_h_nd, dst_dtype=dst_type)
    torch.npu.synchronize()

    print(f"\n[{name}] dst={dst_type} M={M} N={N} K={K}")
    print(f"  golden: q={gq.dtype}/{tuple(gq.shape)} scale={gs.dtype}/{tuple(gs.shape)}")
    print(f"  op    : y={y.dtype}/{tuple(y.shape)} scale={s.dtype}/{tuple(s.shape)}")

    ok = True
    if tuple(gq.shape) != tuple(y.shape) or tuple(gs.shape) != tuple(s.shape):
        print("  SHAPE MISMATCH"); return False

    a, b = raw_u8(gq), raw_u8(y)
    neq = int((a != b).sum())
    print(f"  data bytes mismatch: {neq}/{a.size} ({100.0*neq/a.size:.3f}%)")

    sa, sb = raw_u8(gs), raw_u8(s)
    sneq = int((sa != sb).sum())
    print(f"  scale bytes mismatch: {sneq}/{sa.size} ({100.0*sneq/sa.size:.3f}%)")

    if dst_type == torch_npu.float8_e4m3fn:
        dg, dy = deq_fp8(gq, gs), deq_fp8(y, s)
        diff = np.abs(dg - dy)
        ref = np.maximum(np.abs(dg), 1e-6)
        print(f"  dequant max_abs={diff.max():.6g} max_rel={(diff/ref).max():.6g} mean_abs={diff.mean():.6g}")
        # elementwise ULP-ish tolerance: one E4M3 mantissa step at the value magnitude
        bad = int((diff > np.spacing(np.abs(dg).astype(np.float32)) * 1.0001).sum())
        print(f"  elems beyond 1 fp32-spacing of golden dequant: {bad}/{diff.size}")
        ok = (bad == 0)
    else:
        ok = (neq == 0 and sneq == 0)
    print("  RESULT:", "PASS" if ok else "FAIL")
    return ok

results = []
for dt, nm in ((torch_npu.float8_e4m3fn, "fp8"), (torch_npu.float4_e2m1fn_x2, "fp4")):
    for (M, N, K) in ((1024, 2048, 128), (2048, 2048, 64), (102400, 2048, 128)):
        try:
            results.append((f"{nm}_{M}x{N}x{K}", run_case(M, N, K, dt, nm)))
        except Exception as e:
            print(f"\n[{nm} {M}x{N}x{K}] EXCEPTION: {type(e).__name__}: {e}")
            results.append((f"{nm}_{M}x{N}x{K}", False))
print("\n==== SUMMARY ====")
for k, v in results:
    print(k + ": " + ("PASS" if v else "FAIL"))
sys.exit(0 if all(v for _, v in results) else 1)
