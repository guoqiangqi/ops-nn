#!/usr/bin/env python3
"""Verify aclnnHadamardDynamicQuantV3 against npu_golden_quant from rotate_quant/tests/rq_verify.py."""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch_npu

RQ_VERIFY = "/home/l00829856/ops-nn/matmul/rotate_quant/tests/rq_verify.py"


def load_golden_helpers():
    with open(RQ_VERIFY, "r", encoding="utf-8") as f:
        src = f.read()
    # 只加载工具函数，忽略rq_verify.py底部的自测执行逻辑
    prefix = src.split("results = []")[0]
    namespace = {}
    exec(compile(prefix, RQ_VERIFY, "exec"), namespace)
    return namespace["npu_golden_quant"], namespace["hadamard"], namespace["raw_u8"]


def raw_bytes(t):
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def run_case(runner, device, M, N, K, dst_type, dst_name, is_sign_h_nz):
    npu_golden_quant, hadamard, raw_u8 = load_golden_helpers()

    torch.manual_seed(0)
    x = torch.randn(M, N, dtype=torch.bfloat16, device="npu:0")
    h = hadamard(K).to("npu:0")
    sign_h_nd = h.unsqueeze(0).repeat(N // K, 1, 1).contiguous()
    if is_sign_h_nz:
        # 参考实现: npu_format_cast(sign_h_nd, 29).permute(0, 2, 1, 3, 4).contiguous()
        sign_h_input = sign_h_nd.view(N // K, K // 16, 16, K // 16, 16).permute(0, 3, 1, 2, 4).contiguous()
    else:
        sign_h_input = sign_h_nd
    gq, gs = npu_golden_quant(x, sign_h_nd, K, dst_type=dst_type)
    torch.npu.synchronize()

    with tempfile.TemporaryDirectory(prefix="hdq_v3_") as tmp:
        x_bin = os.path.join(tmp, "x.bin")
        h_bin = os.path.join(tmp, "sign_h.bin")
        y_bin = os.path.join(tmp, "y.bin")
        s_bin = os.path.join(tmp, "scale.bin")
        with open(x_bin, "wb") as f:
            f.write(raw_bytes(x))
        with open(h_bin, "wb") as f:
            f.write(raw_bytes(sign_h_input))

        dst_int = 36 if dst_type == torch_npu.float8_e4m3fn else 40  # ge::DT_FLOAT8_E4M3FN / DT_FLOAT4_E2M1
        cmd = [runner, x_bin, h_bin, y_bin, s_bin, str(M), str(N), str(K), str(dst_int),
               "1" if is_sign_h_nz else "0", str(device)]
        subprocess.run(cmd, check=True)

        y = np.fromfile(y_bin, dtype=np.uint8)
        s = np.fromfile(s_bin, dtype=np.uint8)

    gy = raw_u8(gq).reshape(-1)
    gsn = raw_u8(gs).reshape(-1)

    print(f"\n[{'NZ' if is_sign_h_nz else 'ND'} {dst_name} M={M} N={N} K={K}]")
    print(f"  golden y bytes={gy.size} scale bytes={gsn.size}; op y bytes={y.size} scale bytes={s.size}")
    ok = True
    if gy.size != y.size or gsn.size != s.size:
        print("  BYTE SIZE MISMATCH")
        return False
    y_neq = int((gy != y).sum())
    s_neq = int((gsn != s).sum())
    print(f"  y mismatch: {y_neq}/{gy.size} ({100.0 * y_neq / gy.size:.4f}%)")
    print(f"  scale mismatch: {s_neq}/{gsn.size} ({100.0 * s_neq / gsn.size:.4f}%)")
    ok = (y_neq == 0 and s_neq == 0)
    if dst_type == torch_npu.float8_e4m3fn:
        g_diff = np.abs(y.astype(np.int16) - gy.astype(np.int16))
        print(f"  y byte max diff: {int(g_diff.max())}, elems beyond 1 byte-step: {int((g_diff > 1).sum())}")
        ok = ok and int((g_diff > 1).sum()) == 0
    print("  RESULT:", "PASS" if ok else "FAIL")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hdq_v3_runner"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cases", default="1024,2048,128;2048,2048,64")
    args = parser.parse_args()

    results = []
    for case in args.cases.split(";"):
        M, N, K = (int(v) for v in case.split(","))
        for is_sign_h_nz in (False, True):
            for dst_type, name in ((torch_npu.float8_e4m3fn, "fp8"), (torch_npu.float4_e2m1fn_x2, "fp4")):
                tag = f"{name}_{M}x{N}x{K}_{'nz' if is_sign_h_nz else 'nd'}"
                try:
                    results.append((tag, run_case(args.runner, args.device, M, N, K, dst_type, name, is_sign_h_nz)))
                except Exception as exc:  # noqa: BLE001
                    print(f"\n[{tag}] EXCEPTION: {type(exc).__name__}: {exc}")
                    results.append((tag, False))
    print("\n==== SUMMARY ====")
    for name, ok in results:
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if all(ok for _, ok in results) else 1)


if __name__ == "__main__":
    main()
