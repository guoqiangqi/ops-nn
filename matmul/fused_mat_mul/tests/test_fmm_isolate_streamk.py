#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isolation test: confirm the crash is specific to the StreamK AIV path,
not an environment/general-path issue.

  - small_shape: small enough to NOT enter StreamK (totalMN small) -> must PASS
  - train_3: the StreamK case -> must crash (reproduce)
"""

import os
import sys
import time

import numpy as np
import torch

os.environ.setdefault("LD_LIBRARY_PATH", "")
_VENDOR_LIB = "/usr/local/Ascend/cann-9.2.0/opp/vendors/custom_nn/op_api/lib"
if _VENDOR_LIB not in os.environ["LD_LIBRARY_PATH"]:
    os.environ["LD_LIBRARY_PATH"] = _VENDOR_LIB + ":" + os.environ["LD_LIBRARY_PATH"]

import torch_npu  # noqa: E402

DEVICE = "npu:0"


def torch_fused_matmul_core(x1, x2, x3=None, *, fused_op_type="", out_dtype):
    x1f = x1.to(torch.float32)
    x2f = x2.to(torch.float32)
    mm = torch.matmul(x1f, x2f)
    if fused_op_type == "add":
        mm = mm.to(out_dtype) + x3.to(out_dtype)
    elif fused_op_type == "mul":
        mm = mm.to(out_dtype) * x3.to(out_dtype)
    return mm.to(out_dtype)


def run_case(name, M, N, K, fused, seed=42):
    dt = torch.bfloat16
    print(f"\n[{name}] M={M} N={N} K={K} fused={fused}")
    torch.manual_seed(seed)
    sigma = 0.02
    x1 = (torch.randn(M, K) * sigma).to(dt)
    x2 = (torch.randn(K, N) * sigma).to(dt)
    x3 = (torch.randn(M, N) * sigma).to(dt)

    try:
        torch.npu.synchronize()
        t0 = time.time()
        y = torch_npu.npu_fused_matmul(
            x1.to(DEVICE), x2.to(DEVICE), x3=x3.to(DEVICE), fused_op_type=fused)
        torch.npu.synchronize()
        elapsed = time.time() - t0
        y = y.cpu()
    except Exception as e:
        msg = repr(e)
        # extract key part
        key = ""
        for line in msg.split("\\n"):
            if "EZ9999" in line or "EE9999" in line or "aicore" in line.lower() or "error code" in line:
                key += line.strip()[:150] + " | "
        print(f"  CRASH: {key[:400] if key else msg[:300]}")
        return {"name": name, "crash": True}

    # golden
    g = torch_fused_matmul_core(x1, x2, x3=x3, fused_op_type=fused, out_dtype=dt)
    yn = y.to(torch.float32)
    gf = g.to(torch.float32)
    diff = (yn - gf).abs()
    ac = torch.allclose(yn, gf, atol=1e-3, rtol=1e-3)
    ac2 = torch.allclose(yn, gf, atol=1e-2, rtol=1e-2)
    print(f"  OK elapsed={elapsed:.3f}s mean={yn.mean():.6f} golden_mean={gf.mean():.6f} "
          f"max_diff={diff.max():.4e} ac_1e-3={ac} ac_1e-2={ac2} "
          f"frac0={(yn==0).float().mean():.4f}")
    return {"name": name, "crash": False, "mean": yn.mean().item(),
            "max_diff": diff.max().item(), "ac_1e-3": ac}


def main():
    torch.npu.set_device(0)
    _ = torch.zeros(1, device=DEVICE)
    print(f"[env] device alive: {torch.npu.get_device_name(0)}")

    # 1. small shape: should NOT enter StreamK -> must pass (proves env OK)
    #    totalMN = 1*1 = 1, tiny K -> goes through normal non-StreamK path
    r_small = run_case("small_non_streamk", 128, 128, 128, "mul")

    # 2. train_3 again: confirm stable reproduction of the AIV crash
    r_train3 = run_case("train_3_streamk", 512, 10240, 4096, "mul")

    print("\n=== ISOLATION SUMMARY ===")
    for r in [r_small, r_train3]:
        if r["crash"]:
            print(f"  {r['name']:<25} CRASH")
        else:
            print(f"  {r['name']:<25} PASS  mean={r.get('mean',0):.6f} "
                  f"max_diff={r.get('max_diff',0):.2e} ac_1e-3={r.get('ac_1e-3')}")

    if not r_small["crash"] and r_train3["crash"]:
        print("\n>>> VERDICT: Environment & non-StreamK path are HEALTHY. "
              "Crash is ISOLATED to the Mix StreamK AIV path (tilingKey 301993985).")
    elif r_small["crash"]:
        print("\n>>> VERDICT: Even small/non-StreamK shape crashes -> "
              "broader environment/build issue, not specific to StreamK AIV.")
    else:
        print("\n>>> VERDICT: Both passed -> crash was transient.")


if __name__ == "__main__":
    main()
