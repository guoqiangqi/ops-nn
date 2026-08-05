#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Functional verification: new AscendC operator l2norm_gated can run, output shape/dtype is correct, no NaN.

import sys
import torch

try:
    import xops  # noqa: F401  Registers torch.ops.custom.npu_l2norm_gated
except Exception as e:
    print(f"[ERROR] Failed to import xops extension: {e}", file=sys.stderr)
    sys.exit(2)

FN = torch.ops.custom.npu_l2norm_gated
try:
    FN = FN.default
except Exception:
    pass


def run_case(dtype, M, N, group_size, norm_before_gate, is_rms_norm, has_bias, has_z, device="npu"):
    x = torch.randn(M, N, dtype=dtype, device=device) * 0.5
    w = (torch.randn(N, dtype=dtype, device=device) * 0.1 + 1.0)
    b = torch.randn(N, dtype=dtype, device=device) * 0.01 if has_bias else None
    z = torch.randn(M, N, dtype=dtype, device=device) if has_z else None
    gs = group_size if group_size and group_size > 0 else -1
    y = FN(x, w, b, z, 1e-6, gs, norm_before_gate, is_rms_norm)
    assert y.shape == x.shape, f"shape mismatch {y.shape} != {x.shape}"
    assert y.dtype == x.dtype, f"dtype mismatch {y.dtype} != {x.dtype}"
    assert not torch.isnan(y).any(), "output contains NaN"
    return y


def main():
    device = "npu"
    torch.npu.set_device(0)
    cases = [
        # dtype, M, N, group_size, nbg, rms, bias, z
        # (torch.bfloat16, 73776, 128, -1, True, True, False, True),
        # (torch.bfloat16, 24624, 128, -1, True, True, False, True),
        (torch.bfloat16, 192, 128, -1, True, True, False, True),
        # (torch.bfloat16, 64, 512, -1, True, True, True, True),
        # (torch.bfloat16, 1024, 2048, 512, False, True, False, True),
        # (torch.bfloat16, 1024, 2048, -1, False, False, False, True),   # LayerNorm path
        # (torch.float16, 64, 512, -1, False, True, False, True),
        # (torch.float16, 4096, 8192, -1, False, True, False, True),
        # (torch.bfloat16, 64, 512, -1, False, True, False, False),      # No gate
    ]
    n_pass = 0
    for c in cases:
        tag = f"dtype={str(c[0]):14s} M={c[1]:5d} N={c[2]:5d} gs={c[3]:>4} nbg={int(c[4])} rms={int(c[5])} bias={int(c[6])} z={int(c[7])}"
        try:
            run_case(device=device, *c)
            print(f"{tag}  PASS")
            n_pass += 1
        except Exception as e:
            print(f"{tag}  FAIL  {e}")
    print(f"\nfunctional: {n_pass}/{len(cases)} passed")
    sys.exit(0 if n_pass == len(cases) else 1)


if __name__ == "__main__":
    main()
