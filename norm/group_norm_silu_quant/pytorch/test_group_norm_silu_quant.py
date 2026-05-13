#!/usr/bin/env python3
import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPT_DIR)))
os.environ.setdefault('ASCEND_CUSTOM_OPP_PATH',
                      os.path.join(_PROJECT_ROOT, 'build_out', 'install', 'packages', 'vendors'))

import torch
import torch_npu

torch.ops.load_library(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "libcustom_ops_gnsq.so"))

print("=== Test group_norm_silu_quant ===")

N, C, H, W = 2, 32, 8, 8
num_groups = 8

for dtype in [torch.float16, torch.bfloat16]:
    print(f"\n--- dtype={dtype} ---")
    x = torch.randn(N, C, H, W, dtype=dtype, device='npu:0')
    gamma = torch.ones(C, dtype=dtype, device='npu:0')
    beta = torch.zeros(C, dtype=dtype, device='npu:0')
    quant_scale = torch.tensor([0.01], dtype=torch.float32, device='npu:0')
    print(1111111111)
    out, mean_out, rstd_out = torch.ops.custom_ops.group_norm_silu_quant(
        x, gamma, beta, quant_scale,
        num_groups=num_groups, eps=1e-5, activate_silu=True
    )
    print(22222222222)

    print(f"  out: shape={out.shape}, dtype={out.dtype}")
    print(f"  mean_out: shape={mean_out.shape}, dtype={mean_out.dtype}")
    print(f"  rstd_out: shape={rstd_out.shape}, dtype={rstd_out.dtype}")
    print(f"  out sample: {out.flatten()[:10].cpu()}")

print("\n=== All tests passed! ===")
