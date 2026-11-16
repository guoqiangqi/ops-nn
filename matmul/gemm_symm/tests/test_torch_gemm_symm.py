#!/usr/bin/env python3
"""Call torch.ops.cann_ops_nn.gemm_symm on one small symmetric case."""

import importlib.util
import sys
from pathlib import Path

import torch

MODULE = Path(__file__).resolve().parents[1] / "torch_extension" / "gemm_symm.py"


def load_op():
    if importlib.util.find_spec("cann_ops_nn") is None:
        raise SystemExit("cann_ops_nn is not installed")
    spec = importlib.util.spec_from_file_location("gemm_symm_ext", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return torch.ops.cann_ops_nn.gemm_symm


def main():
    import torch_npu  # noqa: F401

    op = load_op()
    device = "npu:2" if torch.npu.device_count() > 2 else "npu:0"
    torch.npu.set_device(device)
    m, k = 32, 16
    generator = torch.Generator().manual_seed(7)
    x1 = (torch.rand(m, k, generator=generator) * 4 - 2).to(torch.bfloat16)
    scale = torch.where(torch.arange(k) % 2 == 0, 1.0, 2.0).to(torch.bfloat16)
    x2 = (x1.float() * scale.float()).to(torch.bfloat16).transpose(0, 1).contiguous()
    upper = torch.triu((torch.rand(m, m, generator=generator) * 4 - 2).to(torch.bfloat16).float())
    c = (upper + upper.transpose(0, 1) - torch.diag(torch.diagonal(upper))).to(torch.bfloat16)
    alpha, beta = 2.0, 0.5
    golden = alpha * (x1.float() @ x2.float()) + beta * c.float()
    y = op(x1.to(device), x2.to(device), c.to(device), alpha=alpha, beta=beta)
    got = y.cpu().float()
    err = (got - golden).abs().max().item()
    print(f"shape={tuple(y.shape)} max_abs={err:.4g}")
    if not torch.allclose(got, golden, rtol=2e-2, atol=2e-2):
        raise SystemExit("gemm_symm mismatch")
    print("call test passed")


if __name__ == "__main__":
    sys.exit(main())
