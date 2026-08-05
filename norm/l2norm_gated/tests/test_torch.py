#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# l2norm_gated functional + accuracy test (torch_npu API)
# dependency: cann_ops_nn install is done (pip install dist/cann_ops_nn-1.0.0-*.whl)
#       + custom_nn vendor install is done (source set_env.bash)
# source set_env.bash && python3 test_torch.py
# ---------------------------------------------------------------------------
import torch
import torch_npu
import cann_ops_nn

torch.npu.set_device(0)


def q(t):
    """Input is already fp16/bf16 (NPU), .float() gives its quantized value (fp32), no need to re-quantize."""
    return t.float()


def golden_l2norm_gated(x, w, b, z, eps, group_size, norm_before_gate, is_rms_norm):
    """Faithfully replicates the operator semantics (RMS/LayerNorm + gate + bias), using quantized input."""
    xq, wq = q(x), q(w)
    N = xq.shape[-1]
    gs = group_size if group_size and group_size > 0 else N
    gate = None
    if z is not None:
        gate = q(z) * torch.sigmoid(q(z))
    if gate is not None and not norm_before_gate:      # pre-gate
        xq = xq * gate
    xg = xq.reshape(-1, gs)
    if is_rms_norm:
        var = xg.pow(2).mean(dim=-1, keepdim=True)
        rstd = 1.0 / torch.sqrt(var + eps)
        xhat = xg * rstd
    else:
        mean = xg.mean(dim=-1, keepdim=True)
        var = ((xg - mean).pow(2)).mean(dim=-1, keepdim=True)
        rstd = 1.0 / torch.sqrt(var + eps)
        xhat = (xg - mean) * rstd
    y = xhat.reshape_as(xq) * wq
    if b is not None:                                  # + bias
        y = y + q(b)
    if gate is not None and norm_before_gate:          # post-gate
        y = y * gate
    return y


def run_case(dtype, M, N, group_size, norm_before_gate, is_rms_norm, has_bias, has_z):
    # Small-magnitude deterministic inputs (matching C++ aclnn example), controlling bf16 quantization noise at ~1.6e-2
    i = torch.arange(M * N, dtype=torch.float32)
    x = (0.5 * torch.sin(i).reshape(M, N)).to(dtype).npu()
    w = (0.1 * (torch.arange(N, dtype=torch.float32) % 7) + 1.0).to(dtype).npu()
    b = None
    z = torch.cos(i).reshape(M, N).to(dtype).npu() if has_z else None

    y = cann_ops_nn.l2norm_gated(
        x, w, bias=b, z=z, eps=1e-6,
        group_size=group_size, norm_before_gate=norm_before_gate, is_rms_norm=is_rms_norm,
    )
    # Functional check
    assert y.shape == x.shape, f"shape mismatch {tuple(y.shape)} != {tuple(x.shape)}"
    assert y.dtype == x.dtype, f"dtype mismatch {y.dtype} != {x.dtype}"
    assert not torch.isnan(y).any(), "output contains NaN"

    # Accuracy check (bf16 realistic threshold 2e-2, ~1.6e-2 for small-magnitude inputs)
    golden = golden_l2norm_gated(x, w, b, z, 1e-6, group_size, norm_before_gate, is_rms_norm)
    max_abs = (y.float().cpu() - golden.cpu()).abs().max().item()
    ok = max_abs <= 2e-2
    return ok, max_abs


def main():
    cases = [
        # (dtype, M, N, group_size, nbg, rms, bias, z)
        # Note: Branch A (M<=4096, tilingKey=1) is compile-time specialized, only supports RMS+pre-gate+hasZ+no-bias;
        #       non-default flag combinations must use M>4096 (Branch B, runtime flags fully supported).
        (torch.bfloat16, 128, 128, -1, True, True, False, True),
        (torch.bfloat16, 255, 128, -1, True, True, False, True),
        (torch.bfloat16, 511, 128, -1, True, True, False, True),
        (torch.bfloat16, 1024, 128, -1, True, True, False, True),
        (torch.bfloat16, 2048, 128, -1, True, True, False, True),
        (torch.bfloat16, 4096, 128, -1, True, True, False, True),
        (torch.bfloat16, 8192, 128, -1, True, True, False, True),
        (torch.bfloat16, 16144, 128, -1, True, True, False, True),
        (torch.bfloat16, 18444, 128, -1, True, True, False, True),
        (torch.bfloat16, 24624, 128, -1, True, True, False, True),
        (torch.bfloat16, 73776, 128, -1, True, True, False, True),
    ]
    n_pass = 0
    for dtype, M, N, gs, nbg, rms, bias, z in cases:
        tag = (f"dtype={str(dtype):14s} M={M:5d} N={N:4d} gs={gs} "
               f"nbg={int(nbg)} rms={int(rms)} bias={int(bias)} z={int(z)}")
        try:
            ok, max_abs = run_case(dtype, M, N, gs, nbg, rms, bias, z)
            print(f"{tag}  max_abs={max_abs:.4e}  {'PASS' if ok else 'FAIL'}")
            n_pass += 1 if ok else 0
        except Exception as e:
            print(f"{tag}  ERROR {e}")
    print(f"\nResult: {n_pass}/{len(cases)} passed")
    return 0 if n_pass == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())