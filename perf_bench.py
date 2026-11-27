import os
import sys

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, "test")
from _samples_path import load_sample


def quantize_mx_per_k(w):
    MX_GROUP, MX_HEADROOM, MX_E4M3_MAX = 32, 8, 448.0
    m, k = w.shape
    groups = k // MX_GROUP
    wb = w.float().view(m, groups, MX_GROUP)
    amax = wb.abs().amax(dim=2)
    exp = torch.floor(torch.log2(amax.clamp_min(2.0 ** -126))) - MX_HEADROOM
    exp = exp.clamp(min=-127, max=127)
    scale = (2.0 ** exp).unsqueeze(-1)
    payload = (wb / scale).clamp(-MX_E4M3_MAX, MX_E4M3_MAX).to(torch.float8_e4m3fn).view(m, k)
    scale_byte = (exp + 127).round().clamp(0, 254).to(torch.uint8)
    return payload, scale_byte.view(m, groups // 2, 2)


def timed(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters  # us


def bench(seq, heads, device, iters=50, warmup=10):
    D, H = 128, 7168
    tokens = seq
    width = heads * D
    gen = torch.Generator().manual_seed(20261117)

    def rand(shape, amp=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen) * amp).to(device=device, dtype=dtype)

    x = rand((tokens, H), 0.6)
    qkv_nz = torch_npu.npu_format_cast(rand((3 * width, H), H ** -0.5), 29)
    fa_nz = torch_npu.npu_format_cast(rand((D, H), H ** -0.5), 29)
    fb_nz = torch_npu.npu_format_cast(rand((width, D), D ** -0.5), 29)
    beta_nz = torch_npu.npu_format_cast(rand((heads, H), H ** -0.5), 29)
    conv_weight = rand((4, 3 * width), 0.2)
    cache_length = 10
    state = rand((2, cache_length, 3 * width), 0.1)
    A_log = torch.linspace(-1, 0.5, heads, dtype=torch.float32, device=device)
    dt_bias = rand((heads, D), 0.3, torch.float32)
    indices = torch.tensor([1], dtype=torch.int32, device=device)
    initial = torch.tensor([0], dtype=torch.int32, device=device)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)

    module = load_sample("kda_prolog/kda_prolog.py")
    meta_module = load_sample("kda_prolog/kda_prolog_metadata.py")
    metadata = meta_module.kda_prolog_metadata(x, qkv_nz, state, indices, cu, initial)

    qkv_cpu = rand((3 * width, H), H ** -0.5).cpu()
    payload, scale = quantize_mx_per_k(qkv_cpu.contiguous())
    qkv_mx = payload.to(device).contiguous()
    qkv_scale = scale.to(device).contiguous()

    def run_prolog():
        module.kda_prolog(
            x, qkv_mx, fa_nz, fb_nz, beta_nz, conv_weight, state,
            A_log, dt_bias, metadata,
            cache_indices=indices, cu_seqlens=cu, initial_state_mode=initial,
            lower_bound=-5.0, qkv_projection_weight_mxscale=qkv_scale,
        )

    def run_four_matmul():
        y_qkv = x @ qkv_nz.t()
        y_fa = x @ fa_nz.t()
        y_g = y_fa @ fb_nz.t()
        y_beta = x @ beta_nz.t()

    prolog_us = timed(run_prolog, iters, warmup)
    matmul_us = timed(run_four_matmul, iters, warmup)

    # 也分别测 4 个 Matmul 的耗时（用于诊断）。
    def m_qkv():
        return x @ qkv_nz.t()

    def m_fa():
        return x @ fa_nz.t()

    def m_fb():
        return (x @ fa_nz.t()) @ fb_nz.t()

    def m_beta():
        return x @ beta_nz.t()

    t_qkv = timed(m_qkv, iters, warmup)
    t_fa = timed(m_fa, iters, warmup)
    t_fb = timed(m_fb, iters, warmup)
    t_beta = timed(m_beta, iters, warmup)

    print(f"seq={seq} heads={heads}: kda_prolog(MXFP8)={prolog_us:.1f}us | "
          f"4xMatmul={matmul_us:.1f}us (qkv {t_qkv:.1f} + fa {t_fa:.1f} + fb {t_fb:.1f} + beta {t_beta:.1f}) "
          f"| ratio {prolog_us/matmul_us:.2f}")
    return prolog_us, matmul_us


if __name__ == "__main__":
    torch.npu.set_device("npu:0")
    shapes = [(129, 6), (2048, 12), (8192, 12), (8192, 96)]
    for seq, heads in shapes:
        try:
            bench(seq, heads, "npu:0")
        except Exception as e:
            print(f"seq={seq} heads={heads} FAILED: {e}")