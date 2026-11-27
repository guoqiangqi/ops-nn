#!/usr/bin/env python3
"""K3.1 KDA prefill 调用示例（MXFP8 A8W8）：原版 FlashKDA 对比 KDA Prolog + ChunkFlashKDA。

与 ``k31_prefile_example.py`` 相同，但 QKV 投影走 MXFP8 全量路径：``--mx`` 打开后，
``qkv_weight`` 被离线量化为 E4M3 载荷 + E8M0 逐块 scale（out-major [out,in]），KDA
Prolog 在核内对 hidden state X 动态量化后做 MX 矩阵乘；原版参考仍用 BF16 权重，
验证解码精度。默认（不传 --mx）退化为原版 BF16 路径。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import accumulate
import json
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

HIDDEN, HEAD_DIM, CONV_TAPS = 7168, 128, 4
Q_SCALE = HEAD_DIM**-0.5
MX_GROUP = 32
MX_HEADROOM = 8
MX_E4M3_MAX = 448.0


def quantize_mx_per_k(w):
    """Quantize a [M,K] BF16 matrix to MXFP8 (E4M3 + per-32 E8M0 scale)."""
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


@dataclass
class PrefillInputs:
    """Packed TND 的单个 TP 分片；四个矩阵权重是 [out,in] 的 BF16 NZ。

    ``qkv_weight`` 始终是 BF16 [out,in] NZ（metadata 推断 heads + 原版参考）。
    ``--mx`` 打开时，``qkv_weight_mx``/``qkv_weight_mxscale`` 分别是 MXFP8 的
    E4M3 [out,in] 载荷与 uint8 [out,in//64,2] scale；否则二者为 None。
    """
    hidden: Tensor
    qkv_weight: Tensor
    f_a_weight: Tensor
    f_b_weight: Tensor
    beta_weight: Tensor
    conv_weight: Tensor
    conv_cache: Tensor
    a_log: Tensor
    dt_bias: Tensor
    conv_slots: Tensor
    conv_has_history: Tensor
    cu_seqlens: Tensor
    initial_state: Tensor
    qkv_weight_mx: Tensor | None = None
    qkv_weight_mxscale: Tensor | None = None


def check_metadata(metadata, status_index, label):
    status = int(metadata[status_index].item())
    if status != 0:
        raise RuntimeError(f"{label} metadata status={status}")


def selected_template(metadata, index):
    value = int(metadata[index].item())
    return {1: "staged", 2: "persistent", 3: "warped"}.get(value, f"unknown({value})")


def _recipe_conv_torch(qkv, conv_weight, conv_cache, conv_slots, cu_seqlens, conv_has_history):
    import torch
    import torch.nn.functional as F

    state_len = conv_cache.shape[1]
    history_len = CONV_TAPS - 1
    history_offset = state_len - history_len
    bounds = cu_seqlens.tolist()
    mixed = torch.empty_like(qkv)
    for request, (begin, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        length = end - begin
        if length == 0:
            continue
        slot = int(conv_slots[request])
        has_initial = int(conv_has_history[request])
        history = (conv_cache[slot, history_offset:history_offset + history_len].clone()
                   if slot > 0 and has_initial
                   else torch.zeros((history_len, qkv.shape[1]), dtype=qkv.dtype, device=qkv.device))
        padded = torch.cat((history, qkv[begin:end]), dim=0).float()
        weight = conv_weight.float()
        accumulator = torch.zeros((length, qkv.shape[1]), dtype=torch.float32, device=qkv.device)
        for tap in range(CONV_TAPS):
            accumulator = accumulator + padded[tap:tap + length] * weight[tap]
        mixed[begin:end] = F.silu(accumulator).to(qkv.dtype)
        if slot > 0:
            combined = torch.cat([conv_cache[slot].clone(), qkv[begin:end]], dim=0)
            conv_cache[slot] = combined[-state_len:]
    return mixed


def original_prefill(data: PrefillInputs, lower_bound: float, routes=None):
    """Recipe 非 CP 的原版前端，加 _8 仓的 samples/flash_kda。MXFP8 参考仍走 BF16。"""
    import torch
    import cann_ops_transformer.ops  # noqa: F401
    from samples.flash_kda.flash_kda import flash_kda
    from samples.flash_kda.flash_kda_metadata import HEADER_STATUS, HEADER_TEMPLATE, flash_kda_metadata

    x = data.hidden
    conv_cache = data.conv_cache.clone()
    initial = data.initial_state.clone()

    qkv = x @ data.qkv_weight.t()
    raw_gate = ((x @ data.f_a_weight.t()) @ data.f_b_weight.t()).reshape(-1, data.a_log.numel(), HEAD_DIM).contiguous()
    raw_beta = (x @ data.beta_weight.t()).contiguous()
    conv_backend = "network"
    try:
        mixed = torch.ops.cann_ops_transformer.causal_conv1d_fn(
            x=qkv, conv_states=conv_cache, cache_indices=data.conv_slots,
            weight=data.conv_weight, bias=None, query_start_loc=data.cu_seqlens,
            has_initial_state=data.conv_has_history,
        )
    except RuntimeError:
        conv_backend = "torch-fallback"
        mixed = _recipe_conv_torch(qkv, data.conv_weight, conv_cache,
                                   data.conv_slots, data.cu_seqlens, data.conv_has_history)
    if routes is not None:
        routes["original_conv_backend"] = conv_backend
    heads = data.a_log.numel()
    q, k, v = (
        part.reshape(-1, heads, HEAD_DIM).contiguous()
        for part in mixed.split(heads * HEAD_DIM, dim=-1)
    )
    metadata = flash_kda_metadata(q, v, initial, layout_qkv="TND", cu_seqlens=data.cu_seqlens)
    check_metadata(metadata, HEADER_STATUS, "FlashKDA")
    if routes is not None:
        routes["original"] = selected_template(metadata, HEADER_TEMPLATE)
    output, final_state = flash_kda(
        q, k, v, g=raw_gate, beta=raw_beta, scale=Q_SCALE,
        initial_state=initial, A_log=data.a_log, dt_bias=data.dt_bias,
        lower_bound=lower_bound, layout_qkv="TND", metadata=metadata,
    )
    return output, final_state, conv_cache


def prolog_prefill(data: PrefillInputs, lower_bound: float, chunk_size: int, routes=None):
    """以当前 _8 的预处理输出契约调用 ChunkFlashKDA。

    ``data.qkv_weight_mxscale`` 非空时，QKV 走 MXFP8 A8W8 路径：载荷
    ``qkv_weight_mx``（E4M3 [out,in]）+ scale 传入 ``kda_prolog``；metadata 仍用
    BF16 的 ``qkv_weight`` 推断调度参数。
    """
    from samples.chunk_flash_kda.chunk_flash_kda import chunk_flash_kda
    from samples.chunk_flash_kda.chunk_flash_kda_metadata import (
        HEADER_STATUS as CHUNK_STATUS,
        HEADER_TEMPLATE as CHUNK_TEMPLATE,
        chunk_flash_kda_metadata,
    )
    from samples.kda_prolog.kda_prolog import kda_prolog
    from samples.kda_prolog.kda_prolog_metadata import (
        HEADER_STATUS as PROLOG_STATUS,
        kda_prolog_metadata,
    )

    conv_cache = data.conv_cache.clone()
    initial = data.initial_state.clone()
    prolog_metadata = kda_prolog_metadata(
        data.hidden, data.qkv_weight, conv_cache, data.conv_slots, data.cu_seqlens,
        data.conv_has_history,
    )
    check_metadata(prolog_metadata, PROLOG_STATUS, "KDA Prolog")
    qkv = data.qkv_weight
    mx_kwargs = {}
    if data.qkv_weight_mxscale is not None:
        qkv = data.qkv_weight_mx
        mx_kwargs["qkv_projection_weight_mxscale"] = data.qkv_weight_mxscale
    q, k, v, gate_prefix, beta, conv_cache = kda_prolog(
        data.hidden, qkv, data.f_a_weight, data.f_b_weight,
        data.beta_weight, data.conv_weight, conv_cache, data.a_log, data.dt_bias,
        prolog_metadata,
        cache_indices=data.conv_slots, cu_seqlens=data.cu_seqlens,
        initial_state_mode=data.conv_has_history, lower_bound=lower_bound,
        **mx_kwargs,
    )
    metadata = chunk_flash_kda_metadata(
        q, v, initial, layout_qkv="TND", cu_seqlens=data.cu_seqlens, chunk_size=chunk_size,
    )
    check_metadata(metadata, CHUNK_STATUS, "ChunkFlashKDA")
    if routes is not None:
        routes["candidate"] = selected_template(metadata, CHUNK_TEMPLATE)
    output, final_state = chunk_flash_kda(
        q, k, v, gate_prefix, beta, initial, layout_qkv="TND",
        metadata=metadata, scale=Q_SCALE, chunk_size=chunk_size,
    )
    return output, final_state, conv_cache


def make_inputs(lengths, heads, device, seed, continuation, conv_cache_rows=10, mx=False):
    import torch
    import torch_npu

    rng = torch.Generator().manual_seed(seed)
    batch, width = len(lengths), heads * HEAD_DIM

    def rand(shape, amplitude=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=rng) * amplitude).to(device=device, dtype=dtype)

    def nz(shape, amplitude):
        return torch_npu.npu_format_cast(rand(shape, amplitude), 29)

    history = [int(continuation and (batch == 1 or i % 2 == 0)) for i in range(batch)]
    initial = rand((batch, heads, HEAD_DIM, HEAD_DIM), 0.03, torch.float32)
    initial *= torch.tensor(history, dtype=torch.float32, device=device).reshape(batch, 1, 1, 1)
    qkv_bf16 = rand((3 * width, HIDDEN), HIDDEN**-0.5)
    qkv_weight = torch_npu.npu_format_cast(qkv_bf16, 29)
    qkv_weight_mx = None
    qkv_weight_mxscale = None
    if mx:
        payload, scale = quantize_mx_per_k(qkv_bf16.detach().cpu().contiguous())
        qkv_weight_mx = payload.to(device).contiguous()
        qkv_weight_mxscale = scale.to(device).contiguous()
    return PrefillInputs(
        hidden=rand((sum(lengths), HIDDEN), 0.6),
        qkv_weight=qkv_weight,
        f_a_weight=nz((HEAD_DIM, HIDDEN), HIDDEN**-0.5),
        f_b_weight=nz((width, HEAD_DIM), HEAD_DIM**-0.5),
        beta_weight=nz((heads, HIDDEN), HIDDEN**-0.5),
        conv_weight=rand((CONV_TAPS, 3 * width), 0.2),
        conv_cache=rand((2 * batch + 2, 10, 3 * width), 0.1)[:, :conv_cache_rows].contiguous(),
        a_log=torch.linspace(-1.0, 0.5, heads, dtype=torch.float32, device=device),
        dt_bias=rand((heads, HEAD_DIM), 0.3, torch.float32),
        conv_slots=torch.tensor(list(range(2 * batch, 0, -2)), dtype=torch.int32, device=device),
        conv_has_history=torch.tensor(history, dtype=torch.int32, device=device),
        cu_seqlens=torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=device),
        initial_state=initial,
        qkv_weight_mx=qkv_weight_mx,
        qkv_weight_mxscale=qkv_weight_mxscale,
    )


def compare(name, actual, original, atol, rtol):
    import torch

    actual, original = actual.detach().cpu(), original.detach().cpu()
    result = {"tensor": name, "shape": list(actual.shape), "dtype": str(actual.dtype)}
    if actual.shape != original.shape or actual.dtype != original.dtype:
        return dict(result, passed=False, original_shape=list(original.shape), original_dtype=str(original.dtype))
    a, ref = actual.float(), original.float()
    finite = a.isfinite() & ref.isfinite()
    delta = (a[finite] - ref[finite]).abs()
    bad = int((~torch.isclose(a, ref, atol=atol, rtol=rtol) | ~finite).sum())
    return dict(
        result, passed=bad == 0, exact_values=torch.equal(actual, original),
        max_abs=float(delta.max()) if delta.numel() else None, out_of_tolerance=bad,
        original_nonfinite=int((~ref.isfinite()).sum()), candidate_nonfinite=int((~a.isfinite()).sum()),
    )


def check_cache_regions(data, actual, original, atol, rtol):
    import torch

    actual, original = actual.detach().cpu(), original.detach().cpu()
    before = data.conv_cache.detach().cpu()
    slots = data.conv_slots.detach().cpu().long()
    unused = torch.ones(before.shape[0], dtype=torch.bool)
    unused[slots] = False
    original_active, actual_active = original[slots], actual[slots]
    history = CONV_TAPS - 1
    report = {
        "active_history": compare("active_history", actual_active[:, -history:],
                                  original_active[:, -history:], atol, rtol),
        "inactive_slots": compare("inactive_slots", actual[unused], original[unused], atol, rtol),
    }
    if before.shape[1] > history:
        report["active_reserved"] = compare("active_reserved", actual_active[:, :-history],
                                            original_active[:, :-history], atol, rtol)
    report["changed_elements_per_active_row"] = {
        name: (cache != before[slots]).sum(dim=-1).tolist()
        for name, cache in (("original", original_active), ("candidate", actual_active))
    }
    return report


def measure(data, lower_bound, chunk_size, atol, rtol):
    import torch

    routes = {}
    with torch.inference_mode():
        original = original_prefill(data, lower_bound, routes)
        candidate = prolog_prefill(data, lower_bound, chunk_size, routes)
        torch.npu.synchronize()
        checks = [
            compare(name, actual, ref, atol, rtol)
            for name, actual, ref in zip(
                ("output", "final_state", "conv_cache"), candidate, original, strict=True,
            )
        ]
        cache_regions = check_cache_regions(data, candidate[2], original[2], atol, rtol)
    return dict(
        passed=all(check["passed"] for check in checks), checks=checks, routes=routes,
        conv_cache_rows=data.conv_cache.shape[1], conv_cache_shape=list(data.conv_cache.shape),
        cache_regions=cache_regions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsl-root", required=True, type=Path, help="cannbot-dsl_8 checkout")
    parser.add_argument("--lengths", type=int, nargs="+", default=[129, 65])
    parser.add_argument("--heads", type=int, default=6, help="每卡的头数")
    parser.add_argument("--chunk-size", type=int, choices=(64,), default=64)
    parser.add_argument("--lower-bound", type=float, default=-5.0)
    parser.add_argument("--conv-cache-rows", type=int, choices=(3, 10), default=10)
    parser.add_argument("--continuation", action="store_true")
    parser.add_argument("--mx", action="store_true",
                        help="QKV 走 A8W8 MXFP8 动态量化路径（原版参考仍为 BF16）")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--atol", type=float, default=0.005)
    parser.add_argument("--rtol", type=float, default=0.005)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if min(args.lengths) <= 0 or not 2 <= args.heads <= 96:
        parser.error("需要非零序列长度和 2 至 96 个本地头")
    if not -5 <= args.lower_bound <= 0 or not all(0 <= tol < float("inf") for tol in (args.atol, args.rtol)):
        parser.error("lower_bound 必须在 [-5,0]，精度阈值必须有限且非负")

    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch
    import torch_npu  # noqa: F401

    root = args.dsl_root.resolve(strict=True)
    if not (root / "samples/flash_kda/flash_kda.py").is_file():
        parser.error("--dsl-root 应指向含 samples/flash_kda 的 _8 仓库根目录")
    sys.path.insert(0, str(root))
    device = f"npu:{args.device}"
    torch.npu.set_device(device)
    with torch.inference_mode():
        data = make_inputs(args.lengths, args.heads, device, args.seed, args.continuation,
                           args.conv_cache_rows, mx=args.mx)

    result = dict(
        reference="Recipe K3.1 non-CP prefill KDA with samples/flash_kda",
        candidate="KDA Prolog + ChunkFlashKDA", lengths=args.lengths, heads=args.heads,
        qkv="mxfp8" if args.mx else "bf16", chunk_size=args.chunk_size, lower_bound=args.lower_bound,
        continuation=args.continuation, seed=args.seed, atol=args.atol, rtol=args.rtol,
        **measure(data, args.lower_bound, args.chunk_size, args.atol, args.rtol),
    )
    summary = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    print(summary)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(summary + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())