#!/usr/bin/env python3
"""K3.1 KDA prefill 调用示例：原版 FlashKDA 对比 KDA Prolog + ChunkFlashKDA。"""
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
# True after the first successful causal_conv1d_fn load, False once the JIT build
# fails (then all cases use the FP32 torch fallback). None = not tried yet.
_NETWORK_CONV_OK = None


@dataclass
class PrefillInputs:
    """Packed TND 的单个 TP 分片；四个矩阵权重是 [in,out] 的 BF16 NZ。"""
    hidden: Tensor
    qkv_weight: Tensor
    f_a_weight: Tensor
    f_b_weight: Tensor
    beta_weight: Tensor
    conv_weight: Tensor          # BF16 [4, 3 * N * D]，Recipe 预排后的权重
    conv_cache: Tensor           # BF16 [pool, 3 + next_n, 3 * N * D]
    a_log: Tensor                # FP32 [N]
    dt_bias: Tensor              # FP32 [N,D]
    conv_slots: Tensor           # int32 [B]
    conv_has_history: Tensor     # int32 [B]
    cu_seqlens: Tensor           # int32 [B+1]
    initial_state: Tensor        # FP32 [B,N,Dv,Dk]，本轮活动请求对应的状态


def check_metadata(metadata, status_index, label):
    status = int(metadata[status_index].item())
    if status != 0:
        raise RuntimeError(f"{label} metadata status={status}")


def selected_template(metadata, index):
    value = int(metadata[index].item())
    return {1: "staged", 2: "persistent", 3: "warped"}.get(value, f"unknown({value})")


def _recipe_conv_torch(qkv, conv_weight, conv_cache, conv_slots, cu_seqlens, conv_has_history):
    """FP32 causal conv + SiLU, functionally matching causal_conv1d_fn(activation='silu').

    Mirrors the kernel: the ``K-1`` history rows live at the FRONT of the cache
    row and the remaining rows are the speculative ``next_n`` prefix. The cache
    refreshes as ``cat(history, x)[-stateLen:]``. Used when the
    ``cann_ops_transformer`` JIT extension cannot be built (e.g. GCC 10 reports
    ``__cplusplus=201709`` under ``-std=c++20``, which torch 2.14 headers reject).
    """
    import torch
    import torch.nn.functional as F

    state_len = conv_cache.shape[1]
    history_len = CONV_TAPS - 1
    bounds = cu_seqlens.tolist()
    mixed = torch.empty_like(qkv)
    for request, (begin, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        length = end - begin
        if length == 0:
            continue
        slot = int(conv_slots[request])
        has_initial = int(conv_has_history[request])
        history = (conv_cache[slot, :history_len].clone()
                   if slot > 0 and has_initial
                   else torch.zeros((history_len, qkv.shape[1]), dtype=qkv.dtype, device=qkv.device))
        padded = torch.cat((history, qkv[begin:end]), dim=0).float()
        weight = conv_weight.float()
        accumulator = torch.zeros((length, qkv.shape[1]), dtype=torch.float32, device=qkv.device)
        for tap in range(CONV_TAPS):
            accumulator = accumulator + padded[tap:tap + length] * weight[tap]
        mixed[begin:end] = F.silu(accumulator).to(qkv.dtype)
        if slot > 0:
            x = qkv[begin:end]
            x_tail = min(length, state_len)
            seq_start = state_len - x_tail
            hist_keep = min(history_len, seq_start)
            old = conv_cache[slot].clone()
            old[seq_start:] = x[-x_tail:]
            if hist_keep > 0:
                old[seq_start - hist_keep:seq_start] = history[history_len - hist_keep:history_len]
            conv_cache[slot] = old
    return mixed


def original_prefill(data: PrefillInputs, lower_bound: float, routes=None):
    """Recipe 非 CP 的原版前端，加 _8 仓的 samples/flash_kda。"""
    import torch
    import cann_ops_transformer.ops  # noqa: F401  # 注册 Recipe 使用的 Conv1D。
    from samples.flash_kda.flash_kda import flash_kda
    from samples.flash_kda.flash_kda_metadata import HEADER_STATUS, HEADER_TEMPLATE, flash_kda_metadata

    x = data.hidden
    conv_cache = data.conv_cache.clone()
    initial = data.initial_state.clone()

    # 保留原版 BF16 的三个投影交接位置。Q/K 在 FlashKDA 内归一化。
    qkv = x @ data.qkv_weight
    raw_gate = ((x @ data.f_a_weight) @ data.f_b_weight).reshape(-1, data.a_log.numel(), HEAD_DIM).contiguous()
    raw_beta = (x @ data.beta_weight).contiguous()
    conv_backend = "network"
    # After the first JIT build failure, skip the network op for all later cases
    # (avoids re-attempting the unavailable extension build per case).
    global _NETWORK_CONV_OK
    if _NETWORK_CONV_OK is False:
        conv_backend = "torch-fallback"
        mixed = _recipe_conv_torch(qkv, data.conv_weight, conv_cache,
                                   data.conv_slots, data.cu_seqlens, data.conv_has_history)
    else:
        try:
            mixed = torch.ops.cann_ops_transformer.causal_conv1d_fn(
                x=qkv, conv_states=conv_cache, cache_indices=data.conv_slots,
                weight=data.conv_weight, bias=None, query_start_loc=data.cu_seqlens,
                has_initial_state=data.conv_has_history,
            )
            _NETWORK_CONV_OK = True
        except (RuntimeError, ImportError):
            # JIT build unavailable (GCC 10 vs torch 2.14 C++20 requirement): fall
            # back to the FP32 torch reference so the kda_prolog path can still be
            # validated end to end.
            _NETWORK_CONV_OK = False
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
    """以当前 _8 的预处理输出契约调用 ChunkFlashKDA。"""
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
    q, k, v, gate_prefix, beta, conv_cache = kda_prolog(
        data.hidden, data.qkv_weight, data.f_a_weight, data.f_b_weight,
        data.beta_weight, data.conv_weight, conv_cache, data.a_log, data.dt_bias,
        prolog_metadata,
        cache_indices=data.conv_slots, cu_seqlens=data.cu_seqlens,
        initial_state_mode=data.conv_has_history, lower_bound=lower_bound,
    )
    metadata = chunk_flash_kda_metadata(
        q, v, initial, layout_qkv="TND", cu_seqlens=data.cu_seqlens, chunk_size=chunk_size,
    )
    check_metadata(metadata, CHUNK_STATUS, "ChunkFlashKDA")
    if routes is not None:
        routes["candidate"] = selected_template(metadata, CHUNK_TEMPLATE)
    # 当前 Prolog 返回未缩放的归一化 Q，消费端应用一次 Recipe 的 scale。
    output, final_state = chunk_flash_kda(
        q, k, v, gate_prefix, beta, initial, layout_qkv="TND",
        metadata=metadata, scale=Q_SCALE, chunk_size=chunk_size,
    )
    return output, final_state, conv_cache


def make_inputs(lengths, heads, device, seed, *, cache_slots=None, initial_flags=None,
                cache_length=10, initial=1, chunk_size=32, hidden=HIDDEN):
    """Build deterministic inputs, aligned with test_kda_prolog_perf_cases.py.

    ``cache_slots`` overrides the conv cache slots (default ``1..B``); the cache
    pool is sized to the largest slot. ``initial_flags`` overrides the per-request
    conv-history flags (default: alternating ``initial`` continuation pattern,
    ``0`` = fresh zero history). ``cache_length`` sets the conv cache rows.
    """
    import torch
    import torch_npu

    rng = torch.Generator().manual_seed(seed)
    batch, width = len(lengths), heads * HEAD_DIM

    def rand(shape, amplitude=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=rng) * amplitude).to(device=device, dtype=dtype)

    def nz(shape, amplitude):
        return torch_npu.npu_format_cast(rand(shape, amplitude), 29)

    slots = list(cache_slots) if cache_slots is not None else list(range(1, batch + 1))
    history = (list(initial_flags) if initial_flags is not None
               else [int(initial and (batch == 1 or i % 2 == 0)) for i in range(batch)])
    pool = max(batch + 1, max(slots) + 1)
    conv_slots = torch.tensor(slots, dtype=torch.int32, device=device)
    conv_history = torch.tensor(history, dtype=torch.int32, device=device)
    initial_state = rand((batch, heads, HEAD_DIM, HEAD_DIM), 0.03, torch.float32)
    initial_state *= conv_history.float().reshape(batch, 1, 1, 1)
    return PrefillInputs(
        hidden=rand((sum(lengths), hidden), 0.6),
        qkv_weight=nz((hidden, 3 * width), hidden**-0.5),
        f_a_weight=nz((hidden, HEAD_DIM), hidden**-0.5),
        f_b_weight=nz((HEAD_DIM, width), HEAD_DIM**-0.5),
        beta_weight=nz((hidden, heads), hidden**-0.5),
        conv_weight=rand((CONV_TAPS, 3 * width), 0.2),
        conv_cache=rand((pool, cache_length, 3 * width), 0.1).contiguous(),
        a_log=torch.linspace(-1.0, 0.5, heads, dtype=torch.float32, device=device),
        dt_bias=rand((heads, HEAD_DIM), 0.3, torch.float32),
        conv_slots=conv_slots,
        conv_has_history=conv_history,
        cu_seqlens=torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=device),
        initial_state=initial_state,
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
    # History lives in the last K-1 rows (recipe causal_conv1d_fn offset); the
    # leading rows are the speculative next_n prefix, refreshed each call.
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


# Sweep over (heads, tokens, batch): 40 small cases.
SWEEP_HEADS = (6, 12)
SWEEP_TOKENS = (512, 1024, 2048, 4096)
SWEEP_BATCH = (1, 2, 3, 4, 5)


def sweep_cases():
    cases = []
    for heads in SWEEP_HEADS:
        for tokens in SWEEP_TOKENS:
            for batch in SWEEP_BATCH:
                base, extra = divmod(tokens, batch)
                lengths = tuple(base + (1 if i < extra else 0) for i in range(batch))
                cases.append({
                    "case_id": f"n{heads}_T{tokens}_b{batch}",
                    "heads": heads, "tokens": tokens, "lengths": lengths,
                })
    return cases


def run_one(args, device, lengths, heads, seed, cache_slots, initial_flags, cache_length, initial):
    import torch

    with torch.inference_mode():
        data = make_inputs(lengths, heads, device, seed, cache_slots=cache_slots,
                           initial_flags=initial_flags, cache_length=cache_length,
                           initial=initial, chunk_size=args.chunk_size)
        return data, measure(data, args.lower_bound, args.chunk_size, args.atol, args.rtol)


# Scenarios from ai_instruction.md: N=12, D=128, B in 1..6, S in {8K,16K,32K}.
SCENARIO_HEADS = (12,)
SCENARIO_TOKENS = (8192, 16384, 32768)
SCENARIO_BATCH = (1, 2, 3, 4, 5, 6)


def scenario_cases():
    cases = []
    for heads in SCENARIO_HEADS:
        for tokens in SCENARIO_TOKENS:
            for batch in SCENARIO_BATCH:
                base, extra = divmod(tokens, batch)
                lengths = tuple(base + (1 if i < extra else 0) for i in range(batch))
                cases.append({"case_id": f"n{heads}_T{tokens}_b{batch}",
                              "heads": heads, "tokens": tokens, "lengths": lengths})
    return cases


def benchmark(fn, warmup, repeat):
    import torch

    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(repeat):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    samples.sort()
    return {
        "median_us": samples[len(samples) // 2],
        "min_us": samples[0],
        "max_us": samples[-1],
        "samples_us": samples,
    }


def _parse_kernel_aic(profile_dir):
    """Sum Task Duration / aicore_time / aiv_time over the profiled step's kernels."""
    import csv
    import glob

    def fnum(text):
        try:
            return float(str(text).strip())
        except (TypeError, ValueError):
            return 0.0

    aic = aiv = kernel = 0.0
    matmul_aic = matmul_kernel = 0.0
    prolog_aic = prolog_aiv = prolog_kernel = prolog_mac = 0.0
    kernels = 0
    matmul_kernels = 0
    prolog_kernels = 0
    for path in glob.glob(str(Path(profile_dir) / "**" / "op_summary*.csv"), recursive=True):
        with open(path, encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                aic += fnum(row.get("aicore_time(us)"))
                aiv += fnum(row.get("aiv_time(us)"))
                kernel += fnum(row.get("Task Duration(us)"))
                kernels += 1
                name = row.get("Op Name") or ""
                if "MatMul" in name:
                    matmul_aic += fnum(row.get("aicore_time(us)"))
                    matmul_kernel += fnum(row.get("Task Duration(us)"))
                    matmul_kernels += 1
                if "kda_prolog" in name and "metadata" not in name:
                    prolog_aic += fnum(row.get("aicore_time(us)"))
                    prolog_aiv += fnum(row.get("aiv_time(us)"))
                    prolog_kernel += fnum(row.get("Task Duration(us)"))
                    prolog_mac += fnum(row.get("aic_mac_time(us)"))
                    prolog_kernels += 1
    return {"aic_us": aic, "aiv_us": aiv, "kernel_us": kernel, "kernels": kernels,
            "matmul_aic_us": matmul_aic, "matmul_kernel_us": matmul_kernel,
            "matmul_kernels": matmul_kernels,
            "prolog_aic_us": prolog_aic, "prolog_aiv_us": prolog_aiv,
            "prolog_kernel_us": prolog_kernel, "prolog_mac_time_us": prolog_mac,
            "prolog_kernels": prolog_kernels}


def profile_aic(fn, workdir):
    """Profile one call of ``fn`` and return summed AIC/AIV (msprof-style op_summary)."""
    import shutil

    import torch
    import torch_npu

    workdir = Path(workdir)
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(workdir)),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            data_simplification=False,
        ),
    ) as profiler:
        fn()
        profiler.step()
    torch.npu.synchronize()
    return _parse_kernel_aic(workdir)


def run_scenario(args, device, cache_slots, initial_flags, cache_length, initial):
    import torch

    out = Path(args.out_dir)
    graph_dir = out / "graph"
    ops_dir = out / "ops"
    graph_dir.mkdir(parents=True, exist_ok=True)
    ops_dir.mkdir(parents=True, exist_ok=True)

    cases = scenario_cases()
    rows = []
    for index, case in enumerate(cases, 1):
        seed = (args.seed + index) & 0x7FFFFFFF
        with torch.inference_mode():
            data = make_inputs(case["lengths"], case["heads"], device, seed,
                               cache_slots=cache_slots, initial_flags=initial_flags,
                               cache_length=cache_length, initial=initial, chunk_size=args.chunk_size)
            precision = measure(data, args.lower_bound, args.chunk_size, args.atol, args.rtol)
            graph_perf = benchmark(
                lambda: original_prefill(data, args.lower_bound), args.warmup, args.repeat)
            ops_perf = benchmark(
                lambda: prolog_prefill(data, args.lower_bound, args.chunk_size), args.warmup, args.repeat)
        speedup = graph_perf["median_us"] / ops_perf["median_us"]
        graph_aic = ops_aic = None
        if getattr(args, "profile", False):
            graph_aic = profile_aic(lambda: original_prefill(data, args.lower_bound),
                                    graph_dir / "_msprof" / case["case_id"])
            ops_aic = profile_aic(lambda: prolog_prefill(data, args.lower_bound, args.chunk_size),
                                  ops_dir / "_msprof" / case["case_id"])
        # total = kernel (device) + host (allocations / launches / syncs / gaps).
        graph_kernel = graph_aic["kernel_us"] if graph_aic else None
        graph_host = graph_perf["median_us"] - graph_kernel if graph_kernel is not None else None
        ops_kernel = ops_aic["kernel_us"] if ops_aic else None
        ops_host = ops_perf["median_us"] - ops_kernel if ops_kernel is not None else None
        graph_payload = {
            "case_id": case["case_id"], "path": "recipe-original (flash_kda)",
            "heads": case["heads"], "tokens": case["tokens"], "lengths": list(case["lengths"]),
            "perf": {**graph_perf, **({"aic_us": graph_aic["aic_us"], "aiv_us": graph_aic["aiv_us"],
                                       "kernel_us": graph_kernel, "host_us": graph_host,
                                       "kernels": graph_aic["kernels"]} if graph_aic else {})},
            "precision": {"passed": precision["passed"], "checks": precision["checks"]},
            "conv_cache": {"rows": precision["conv_cache_rows"], "shape": precision["conv_cache_shape"],
                           "regions": precision["cache_regions"]},
        }
        ops_payload = {
            "case_id": case["case_id"], "path": "kda_prolog + chunk_flash_kda",
            "heads": case["heads"], "tokens": case["tokens"], "lengths": list(case["lengths"]),
            "perf": {**ops_perf, **({"aic_us": ops_aic["aic_us"], "aiv_us": ops_aic["aiv_us"],
                                     "kernel_us": ops_kernel, "host_us": ops_host,
                                     "kernels": ops_aic["kernels"]} if ops_aic else {})},
            "precision": {"passed": precision["passed"], "checks": precision["checks"]},
            "conv_cache": {"rows": precision["conv_cache_rows"], "shape": precision["conv_cache_shape"],
                           "regions": precision["cache_regions"]},
        }
        (graph_dir / f"{case['case_id']}.json").write_text(
            json.dumps(graph_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        (ops_dir / f"{case['case_id']}.json").write_text(
            json.dumps(ops_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append({
            "case_id": case["case_id"], "heads": case["heads"], "batch": len(case["lengths"]),
            "tokens": case["tokens"], "passed": precision["passed"],
            "graph_total_us": graph_perf["median_us"], "ops_total_us": ops_perf["median_us"],
            "graph_kernel_us": graph_kernel, "graph_host_us": graph_host,
            "ops_host_us": ops_host,
            "graph_aic_us": graph_aic["aic_us"] if graph_aic else None,
            "graph_aiv_us": graph_aic["aiv_us"] if graph_aic else None,
            "graph_matmul_aic_us": graph_aic["matmul_aic_us"] if graph_aic else None,
            "graph_matmul_kernel_us": graph_aic["matmul_kernel_us"] if graph_aic else None,
            "ops_aic_us": ops_aic["prolog_aic_us"] if ops_aic else None,
            "ops_aiv_us": ops_aic["prolog_aiv_us"] if ops_aic else None,
            "ops_kernel_us": ops_aic["prolog_kernel_us"] if ops_aic else None,
            "ops_mac_ratio": (ops_aic["prolog_mac_time_us"] / ops_aic["prolog_aic_us"])
                if (ops_aic and ops_aic["prolog_aic_us"]) else None,
            "speedup": speedup,
        })
        print(f"[{index}/{len(cases)}] {case['case_id']}: passed={precision['passed']} "
              f"graph(K/H)={graph_kernel and f'{graph_kernel:.0f}/{graph_host:.0f}'}us "
              f"ops(K/H)={ops_kernel and f'{ops_kernel:.0f}/{ops_host:.0f}'}us speedup={speedup:.3f}x",
              flush=True)

    lines = [
        "# KDA Prolog: 整网 MatMul vs kda_prolog 设备耗时对比",
        "",
        f"- scenarios: N={SCENARIO_HEADS} D=128 B={SCENARIO_BATCH} S(K)={[t // 1024 for t in SCENARIO_TOKENS]}",
        f"- warmup={args.warmup} repeat={args.repeat}, atol={args.atol}, rtol={args.rtol}",
        "- 整网：仅 4 个投影 MatMul（qkv / decay-a / decay-b / beta）的 AIC 时间与 Task Duration 之和",
        "- kda_prolog：仅 kda_prolog 融合计算 kernel 的 AIC 时间、AIV 时间与总耗时（不含 chunk_flash_kda / metadata 生成 / 搬运）",
        "- kda_prolog总耗时：msprof op_statistic 中该 kernel 的 Total Time（等于 op_summary Task Duration 之和）",
        "- kda_prolog_AIC_MAC_ratio：Cube MAC 忙时占比 = Σ aic_mac_time / Σ aicore_time（越高说明 AIC 时间越集中在真实矩阵乘）",
        f"- 用例：{len(rows)}；精度通过：{sum(1 for r in rows if r['passed'])}/{len(rows)}",
        "",
        "## 结果",
        "",
        "| case | N | B | T | 精度 | 整网MatMul_AIC | kda_prolog总耗时 | kda_prolog_AIC | kda_prolog_AIV | kda_prolog_AIC_MAC_ratio |",
        "|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|",
    ]
    for r in rows:
        def fmt(v):
            return "-" if v is None else f"{v:.0f}"
        ratio = "-" if r["ops_mac_ratio"] is None else f"{r['ops_mac_ratio']:.3f}"
        lines.append(
            f"| {r['case_id']} | {r['heads']} | {r['batch']} | {r['tokens']} | "
            f"{'PASS' if r['passed'] else 'FAIL'} | "
            f"{fmt(r['graph_matmul_aic_us'])} | "
            f"{fmt(r['ops_kernel_us'])} | {fmt(r['ops_aic_us'])} | {fmt(r['ops_aiv_us'])} | {ratio} |"
        )
    lines += ["", "- 整网仅统计 4 个 MatMul 的 AIC 时间（MatMul 为纯 Cube 算子，AIC 时间≈其 Task Duration）。",
              "- kda_prolog 的 AIC/AIV 都计入（Cube、Vector 双流水交织），总耗时为融合 kernel 的 Task Duration。"]
    (out / "sumary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[INFO] graph -> {graph_dir}/  ops -> {ops_dir}/  summary -> {out / 'sumary.md'}")
    return 0 if all(r["passed"] for r in rows) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsl-root", required=True, type=Path, help="cannbot-dsl_8 checkout")
    parser.add_argument("--lengths", type=int, nargs="+", default=[129, 65])
    parser.add_argument("--heads", type=int, default=6, help="每卡的头数")
    parser.add_argument("--chunk-size", type=int, choices=(64,), default=64,
                        help="gate 前缀 chunk（kda_prolog 固定 64，需与下游一致）")
    parser.add_argument("--lower-bound", type=float, default=-5.0)
    parser.add_argument("--cache-length", type=int, default=10,
                        help="conv cache 行数：3=纯 prefill 历史，10=DSpark 共享缓存")
    parser.add_argument("--conv-cache-rows", type=int, default=None,
                        help="deprecated alias of --cache-length")
    parser.add_argument("--cache-slots", default=None,
                        help="逗号分隔的 conv cache slot（缺省 1..B，池按最大 slot 扩容）")
    parser.add_argument("--initial", type=int, choices=(0, 1), default=1,
                        help="0=全新零历史；1=continuation(交替历史)")
    parser.add_argument("--initial-flags", default=None,
                        help="逗号分隔的每 request 初始态标志(0/1)，覆盖 --initial")
    parser.add_argument("--continuation", action="store_true",
                        help="deprecated alias of --initial 1")
    parser.add_argument("--device", type=int, default=0, help="已分配卡内的逻辑 NPU ID")
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--atol", type=float, default=0.005)
    parser.add_argument("--rtol", type=float, default=0.005)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--sweep", action="store_true",
                        help="遍历 40 条小用例：(heads∈{6,12})×(T∈{512,1024,2048,4096})×(B∈{1..5})")
    parser.add_argument("--scenario", action="store_true",
                        help="ai_instruction 场景：N=12 D=128 B∈{1..6} S∈{8K,16K,32K}，输出性能+精度到 --out-dir")
    parser.add_argument("--out-dir", default="base_perf",
                        help="scenario 模式输出目录（graph/ ops/ sumary.md）")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--profile", action="store_true",
                        help="scenario 模式下用 torch_npu.profiler 对每条路径各采一步，输出 AIC/AIV")
    args = parser.parse_args()
    if min(args.lengths) <= 0 or not 1 <= args.heads <= 96:
        parser.error("需要非零序列长度和 1 至 96 个本地头")
    if not -5 <= args.lower_bound <= 0 or not all(0 <= tol < float("inf") for tol in (args.atol, args.rtol)):
        parser.error("lower_bound 必须在 [-5,0]，精度阈值必须有限且非负")

    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch
    import torch_npu  # noqa: F401  # 注册 NPU 设备。

    root = args.dsl_root.resolve(strict=True)
    if not (root / "samples/flash_kda/flash_kda.py").is_file():
        parser.error("--dsl-root 应指向含 samples/flash_kda 的 _8 仓库根目录")
    sys.path.insert(0, str(root))
    device = f"npu:{args.device}"
    torch.npu.set_device(device)

    cache_length = args.conv_cache_rows if args.conv_cache_rows is not None else args.cache_length
    initial = 1 if args.continuation else args.initial
    cache_slots = [int(x) for x in args.cache_slots.split(",")] if args.cache_slots else None
    initial_flags = [int(x) for x in args.initial_flags.split(",")] if args.initial_flags else None

    if args.scenario:
        return run_scenario(args, device, cache_slots, initial_flags, cache_length, initial)

    if args.sweep:
        cases = sweep_cases()
        results = []
        for index, case in enumerate(cases, 1):
            seed = (args.seed + index) & 0x7FFFFFFF
            data, metric = run_one(args, device, case["lengths"], case["heads"], seed,
                                   cache_slots, initial_flags, cache_length, initial)
            results.append({"case_id": case["case_id"], "heads": case["heads"],
                            "tokens": case["tokens"], "lengths": list(case["lengths"]),
                            **metric})
            print(f"[{index}/{len(cases)}] {case['case_id']}: passed={metric['passed']}",
                  flush=True)
        payload = {
            "mode": "sweep", "reference": "Recipe K3.1 non-CP prefill KDA",
            "candidate": "KDA Prolog + ChunkFlashKDA", "cases": len(results),
            "passed": sum(1 for r in results if r["passed"]), "results": results,
        }
        summary = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        print(summary)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(summary + "\n", encoding="utf-8")
        return 0 if payload["passed"] == payload["cases"] else 1

    with torch.inference_mode():
        data = make_inputs(args.lengths, args.heads, device, args.seed,
                           cache_slots=cache_slots, initial_flags=initial_flags,
                           cache_length=cache_length, initial=initial, chunk_size=args.chunk_size)

    result = dict(
        reference="Recipe K3.1 non-CP prefill KDA with samples/flash_kda",
        candidate="KDA Prolog + ChunkFlashKDA", lengths=args.lengths, heads=args.heads,
        chunk_size=args.chunk_size, lower_bound=args.lower_bound, initial=initial,
        cache_length=cache_length, cache_slots=cache_slots, initial_flags=initial_flags,
        seed=args.seed, atol=args.atol, rtol=args.rtol,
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

