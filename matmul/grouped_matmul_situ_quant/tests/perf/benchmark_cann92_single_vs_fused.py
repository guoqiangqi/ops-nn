#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""Benchmark CANN 9.2 GMM + SituMxQuant against GroupedMatmulSituQuant.

The default shape is the A5 business shape:
  E=28, M=1539, K=3584, N=6144

Setup (allocation, raw FP8/FP4 packing and API adapter compilation) is outside
all timed regions. Both paths consume the same buffers. The GMM adapter calls
the public CANN WeightNz API directly, avoiding TorchNPU format-cast overloads.
"""

import argparse
import ctypes
import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from device_health import (DEVICE_FAILURE_EXIT, is_device_failure, preflight_device,
                           report_device_failure)

try:
    import torch_npu
except ImportError as exc:
    raise RuntimeError(
        "torch_npu is not installed. Cloning torch_npu/op-plugin is not enough; "
        "install builds that match CANN 9.2 first."
    ) from exc


OP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = OP_DIR.parents[1]
SITU_SOURCE = REPO_ROOT / "quant" / "situ_mx_quant" / "torch_extension" / "csrc" / "situ_mx_quant.cpp"
FUSED_SOURCE = OP_DIR / "torch_extension" / "csrc" / "grouped_matmul_situ_quant.cpp"
COMMON_DIR = REPO_ROOT / "torch_extension" / "cann_ops_nn" / "common"


def _existing_unique(paths: Sequence[Path]) -> List[str]:
    seen = set()
    result = []
    for path in paths:
        resolved = str(path.resolve()) if path.exists() else ""
        if resolved and resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def _find_cann_home() -> Path:
    candidates = []
    for name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        value = os.environ.get(name)
        if value:
            candidates.append(Path(value))
    candidates.extend(
        [
            Path("/usr/local/Ascend/ascend-toolkit/latest"),
            Path("/usr/local/Ascend/ascend-toolkit"),
        ]
    )
    for candidate in candidates:
        if (candidate / "include").is_dir() and (candidate / "lib64").is_dir():
            return candidate.resolve()
    raise RuntimeError(
        "Cannot locate CANN. Source CANN set_env.sh or set ASCEND_HOME_PATH to the CANN 9.2 toolkit root."
    )


def _vendor_include_and_lib_dirs(cann_home: Path) -> Tuple[List[str], List[str]]:
    candidates: List[Path] = []
    for value in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if value.strip():
            candidates.append(Path(value.strip()))
    vendors_dir = cann_home / "opp" / "vendors"
    if vendors_dir.is_dir():
        candidates.extend(sorted(path for path in vendors_dir.iterdir() if path.is_dir()))
    include_dirs = _existing_unique(path / "op_api" / "include" for path in candidates)
    lib_dirs = _existing_unique(path / "op_api" / "lib" for path in candidates)
    return include_dirs, lib_dirs


def _extension_build_args() -> Tuple[List[str], List[str], List[str]]:
    cann_home = _find_cann_home()
    torch_npu_path = Path(torch_npu.__file__).resolve().parent
    vendor_includes, vendor_libs = _vendor_include_and_lib_dirs(cann_home)
    includes = vendor_includes + _existing_unique(
        [
            cann_home / "include",
            cann_home / "include" / "aclnnop",
            torch_npu_path / "include",
            torch_npu_path / "include" / "third_party" / "hccl" / "inc",
            torch_npu_path / "include" / "third_party" / "acl" / "inc",
            torch_npu_path / "include" / "third_party" / "op-plugin",
            COMMON_DIR,
        ]
    )
    cflags = [
        "-O3",
        "-w",
        "-fPIC",
        "-std=c++17",
        "-D_GLIBCXX_USE_CXX11_ABI=" + ("1" if torch._C._GLIBCXX_USE_CXX11_ABI else "0"),
    ]
    ldflags = [f"-L{path}" for path in vendor_libs]
    ldflags += [
        f"-L{cann_home / 'lib64'}",
        "-lascendcl",
        f"-L{torch_npu_path / 'lib'}",
        "-ltorch_npu",
    ]
    return includes, cflags, ldflags


def _jit_load(name: str, source: Path):
    from torch.utils.cpp_extension import load

    includes, cflags, ldflags = _extension_build_args()
    return load(
        name=name,
        sources=[str(source)],
        extra_include_paths=includes,
        extra_cflags=cflags,
        extra_ldflags=ldflags,
        verbose=False,
    )


def _load_situ_call() -> Callable:
    """Compile the current repository API adapter; do not prefer an old wheel."""
    module = _jit_load("gmsq_situ_mx_reference", SITU_SOURCE)

    def jit_call(x, beta, linear_beta, activate_left):
        return module.situ_mx_quant(x, beta, linear_beta, activate_left, 36, "rint")

    return jit_call


def _find_custom_api_provider(api_name: str) -> str:
    """Find the first sourced custom-op library exporting the requested ACLNN API."""
    candidates = []
    for root in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if root.strip():
            candidates.append(Path(root.strip()) / "op_api" / "lib" / "libcust_opapi.so")
    for directory in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if directory.strip():
            candidates.append(Path(directory.strip()) / "libcust_opapi.so")
    for library in candidates:
        if not library.is_file():
            continue
        try:
            handle = ctypes.CDLL(str(library))
            getattr(handle, api_name)
            return str(library.resolve())
        except (OSError, AttributeError):
            continue
    return "NOT_FOUND"


def _load_fused_call() -> Callable:
    """Current source adapter; the installed .run still supplies the kernel."""
    module = _jit_load("grouped_matmul_situ_quant_perf_adapter", FUSED_SOURCE)

    def jit_call(x, weight, scale_b, scale_a, group_list, beta, linear_beta,
                 activate_left, group_list_type, weight_dims):
        return module.grouped_matmul_situ_quant(
            x, weight, scale_b, scale_a, group_list, beta, linear_beta,
            activate_left, group_list_type, list(weight_dims))

    return jit_call


def _balanced_groups(total_m: int, experts: int) -> List[int]:
    quotient, remainder = divmod(total_m, experts)
    return [quotient + int(index < remainder) for index in range(experts)]


def _parse_groups(text: str, total_m: int, experts: int) -> List[int]:
    if not text:
        groups = _balanced_groups(total_m, experts)
    else:
        groups = [int(item.strip()) for item in text.split(",") if item.strip()]
    if len(groups) != experts or any(value < 0 for value in groups) or sum(groups) != total_m:
        raise ValueError(
            f"group list must contain E={experts} non-negative lengths summing to M={total_m}; got {groups}"
        )
    return groups


def _load_precision_helpers():
    path = OP_DIR / "tests" / "st" / "test_grouped_matmul_situ_quant_precision.py"
    spec = importlib.util.spec_from_file_location("gmsq_precision_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _time_round(fn: Callable, repeats: int) -> float:
    start = torch_npu.npu.Event(enable_timing=True)
    end = torch_npu.npu.Event(enable_timing=True)
    start.record()
    output = None
    for _ in range(repeats):
        output = fn()
    end.record()
    torch_npu.npu.synchronize()
    if output is None:
        raise RuntimeError("benchmark produced no output")
    return float(start.elapsed_time(end)) * 1000.0 / repeats


def _benchmark(fn: Callable, warmup: int, repeats: int, rounds: int) -> List[float]:
    output = None
    for _ in range(warmup):
        output = fn()
    torch_npu.npu.synchronize()
    if output is None and warmup:
        raise RuntimeError("warmup produced no output")
    return [_time_round(fn, repeats) for _ in range(rounds)]


def _summary(samples: Sequence[float]) -> Dict[str, object]:
    return {
        "mean_us": statistics.mean(samples),
        "median_us": statistics.median(samples),
        "min_us": min(samples),
        "max_us": max(samples),
        "rounds_us": list(samples),
    }


def _profile_launches(fn: Callable, warmup: int, launches: int) -> None:
    """Mark exactly N calls; preflight/warmup are OUTSIDE gmsq_measure.

    These are application calls, not profiler replay counts. The sequential
    target contains two operators per call. No event benchmark runs here.
    """
    for _ in range(warmup):
        fn()
    torch_npu.npu.synchronize()
    mstx = getattr(torch_npu.npu, "mstx", None)
    if mstx is None:
        raise RuntimeError("--profile-target requires torch_npu.npu.mstx range_start/range_end")
    range_id = mstx.range_start("gmsq_measure")
    if not isinstance(range_id, int) or range_id <= 0:
        raise RuntimeError("MSTX range_start failed; enable MSTX in the profiler before collecting")
    try:
        output = None
        for _ in range(launches):
            output = fn()
        torch_npu.npu.synchronize()
        if output is None:
            raise RuntimeError("profile target produced no output")
    finally:
        mstx.range_end(range_id)


def _print_tensor(name: str, tensor: torch.Tensor) -> None:
    try:
        npu_format = int(torch_npu.get_npu_format(tensor))
    except Exception:
        npu_format = -1
    print(f"  {name:<12} shape={tuple(tensor.shape)} dtype={tensor.dtype} npu_format={npu_format}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--experts", type=int, default=28)
    parser.add_argument("--m", type=int, default=1539)
    parser.add_argument("--k", type=int, default=3584)
    parser.add_argument("--n", type=int, default=6144)
    parser.add_argument("--group-list", default="", help="comma-separated group lengths; default is balanced")
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--linear-beta", type=float, default=25.0)
    parser.add_argument("--activate-left", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profile-target", choices=("gmm", "situ", "sequential", "fused"),
                        help="profile only this target after correctness preflight; no event benchmark")
    parser.add_argument("--profile-launches", type=int, default=30,
                        help="calls inside MSTX gmsq_measure (default 30; sequential has 2 ops/call)")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--fused-label",
        default="latest_installed",
        help="label only; the script cannot infer which fused .run is installed",
    )
    args = parser.parse_args()
    if os.environ.get("GMSQ_DIAGNOSTIC_STAGE", "0") != "0":
        parser.error("GMSQ_DIAGNOSTIC_STAGE must be unset/0: diagnostic outputs cannot be benchmarked")

    if args.k % 64 or args.n % 64:
        raise ValueError("MXFP8 x MXFP4 business path requires K and N to be multiples of 64")
    if min(args.warmup, args.repeats, args.rounds) <= 0:
        raise ValueError("warmup, repeats and rounds must all be positive")
    if args.profile_launches <= 0:
        raise ValueError("profile-launches must be positive")
    if args.profile_target and args.json_out:
        parser.error("--json-out describes event timings; omit it in --profile-target mode")
    groups = _parse_groups(args.group_list, args.m, args.experts)

    preflight_device(torch, args.device)
    device = torch.device(f"npu:{args.device}")
    situ_provider = _find_custom_api_provider("aclnnSituMxQuant")
    fused_provider = _find_custom_api_provider("aclnnGroupedMatmulSituQuant")
    if situ_provider == "NOT_FOUND":
        raise RuntimeError(
            "aclnnSituMxQuant was not found in any sourced libcust_opapi.so. "
            "Build grouped_matmul_situ_quant,situ_mx_quant together, install the .run, and source set_env.bash."
        )
    if fused_provider == "NOT_FOUND":
        raise RuntimeError("aclnnGroupedMatmulSituQuant was not found in any sourced libcust_opapi.so.")
    situ_call = _load_situ_call()
    fused_call = _load_fused_call()
    gmm_module = _jit_load("gmsq_cann92_mx_reference", OP_DIR / "tests" / "perf" / "csrc" / "gmm_mx_reference.cpp")
    precision = _load_precision_helpers()

    print("=== Environment ===")
    print(f"  torch={torch.__version__}")
    print(f"  torch_npu={getattr(torch_npu, '__version__', 'unknown')}")
    print(f"  CANN_HOME={_find_cann_home()}")
    print(f"  ops-nn aclnnSituMxQuant provider={situ_provider}")
    print(f"  ops-nn aclnnGroupedMatmulSituQuant provider={fused_provider}")
    print(f"  fused implementation label={args.fused_label}")
    print(f"  fused tile policy={os.environ.get('GMSQ_TILE_POLICY', 'aligned')} (fresh process required for A/B)")
    print("  NOTE: install/source the latest .run; Python does not rebuild the device kernel.")

    case = ("perf_preflight", args.experts, args.m, args.k, args.n, groups,
            args.beta, args.linear_beta, args.activate_left)
    cpu_inputs = precision.make_inputs(case)
    x, fused_weight, scale_b, scale_a, group_list = [tensor.to(device) for tensor in cpu_inputs]

    print("=== Business descriptors ===")
    _print_tensor("x", x)
    _print_tensor("shared_weight", fused_weight)
    print(
        "  gmm storage  expected logical FP4 NZ="
        f"({args.experts},{args.k // 32},{args.n // 16},16,32)"
    )
    _print_tensor("scale_b", scale_b)
    _print_tensor("group_list", group_list)
    _print_tensor("scale_a", scale_a)
    print(f"  group lengths={groups}")

    def run_gmm() -> torch.Tensor:
        return gmm_module.gmm(x, fused_weight, scale_b, scale_a, group_list,
                              [args.experts, args.k, args.n])

    # Preflight every path before timing.  This catches signature, descriptor,
    # dtype and installed-package mismatches without contaminating timings.
    print("[PREFLIGHT] CANN GMM: launch", flush=True)
    gmm_output = run_gmm()
    torch_npu.npu.synchronize()
    print("[PREFLIGHT] CANN GMM: synchronized", flush=True)
    if tuple(gmm_output.shape) != (args.m, args.n) or gmm_output.dtype != torch.bfloat16:
        raise RuntimeError(
            f"GMM output must be BF16 [{args.m},{args.n}], got {gmm_output.dtype} {tuple(gmm_output.shape)}"
        )
    precision.check_gmm_reference(case, gmm_output, cpu_inputs[1], cpu_inputs[3], cpu_inputs[2], 1024)

    def run_situ_only():
        return situ_call(gmm_output, args.beta, args.linear_beta, args.activate_left)

    def run_sequential():
        return situ_call(run_gmm(), args.beta, args.linear_beta, args.activate_left)

    def run_fused():
        return fused_call(
            x,
            fused_weight,
            scale_b,
            scale_a,
            group_list,
            args.beta,
            args.linear_beta,
            args.activate_left,
            1,
            (args.experts, args.k, args.n),
        )

    print("[PREFLIGHT] standalone SituMxQuant: launch", flush=True)
    situ_output = run_situ_only()
    torch_npu.npu.synchronize()
    print("[PREFLIGHT] standalone SituMxQuant: synchronized", flush=True)
    print("[PREFLIGHT] fused GroupedMatmulSituQuant: launch", flush=True)
    fused_output = run_fused()
    torch_npu.npu.synchronize()
    print("[PREFLIGHT] fused GroupedMatmulSituQuant: synchronized", flush=True)
    expected_y = (args.m, args.n // 2)
    expected_scale = (args.m, (args.n // 2 + 63) // 64, 2)
    for name, output in (("SituMxQuant", situ_output), ("fused", fused_output)):
        if tuple(output[0].shape) != expected_y or tuple(output[1].shape) != expected_scale:
            raise RuntimeError(
                f"{name} output shapes must be {expected_y}/{expected_scale}, got "
                f"{tuple(output[0].shape)}/{tuple(output[1].shape)}"
            )
    precision.compare_quantized_outputs("perf_preflight", *fused_output, *situ_output)

    if args.profile_target:
        targets = {"gmm": run_gmm, "situ": run_situ_only,
                   "sequential": run_sequential, "fused": run_fused}
        print(f"[PROFILE] {args.profile_target}: {args.profile_launches} calls inside MSTX gmsq_measure; "
              "preflight and warmup excluded from this range", flush=True)
        _profile_launches(targets[args.profile_target], args.warmup, args.profile_launches)
        print("[PROFILE-PASS] application calls completed; compute kernel-duration mean from profiler data. "
              "No event timing result is reported.", flush=True)
        return

    benches = [
        ("cann_gmm_weight_nz", run_gmm),
        ("ops_nn_situ_mx_quant", run_situ_only),
        ("cann_gmm_then_ops_nn_situ", run_sequential),
        ("fused_grouped_matmul_situ_quant", run_fused),
    ]
    results: Dict[str, Dict[str, object]] = {}
    print("=== Timing (NPU events, setup excluded) ===")
    for name, fn in benches:
        samples = _benchmark(fn, args.warmup, args.repeats, args.rounds)
        results[name] = _summary(samples)
        stats = results[name]
        print(
            f"  {name:<38} mean={stats['mean_us']:.3f} us  median={stats['median_us']:.3f} us  "
            f"min={stats['min_us']:.3f} us  max={stats['max_us']:.3f} us  "
            f"rounds={[round(value, 3) for value in samples]}"
        )

    gmm_us = float(results["cann_gmm_weight_nz"]["median_us"])
    situ_us = float(results["ops_nn_situ_mx_quant"]["median_us"])
    sequential_us = float(results["cann_gmm_then_ops_nn_situ"]["median_us"])
    fused_us = float(results["fused_grouped_matmul_situ_quant"]["median_us"])
    print("=== Comparison ===")
    print(f"  isolated median sum            {gmm_us + situ_us:.3f} us")
    print(f"  measured two-op chain          {sequential_us:.3f} us  (authoritative baseline)")
    print(f"  fused                          {fused_us:.3f} us")
    print(f"  sequential / fused speedup     {sequential_us / fused_us:.4f}x")
    print(f"  fused time saved               {sequential_us - fused_us:.3f} us")
    print(f"  fused reduction                {(sequential_us - fused_us) / sequential_us * 100.0:.2f}%")

    report = {
        "shape": {"E": args.experts, "M": args.m, "K": args.k, "N": args.n},
        "group_list": groups,
        "contract": {
            "x": "DT_FLOAT8_EM3FN ND",
            "weight": "DT_FLOAT4_E2M1 FRACTAL_NZ",
            "gmm_output": "DT_BF16 ND",
            "scale_b_shape": list(scale_b.shape),
            "scale_a_shape": list(scale_a.shape),
            "situ_output": "DT_FLOAT8_EM3FN",
            "situ_scale_output": "DT_FLOAT8_E8M0",
            "fused_output_carrier": "uint8 storage described as DT_FLOAT8_EM3FN/DT_FLOAT8_E8M0 by ACL",
        },
        "environment": {
            "torch": str(torch.__version__),
            "torch_npu": str(getattr(torch_npu, "__version__", "unknown")),
            "cann_home": str(_find_cann_home()),
            "situ_provider": situ_provider,
            "fused_provider": fused_provider,
            "fused_label": args.fused_label,
            "tile_policy": os.environ.get("GMSQ_TILE_POLICY", "aligned"),
        },
        "timing": results,
        "comparison": {
            "isolated_sum_us": gmm_us + situ_us,
            "sequential_us": sequential_us,
            "fused_us": fused_us,
            "speedup": sequential_us / fused_us,
            "saved_us": sequential_us - fused_us,
        },
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"JSON report: {args.json_out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if is_device_failure(exc):
            report_device_failure("performance preflight/execution")
            import traceback
            traceback.print_exc()
            sys.exit(DEVICE_FAILURE_EXIT)
        raise
