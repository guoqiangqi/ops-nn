#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""Benchmark CANN 9.2 GMM + SituMxQuant against GroupedMatmulSituQuant.

The default shape is the A5 business shape:
  E=28, M=1539, K=3584, N=6144

Setup (allocation, FP8 conversion, FRACTAL_NZ conversion and FP4 packing) is
deliberately outside all timed regions.
"""

import argparse
import ctypes
import json
import os
import statistics
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import torch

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
FRACTAL_NZ = 29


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
    """Reuse ops-nn's existing Torch adapter for aclnnSituMxQuant."""
    try:
        from cann_ops_nn.ops.quant.situ_mx_quant import situ_mx_quant as wheel_op

        def wheel_call(x, beta, linear_beta, activate_left):
            return wheel_op(
                x,
                beta=beta,
                linear_beta=linear_beta,
                activate_left=activate_left,
                dst_type=36,
                round_mode="rint",
            )

        return wheel_call
    except Exception as exc:
        print(f"[setup] installed SituMxQuant Torch adapter unavailable ({exc}); using the repository adapter.")
        module = _jit_load("ops_nn_situ_mx_quant_perf_adapter", SITU_SOURCE)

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
    """Load only the API adapter; the installed .run selects old/new kernel code."""
    try:
        from cann_ops_nn.ops.matmul.grouped_matmul_situ_quant import (
            grouped_matmul_situ_quant as wheel_op,
        )

        def wheel_call(x, weight, scale_b, scale_a, group_list, beta, linear_beta,
                       activate_left, group_list_type, weight_dims):
            return wheel_op(
                x,
                weight,
                scale_b,
                scale_a,
                group_list,
                beta=beta,
                linear_beta=linear_beta,
                activate_left=activate_left,
                group_list_type=group_list_type,
                weight_dims=list(weight_dims),
            )

        return wheel_call
    except Exception as exc:
        print(f"[setup] installed fused Torch adapter unavailable ({exc}); using the local API adapter.")
        module = _jit_load("grouped_matmul_situ_quant_perf_adapter", FUSED_SOURCE)

        def jit_call(x, weight, scale_b, scale_a, group_list, beta, linear_beta,
                     activate_left, group_list_type, weight_dims):
            return module.grouped_matmul_situ_quant(
                x,
                weight,
                scale_b,
                scale_a,
                group_list,
                beta,
                linear_beta,
                activate_left,
                group_list_type,
                list(weight_dims),
            )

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


def _require_runtime_apis() -> None:
    required = ["npu_grouped_matmul", "npu_format_cast", "npu_convert_weight_to_int4pack", "get_npu_format"]
    missing = [name for name in required if not hasattr(torch_npu, name)]
    if missing:
        raise RuntimeError(
            "The installed torch_npu/op-plugin does not expose the CANN 9.2 MX GMM path: "
            + ", ".join(missing)
        )
    if not hasattr(torch_npu, "float8_e8m0fnu"):
        raise RuntimeError("torch_npu.float8_e8m0fnu is required by the MX per-token-scale contract.")


def _make_gmm_weight(e: int, n: int, k: int, device: torch.device) -> torch.Tensor:
    """Use the exact conversion sequence from op-plugin's A8W4-NZ GMM test."""
    print("[setup] creating [E,N,K] FP32 seed, converting to FP8 FRACTAL_NZ, then packing MXFP4 ...")
    weight_nd = torch.ones((e, n, k), dtype=torch.float32, device=device)
    weight_nz = torch_npu.npu_format_cast(weight_nd, FRACTAL_NZ, torch.float8_e4m3fn)
    del weight_nd
    weight_fp4_nz = torch_npu.npu_convert_weight_to_int4pack(weight_nz)
    del weight_nz
    # This transpose is part of the public GroupedMatmulWeightNz calling
    # convention used by the op-plugin Ascend950 MXFP8 x MXFP4 test.
    weight_for_gmm = weight_fp4_nz.transpose(-1, -2)
    torch_npu.npu.synchronize()
    torch_npu.npu.empty_cache()
    actual_format = int(torch_npu.get_npu_format(weight_for_gmm))
    if actual_format != FRACTAL_NZ:
        raise RuntimeError(
            f"GMM weight format is {actual_format}, not FRACTAL_NZ(29); "
            "the call would not dispatch to aclnnGroupedMatmulWeightNz."
        )
    return weight_for_gmm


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
        "median_us": statistics.median(samples),
        "min_us": min(samples),
        "max_us": max(samples),
        "rounds_us": list(samples),
    }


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
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--fused-label",
        default="workspace_pre_ops_tensor_accuracy_verified",
        help="label only; the script cannot infer which fused .run is installed",
    )
    args = parser.parse_args()

    if args.k % 64 or args.n % 64:
        raise ValueError("MXFP8 x MXFP4 business path requires K and N to be multiples of 64")
    if min(args.warmup, args.repeats, args.rounds) <= 0:
        raise ValueError("warmup, repeats and rounds must all be positive")
    groups = _parse_groups(args.group_list, args.m, args.experts)
    _require_runtime_apis()

    torch_npu.npu.set_device(args.device)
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

    print("=== Environment ===")
    print(f"  torch={torch.__version__}")
    print(f"  torch_npu={getattr(torch_npu, '__version__', 'unknown')}")
    print(f"  CANN_HOME={_find_cann_home()}")
    print(f"  ops-nn aclnnSituMxQuant provider={situ_provider}")
    print(f"  ops-nn aclnnGroupedMatmulSituQuant provider={fused_provider}")
    print(f"  fused implementation label={args.fused_label}")
    print("  NOTE: the fused label is not auto-detectable; source/install the old verified .run before execution.")

    x = torch.ones((args.m, args.k), dtype=torch.float8_e4m3fn).to(device)
    scale_b = torch.full(
        (args.experts, args.n, args.k // 64, 2), 127, dtype=torch.uint8, device=device
    )
    scale_a = torch.full((args.m, args.k // 64, 2), 127, dtype=torch.uint8, device=device)
    group_list = torch.tensor(groups, dtype=torch.int64, device=device)
    gmm_weight = _make_gmm_weight(args.experts, args.n, args.k, device)
    # Code 2 is +1.0 in E2M1; 0x22 packs two identical FP4 values.  This is the
    # exact ZN byte capacity [E,K/32,N/16,16,32 FP4] expected by the fused API.
    fused_weight = torch.full(
        (args.experts, args.k // 32, args.n // 16, 16, 16),
        0x22,
        dtype=torch.uint8,
        device=device,
    )

    print("=== Business descriptors ===")
    _print_tensor("x", x)
    _print_tensor("gmm_weight", gmm_weight)
    print(
        "  gmm storage  expected logical FP4 NZ="
        f"({args.experts},{args.k // 32},{args.n // 16},16,32)"
    )
    _print_tensor("scale_b", scale_b)
    _print_tensor("group_list", group_list)
    _print_tensor("scale_a", scale_a)
    print(f"  group lengths={groups}")

    def run_gmm() -> torch.Tensor:
        outputs = torch_npu.npu_grouped_matmul(
            [x],
            [gmm_weight],
            bias=None,
            scale=None,
            offset=None,
            antiquant_scale=[scale_b],
            antiquant_offset=None,
            per_token_scale=[scale_a],
            group_list=group_list,
            split_item=3,
            group_type=0,
            group_list_type=1,
            act_type=0,
            output_dtype=torch.bfloat16,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )
        return outputs[0]

    # Preflight every path before timing.  This catches signature, descriptor,
    # dtype and installed-package mismatches without contaminating timings.
    gmm_output = run_gmm()
    if tuple(gmm_output.shape) != (args.m, args.n) or gmm_output.dtype != torch.bfloat16:
        raise RuntimeError(
            f"GMM output must be BF16 [{args.m},{args.n}], got {gmm_output.dtype} {tuple(gmm_output.shape)}"
        )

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

    situ_output = run_situ_only()
    fused_output = run_fused()
    expected_y = (args.m, args.n // 2)
    expected_scale = (args.m, (args.n // 2 + 63) // 64, 2)
    for name, output in (("SituMxQuant", situ_output), ("fused", fused_output)):
        if tuple(output[0].shape) != expected_y or tuple(output[1].shape) != expected_scale:
            raise RuntimeError(
                f"{name} output shapes must be {expected_y}/{expected_scale}, got "
                f"{tuple(output[0].shape)}/{tuple(output[1].shape)}"
            )
    torch_npu.npu.synchronize()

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
            f"  {name:<38} median={stats['median_us']:.3f} us  "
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
    main()
