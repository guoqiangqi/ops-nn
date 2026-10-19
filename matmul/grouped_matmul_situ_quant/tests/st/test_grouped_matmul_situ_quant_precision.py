#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""A5-aligned MXFP8 x MXFP4 + SituMxQuant verification on Ascend 950.

The script uses uint8 raw-code carriers for E4M3/E2M1/E8M0. This keeps it
usable with torch_npu releases that expose ACL dtype 293 but no matching
torch.dtype object.

One-command suites:
  python test_grouped_matmul_situ_quant_precision.py --suite regression
  python test_grouped_matmul_situ_quant_precision.py --suite all-business
  python test_grouped_matmul_situ_quant_precision.py --suite all

The business suite includes the A5 baseline E=28,M=1539,K=3584,N=6144 and the
historical E=14 shapes. The largest cases need several GiB of host/device memory.
Pytest uses GMSQ_MX_SUITE=regression|business|all-business|all.

Default precision oracle: installed CANN GMM -> ops-nn SituMxQuant, NOT the
CPU SiTU approximation. Both paths share exactly the same input buffers.
Install the latest fused + SituMxQuant package before running. JIT compilation
only builds API adapters; it does not rebuild or replace installed kernels.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from device_health import (DEVICE_FAILURE_EXIT, is_device_failure, preflight_device,
                           report_device_failure)

import numpy as np
import torch

try:
    import pytest
except ImportError:
    class _NoPytest:
        class mark:
            @staticmethod
            def parametrize(*args, **kwargs):
                def decorator(func):
                    return func
                return decorator

        @staticmethod
        def skip(reason):
            raise RuntimeError(reason)

    pytest = _NoPytest()


BETA = 4.0
LINEAR_BETA = 25.0
BUSINESS_E = 14
BUSINESS_K = 3584
BUSINESS_N = 6144
MX_FP8_E4M3_CODES = np.asarray([0x30, 0x38, 0xB8, 0x40], dtype=np.uint8)
MX_FP4_E2M1_VALUES = np.asarray(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

_OP_CALL = None
_REFERENCE_CALLS = None
INPUT_PATTERN_ROWS = 7


def _vendor_include_and_lib_dirs(cann_path):
    include_dirs, lib_dirs, candidates = [], [], []
    for path in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if path.strip() and os.path.isdir(path.strip()):
            candidates.append(path.strip())
    vendors_dir = os.path.join(cann_path, "opp", "vendors")
    if os.path.isdir(vendors_dir):
        candidates += [os.path.join(vendors_dir, name) for name in sorted(os.listdir(vendors_dir))]
    for vendor_dir in candidates:
        inc = os.path.join(vendor_dir, "op_api", "include")
        lib = os.path.join(vendor_dir, "op_api", "lib")
        if os.path.isdir(inc):
            include_dirs.append(inc)
        if os.path.isdir(lib):
            lib_dirs.append(lib)
    return include_dirs, lib_dirs


def _jit_load_op_module():
    import torch_npu
    from torch.utils.cpp_extension import load

    torch_npu_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
    cann_path = os.environ.get("ASCEND_HOME_PATH", "")
    if not cann_path or not os.path.isdir(cann_path):
        cann_path = os.path.dirname(os.path.dirname(torch_npu_path))
    op_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    repo_root = os.path.dirname(os.path.dirname(op_dir))
    source = os.path.join(op_dir, "torch_extension", "csrc", "grouped_matmul_situ_quant.cpp")
    common_dir = os.path.join(repo_root, "torch_extension", "cann_ops_nn", "common")
    vendor_inc, vendor_lib = _vendor_include_and_lib_dirs(cann_path)
    include_paths = vendor_inc + [
        os.path.join(cann_path, "include"),
        os.path.join(cann_path, "include", "aclnnop"),
        os.path.join(torch_npu_path, "include"),
        os.path.join(torch_npu_path, "include", "third_party", "hccl", "inc"),
        os.path.join(torch_npu_path, "include", "third_party", "acl", "inc"),
        os.path.join(torch_npu_path, "include", "third_party", "op-plugin"),
        common_dir,
    ]
    ldflags = [f"-L{path}" for path in vendor_lib] + [
        f"-L{os.path.join(cann_path, 'lib64')}", "-lascendcl",
        f"-L{os.path.join(torch_npu_path, 'lib')}", "-ltorch_npu",
    ]
    cflags = ["-O3", "-w", "-fPIC", "-std=c++17"]
    cflags.append("-D_GLIBCXX_USE_CXX11_ABI=" + ("1" if torch._C._GLIBCXX_USE_CXX11_ABI else "0"))
    return load(name="grouped_matmul_situ_quant", sources=[source],
                extra_include_paths=include_paths, extra_cflags=cflags,
                extra_ldflags=ldflags, verbose=False)


def load_op():
    global _OP_CALL
    if _OP_CALL is not None:
        return _OP_CALL
    module = _jit_load_op_module()

    def jit_call(x, weight, scale_b, scale_a, group_list, beta, linear_beta,
                 activate_left, group_list_type, weight_dims):
        return module.grouped_matmul_situ_quant(
            x, weight, scale_b, scale_a, group_list, beta, linear_beta,
            activate_left, group_list_type, weight_dims)
    _OP_CALL = jit_call
    return _OP_CALL


def load_single_ops():
    """Use public ACLNN APIs, sharing the fusion's raw buffers without a cast."""
    global _REFERENCE_CALLS
    if _REFERENCE_CALLS is None:
        perf_dir = Path(__file__).resolve().parents[1] / "perf"
        spec = importlib.util.spec_from_file_location(
            "gmsq_reference_loader", perf_dir / "benchmark_cann92_single_vs_fused.py")
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        gmm = loader._jit_load("gmsq_cann92_mx_reference", perf_dir / "csrc" / "gmm_mx_reference.cpp")
        # Compile the current repository adapter, rather than silently using
        # an older wheel's Python argument mapping. The installed .run still
        # supplies the actual standalone kernel.
        situ = loader._jit_load("gmsq_situ_mx_reference", loader.SITU_SOURCE)
        _REFERENCE_CALLS = (gmm.gmm, lambda x, beta, linear_beta, left:
                            situ.situ_mx_quant(x, beta, linear_beta, left, 36, "rint"))
    return _REFERENCE_CALLS


def pack_mxfp4_zn_carrier(codes):
    """Pack logical E2M1 codes [E,K,N] as [E,K/32,N/16,16,16] bytes."""
    e, k, n = codes.shape
    if k % 32 or n % 16:
        raise ValueError("MXFP4 ZN packing requires K%32==0 and N%16==0")
    zn = codes.reshape(e, k // 32, 32, n // 16, 16).transpose(0, 1, 3, 4, 2)
    return torch.from_numpy(np.ascontiguousarray(
        (zn[..., 0::2] & np.uint8(0xF)) | ((zn[..., 1::2] & np.uint8(0xF)) << np.uint8(4))))


def make_mxfp4_zn_carrier(e, k, n):
    packed = np.empty((e, k // 32, n // 16, 16, 16), dtype=np.uint8)
    rng = np.random.default_rng(20261017)
    for expert in range(e):
        # Do not repeat columns every 16 values: that made gate and up
        # identical for every supported N/2 and hid half-selection mistakes.
        kk = rng.integers(0, 16, (k, 1), dtype=np.uint8)
        nn = rng.integers(0, 16, (1, n), dtype=np.uint8)
        codes = ((kk + nn + expert) & 0xF).astype(np.uint8)[None, ...]
        packed[expert] = pack_mxfp4_zn_carrier(codes).numpy()[0]
    return torch.from_numpy(packed)


def unpack_mxfp4_zn_expert(packed_expert, k, n):
    raw = packed_expert.numpy()
    zn = np.empty((k // 32, n // 16, 16, 32), dtype=np.uint8)
    zn[..., 0::2] = raw & np.uint8(0xF)
    zn[..., 1::2] = raw >> np.uint8(4)
    return np.ascontiguousarray(zn.transpose(0, 3, 1, 2).reshape(k, n))


def _balanced_groups(total_m, experts=BUSINESS_E):
    quotient, remainder = divmod(total_m, experts)
    return [quotient + (idx < remainder) for idx in range(experts)]


def _case(name, e, m, k, n, groups, linear_beta=LINEAR_BETA, activate_left=True):
    return name, e, m, k, n, groups, BETA, linear_beta, activate_left


REGRESSION_CASES = [
    _case("single_row", 1, 1, 256, 64, [1]),
    _case("empty_experts", 4, 16, 256, 64, [0, 8, 0, 8]),
    _case("uneven_groups", 3, 37, 512, 128, [3, 30, 4]),
    _case("mx_m_tail_baseM", 2, 300, 512, 256, [256, 44]),
    # With GMSQ_TILE_POLICY=legacy, H=3072 uses N96. Keep this reproducer
    # for that A/B branch; aligned mode intentionally uses N192 instead.
    _case("mx_n96_scale_overlap", 2, 55, 256, 6144, [27, 28]),
    _case("linear_beta_off", 2, 32, 256, 64, [16, 16], linear_beta=0.0),
    _case("activate_right", 2, 32, 256, 64, [16, 16], activate_left=False),
    _case("mx_scale_variation", 3, 37, 512, 128, [0, 17, 20]),
    # Three M tiles on each Cube: exercise the shared UB ownership boundary,
    # rather than validating only the first tile of each core.
    _case("mx_shared_ub_reuse", 1, 513, 512, 6144, [513]),
    # The last expert has one real row. Loading its even Fixpipe padding
    # from GM used to cross the end of X/scaleA.
    _case("mx_odd_final_expert", 2, 3, 3584, 64, [2, 1]),
    # Wide ScaleB windows and the first KB after a 4096-K scale boundary.
    # E4 supplies enough global paired tiles for BOTH N192 and N256 policies.
    _case("mx_compact_k4096", 4, 256, 4096, 6144, [64, 64, 64, 64]),
    _case("mx_compact_k_tail4160", 4, 257, 4160, 6144, [65, 64, 64, 64]),
]

BUSINESS_CASES = [
    _case("a5_business_m1539_e28", 28, 1539, BUSINESS_K, BUSINESS_N, _balanced_groups(1539, 28)),
] + [
    _case(f"business_m{m}", BUSINESS_E, m, BUSINESS_K, BUSINESS_N, _balanced_groups(m))
    for m in (1, 128, 512, 1024, 21504, 25600, 516096, 512000)
]


def select_cases(suite):
    if suite == "regression":
        return list(REGRESSION_CASES)
    if suite == "business":
        return BUSINESS_CASES[:5]
    if suite == "all-business":
        return list(BUSINESS_CASES)
    if suite == "all":
        return list(REGRESSION_CASES) + list(BUSINESS_CASES)
    raise ValueError(f"unknown suite: {suite}")


def make_inputs(case):
    name, e, m, k, n, groups, *_ = case
    # The old period-4 input exactly cancelled the +/- period-16 weights.
    # Seven deterministic, non-periodic rows exercise nonzero outputs and row
    # tails while permitting a cheap independent CPU GMM check on huge cases.
    patterns = make_x_patterns(k)
    x = torch.from_numpy(patterns[np.arange(m) % INPUT_PATTERN_ROWS])
    weight = make_mxfp4_zn_carrier(e, k, n)
    scale_a = torch.full((m, k // 64, 2), 127, dtype=torch.uint8)
    # Match A5 descriptors exactly: scaleB=[E,N,K/64,2] (NCHW physical
    # storage), scaleA=[M,K/64,2] (NCL).  Both flatten to K/32 scales.
    scale_b = torch.full((e, n, k // 64, 2), 127, dtype=torch.uint8)
    if name == "mx_scale_variation":
        scale_a = torch.from_numpy((126 + (np.arange(m)[:, None, None] % INPUT_PATTERN_ROWS +
                                          np.arange(k // 32).reshape(1, k // 64, 2)) % 3).astype(np.uint8))
        scale_b = torch.from_numpy((126 + (np.arange(e)[:, None, None, None] +
                                          np.arange(n)[None, :, None, None] +
                                          np.arange(k // 32).reshape(1, 1, k // 64, 2)) % 3).astype(np.uint8))
    group_list = torch.tensor(groups, dtype=torch.int64)
    return x, weight, scale_b, scale_a, group_list


def make_x_patterns(k):
    indices = np.random.default_rng(20261016).integers(0, len(MX_FP8_E4M3_CODES), (INPUT_PATTERN_ROWS, k))
    return MX_FP8_E4M3_CODES[indices]


def fp8_values_match(actual_codes, expected_codes):
    """Keep the existing 11.2% bound, allowing only +0/-0 sign differences.

    A raw-code difference of 128 also occurs for +v versus -v, so it cannot
    be used as an unconditional exception. A zero reference must not accept
    an arbitrary nonzero result either.
    """
    actual = actual_codes.contiguous().view(torch.float8_e4m3fn).float()
    expected = expected_codes.contiguous().view(torch.float8_e4m3fn).float()
    error = (actual - expected).abs()
    rel_error = error / expected.abs().clamp_min(1.0e-6)
    both_zero = (actual == 0) & (expected == 0)
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    return finite & ((actual_codes == expected_codes) | both_zero | (rel_error <= 0.112))


def test_fp8_precision_guard_rejects_nonzero_sign_flip_and_zero_corruption():
    # E4M3 codes: +1=0x38, -1=0xb8, +0=0x00, -0=0x80.
    actual = torch.tensor([0x38, 0xb8, 0x80, 0x38, 0x00, 0x39], dtype=torch.uint8)
    expected = torch.tensor([0x38, 0x38, 0x00, 0x00, 0x38, 0x38], dtype=torch.uint8)
    # +1 -> 1.125 exceeds the existing 11.2% bound; do not relax it here.
    assert fp8_values_match(actual, expected).tolist() == [True, False, True, False, False, False]


def run_mx_case(case, row_chunk=1024):
    name, e, m, k, n, groups, beta, linear_beta, activate_left = case
    assert k % 64 == 0 and n % 64 == 0
    assert len(groups) == e and sum(groups) == m and all(value >= 0 for value in groups)
    x, weight_cpu, scale_b, scale_a, group_list = make_inputs(case)
    inputs = [tensor.npu() for tensor in (x, weight_cpu, scale_b, scale_a, group_list)]
    diagnostic_stage = int(os.environ.get("GMSQ_DIAGNOSTIC_STAGE", "0"))
    if diagnostic_stage:
        print(f"[DIAGNOSTIC-LAUNCH] {name}: stage={diagnostic_stage}; NOT an accuracy test", flush=True)
        y_probe, _ = load_op()(*inputs, beta, linear_beta, activate_left, 1, (e, k, n))
        torch.npu.synchronize()
        marker = y_probe.reshape(-1)[:6].cpu().view(torch.uint8).tolist()
        expected = [0x47, 0x4d, 0x53, 0x51, 5, diagnostic_stage]
        if marker != expected:
            raise RuntimeError(f"Installed kernel diagnostic marker mismatch: {marker}, expected {expected}. "
                               "Rebuild/install/source the matching ops-nn AND ops-tensor v5 sources.")
        print(f"[DIAGNOSTIC-SYNC-PASS] {name}: device v5 stage={diagnostic_stage}; "
              "NO accuracy/performance conclusion", flush=True)
        return
    gmm_call, situ_call = load_single_ops()
    print(f"[BASELINE-GMM] {name}", flush=True)
    gmm_npu = gmm_call(*inputs, [e, k, n])
    torch.npu.synchronize()
    check_gmm_reference(case, gmm_npu, weight_cpu, scale_a, scale_b, row_chunk)
    print(f"[BASELINE-SITU] {name}", flush=True)
    y_ref, scale_ref = situ_call(gmm_npu, beta, linear_beta, activate_left)
    torch.npu.synchronize()
    del gmm_npu
    print(f"[FUSED] {name}", flush=True)
    y_npu, scale_npu = load_op()(*inputs, beta, linear_beta, activate_left, 1, (e, k, n))
    torch.npu.synchronize()
    assert tuple(y_npu.shape) == (m, n // 2)
    assert tuple(scale_npu.shape) == (m, (n // 2 + 63) // 64, 2)
    compare_quantized_outputs(name, y_npu, scale_npu, y_ref, scale_ref, row_chunk)


def check_gmm_reference(case, gmm_npu, weight_cpu, scale_a, scale_b, row_chunk):
    """Check the baseline's input packing against independent FP32 -> BF16 math.

    This validates GMM descriptors/data, NOT the fusion's hidden L0C values.
    The fusion has no intermediate-output interface.
    """
    name, e, m, k, n, groups, *_ = case
    patterns = torch.from_numpy(make_x_patterns(k)).view(torch.float8_e4m3fn).float().numpy()
    offsets = np.concatenate(([0], np.cumsum(groups))).astype(np.int64)
    nonzero = 0
    for expert in range(e):
        row_start, row_end = int(offsets[expert]), int(offsets[expert + 1])
        if row_end <= row_start:
            continue
        codes = unpack_mxfp4_zn_expert(weight_cpu[expert], k, n)
        weight = MX_FP4_E2M1_VALUES[codes]
        b_exp = scale_b[expert].numpy().reshape(n, k // 32).astype(np.int16) - 127
        weight *= np.repeat(np.exp2(b_exp).T, 32, axis=0)
        # ScaleA repeats with the same seven-row pattern as X. For a short
        # case, calculate only pattern rows that actually occur.
        pattern_count = min(m, INPUT_PATTERN_ROWS)
        a_exp = scale_a[:pattern_count].numpy().reshape(pattern_count, k // 32).astype(np.int16) - 127
        scaled_x = patterns[:pattern_count] * np.repeat(np.exp2(a_exp), 32, axis=1)
        expected = torch.from_numpy(scaled_x @ weight).to(torch.bfloat16).float()
        nonzero += int(torch.count_nonzero(expected))
        del codes, weight
        for begin in range(row_start, row_end, row_chunk):
            end = min(begin + row_chunk, row_end)
            expected_rows = expected[torch.arange(begin, end) % INPUT_PATTERN_ROWS]
            actual = gmm_npu[begin:end].cpu().float()
            # A separate BF16 check, not a relaxation of the FP8 criterion.
            ok = torch.isfinite(actual) & torch.isclose(actual, expected_rows, rtol=0.01, atol=1.e-5)
            if not bool(ok.all()):
                first = torch.nonzero(~ok)[0].tolist()
                raise AssertionError(f"baseline GMM/CPU mismatch: expert={expert} row={begin + first[0]} "
                                     f"col={first[1]} actual={actual[tuple(first)].item()} "
                                     f"expected={expected_rows[tuple(first)].item()}")
    assert nonzero > 0, "degenerate all-zero GMM test data"
    print(f"[BASELINE-GMM-PASS] {name}: packing/scale checked against CPU, nonzero probes={nonzero}", flush=True)


def _raw_cpu(tensor):
    return tensor.cpu().contiguous().view(torch.uint8)


def dequantize_codes(y, scale):
    width = y.shape[-1]
    exponents = scale.reshape(scale.shape[0], -1)[:, :(width + 31) // 32].int() - 127
    return y.contiguous().view(torch.float8_e4m3fn).float() * torch.repeat_interleave(
        torch.exp2(exponents.float()), 32, dim=1)[:, :width]


def compare_quantized_outputs(name, actual_y, actual_scale, expected_y, expected_scale, row_chunk=1024):
    assert tuple(actual_y.shape) == tuple(expected_y.shape), "FP8 output shape mismatch"
    assert tuple(actual_scale.shape) == tuple(expected_scale.shape), "E8M0 output shape mismatch"
    bad_y = bad_scale = bad_effective = diff_y = diff_scale = total_y = 0
    first_reported = False
    for begin in range(0, actual_y.shape[0], row_chunk):
        end = min(begin + row_chunk, actual_y.shape[0])
        ay, sy = _raw_cpu(actual_y[begin:end]), _raw_cpu(actual_scale[begin:end])
        ey, es = _raw_cpu(expected_y[begin:end]), _raw_cpu(expected_scale[begin:end])
        y_ok = fp8_values_match(ay, ey)
        scale_ok = (sy.int() - es.int()).abs() <= 1
        av, ev = dequantize_codes(ay, sy), dequantize_codes(ey, es)
        effective_ok = torch.isfinite(av) & torch.isfinite(ev) & (
            (av == ev) | ((av - ev).abs() <= 0.112 * ev.abs()))
        bad_y += int((~y_ok).sum())
        bad_scale += int((~scale_ok).sum())
        bad_effective += int((~effective_ok).sum())
        diff_y += int((ay != ey).sum())
        diff_scale += int((sy != es).sum())
        total_y += ay.numel()
        if not first_reported and (not bool(y_ok.all()) or not bool(effective_ok.all())):
            row, col = torch.nonzero(~(y_ok & effective_ok))[0].tolist()
            sidx = col // 32
            print(f"[FIRST-MISMATCH] {name} row={begin + row} col={col} "
                  f"fusion_y=0x{int(ay[row,col]):02x} baseline_y=0x{int(ey[row,col]):02x} "
                  f"fusion_scale={int(sy.reshape(end-begin,-1)[row,sidx])} "
                  f"baseline_scale={int(es.reshape(end-begin,-1)[row,sidx])} "
                  f"fusion_value={float(av[row,col])} baseline_value={float(ev[row,col])}", flush=True)
            first_reported = True
    print(f"[COMPARE] {name}: FP8 bad={bad_y}/{total_y}, E8M0 bad={bad_scale}, "
          f"dequant bad={bad_effective}/{total_y}, raw differences y={diff_y} scale={diff_scale}", flush=True)
    assert not (bad_y or bad_scale or bad_effective), "latest fusion differs from CANN GMM -> SituMxQuant"
    print(f"[PASS] {name}: latest fusion vs actual standalone operators", flush=True)


def benchmark_case(case, warmup, repeats):
    import torch_npu  # noqa: F401
    name, e, m, k, n, groups, beta, linear_beta, activate_left = case
    x, weight, scale_b, scale_a, group_list = [tensor.npu() for tensor in make_inputs(case)]
    op = load_op()
    for _ in range(warmup):
        op(x, weight, scale_b, scale_a, group_list, beta, linear_beta,
           activate_left, 1, (e, k, n))
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        op(x, weight, scale_b, scale_a, group_list, beta, linear_beta,
           activate_left, 1, (e, k, n))
    end.record()
    torch.npu.synchronize()
    latency_us = start.elapsed_time(end) * 1000.0 / repeats
    print(f"[PERF] {name}: {latency_us:.3f} us ({repeats} launches)")


def _skip_reason():
    try:
        import torch_npu  # noqa: F401
        if not torch.npu.is_available():
            return "NPU is unavailable"
        if not torch.npu.get_device_name().startswith("Ascend950"):
            return "requires Ascend 950"
    except Exception as exc:
        return f"torch_npu unavailable: {exc}"
    return None


_PYTEST_SUITE = os.environ.get("GMSQ_MX_SUITE", "regression")


@pytest.mark.parametrize("case", select_cases(_PYTEST_SUITE), ids=lambda item: item[0])
def test_grouped_matmul_situ_quant_mxfp8_mxfp4(case):
    reason = _skip_reason()
    if reason is not None:
        if is_device_failure(reason):
            pytest.exit(f"Device unavailable BEFORE operator execution: {reason}", returncode=DEVICE_FAILURE_EXIT)
        pytest.skip(reason)
    command = [sys.executable, str(Path(__file__).resolve()), "--only", case[0]]
    completed = subprocess.run(command, check=False)
    if completed.returncode == DEVICE_FAILURE_EXIT or completed.returncode < 0 or completed.returncode >= 128:
        pytest.exit(f"Device failure in {case[0]}; remaining cases NOT RUN", returncode=DEVICE_FAILURE_EXIT)
    assert completed.returncode == 0, f"isolated case {case[0]} failed, exit={completed.returncode}"


def run_isolated_cases(cases, benchmark, warmup, repeats, log_dir=None):
    """Isolate contexts, but STOP on device faults: isolation is not recovery."""
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for case in cases:
        name = case[0]
        command = [sys.executable, str(Path(__file__).resolve()), "--only", name,
                   "--warmup", str(warmup), "--repeats", str(repeats)]
        if benchmark:
            command.append("--benchmark")
        print(f"[ISOLATED] {name}", flush=True)
        if log_dir is None:
            status = subprocess.run(command, check=False).returncode
        else:
            # Each child owns a fresh runtime context and a separate first-
            # failure log. Do not buffer large device traces in the parent.
            log_path = log_dir / f"{name}.log"
            with log_path.open("w", encoding="utf-8") as stream:
                status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
            print(f"[LOG] {name}: {log_path}", flush=True)
        if status != 0:
            failed.append(name)
            print(f"[FAIL] {name}: child exit={status}", flush=True)
            if status == DEVICE_FAILURE_EXIT or status < 0 or status >= 128:
                report_device_failure(f"case={name}, child exit={status}")
                return DEVICE_FAILURE_EXIT
    if failed:
        print(f"{len(failed)} isolated case(s) failed: {failed}")
        return 1
    print(f"All {len(cases)} isolated case(s) passed.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Latest MX fusion vs CANN GMM -> ops-nn SituMxQuant")
    parser.add_argument("--check-guard", action="store_true",
                        help="check FP8 comparison acceptance on CPU without requiring an NPU")
    parser.add_argument("--suite", choices=("regression", "business", "all-business", "all"),
                        default="regression")
    parser.add_argument("--only", help="run one named case from any suite")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--diagnose-pipeline", action="store_true",
                        help="isolate MMAD/Fixpipe/SiTU/full path in fresh processes; stop on first failure")
    parser.add_argument("--diagnostic-stage", type=int, choices=(0, 1, 2, 3), help=argparse.SUPPRESS)
    parser.add_argument("--in-process", action="store_true",
                        help="reuse one NPU context; stop immediately at the first failure")
    parser.add_argument("--case-logs", type=Path, help="directory for one log per isolated case")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.diagnostic_stage is not None:
        if not args.only or args.benchmark or args.diagnose_pipeline:
            parser.error("internal --diagnostic-stage requires --only and excludes timing")
        os.environ["GMSQ_DIAGNOSTIC_STAGE"] = str(args.diagnostic_stage)
    elif os.environ.get("GMSQ_DIAGNOSTIC_STAGE", "0") != "0":
        parser.error("unset GMSQ_DIAGNOSTIC_STAGE; use --diagnose-pipeline for explicit non-numerical diagnostics")
    if args.check_guard:
        test_fp8_precision_guard_rejects_nonzero_sign_flip_and_zero_corruption()
        print("FP8 precision guard passed; no NPU operator was executed.")
        return 0
    all_cases = REGRESSION_CASES + BUSINESS_CASES
    cases = select_cases(args.suite)
    if args.only:
        cases = [case for case in all_cases if case[0] == args.only]
        if not cases:
            raise SystemExit(f"ERROR: unknown case '{args.only}'")
    if args.diagnose_pipeline:
        if args.benchmark or args.in_process:
            parser.error("--diagnose-pipeline excludes timing and in-process execution")
        name = args.only or "mx_odd_final_expert"
        for stage, label in ((1, "prologue + paired MMAD"), (2, "+ Fixpipe/UB handoff"),
                             (3, "+ SiTU (no MX/output)"), (0, "full precision vs single operators")):
            print(f"[PIPELINE-DIAG] stage={stage}: {label}; case={name}", flush=True)
            command = [sys.executable, str(Path(__file__).resolve()), "--only", name,
                       "--diagnostic-stage", str(stage)]
            status = subprocess.run(command, check=False).returncode
            if status != 0:
                print(f"[PIPELINE-DIAG-STOP] stage={stage}: exit={status}; later stages NOT RUN. "
                      "A failing launch without a v5 marker does not attest the installed binary version.", flush=True)
                return DEVICE_FAILURE_EXIT if status < 0 or status >= 128 else status
        print("[PIPELINE-DIAG-PASS] stages completed AND full precision passed for this case only.")
        return 0
    if not args.only and not args.in_process:
        return run_isolated_cases(cases, args.benchmark, args.warmup, args.repeats, args.case_logs)
    reason = _skip_reason()
    if reason is not None:
        if is_device_failure(reason):
            report_device_failure(f"runtime initialization: {reason}")
            return DEVICE_FAILURE_EXIT
        raise SystemExit(f"ERROR: {reason}")
    failed = []
    for case in cases:
        try:
            preflight_device(torch)
            if args.benchmark:
                # Timing is allowed only after this same case passes accuracy.
                run_mx_case(case)
                benchmark_case(case, args.warmup, args.repeats)
            else:
                run_mx_case(case)
        except Exception as exc:
            failed.append(case[0])
            print(f"[FAIL] {case[0]}: {exc}", flush=True)
            traceback.print_exc()
            if is_device_failure(exc):
                report_device_failure(f"case={case[0]}")
                return DEVICE_FAILURE_EXIT
            # A stream/device fault is sticky. Continuing here cannot establish
            # independent correctness of the remaining shapes.
            break
    if failed:
        print(f"{len(failed)} case(s) failed: {failed}")
        return 1
    if args.diagnostic_stage:
        print(f"Diagnostic stage {args.diagnostic_stage} completed; numerical accuracy NOT tested.")
    else:
        print(f"All {len(cases)} case(s) passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
