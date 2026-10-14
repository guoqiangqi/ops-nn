#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""MXFP8 x MXFP4 precision and business-shape verification on Ascend 950.

The script uses uint8 raw-code carriers for E4M3/E2M1/E8M0. This keeps it
usable with torch_npu releases that expose ACL dtype 293 but no matching
torch.dtype object.

One-command suites:
  python test_grouped_matmul_situ_quant_precision.py --suite regression
  python test_grouped_matmul_situ_quant_precision.py --suite all-business
  python test_grouped_matmul_situ_quant_precision.py --suite all

The all-business suite covers M=1,128,512,1024,21504,25600,516096,512000 with
E=14, K=3584 and N=6144. The last two cases need several GiB of host/device
memory. Pytest uses GMSQ_MX_SUITE=regression|business|all-business|all.
"""

import argparse
import os
import sys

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
MX_FP8_E4M3_VALUES = np.asarray([0.5, 1.0, -1.0, 2.0], dtype=np.float32)
MX_FP4_E2M1_VALUES = np.asarray(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

_OP_CALL = None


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
    try:
        from cann_ops_nn.ops.matmul.grouped_matmul_situ_quant import grouped_matmul_situ_quant as wheel_op

        def wheel_call(x, weight, scale_b, scale_a, group_list, beta, linear_beta,
                       activate_left, group_list_type, weight_dims):
            return wheel_op(x, weight, scale_b, scale_a, group_list, beta=beta,
                            linear_beta=linear_beta, activate_left=activate_left,
                            group_list_type=group_list_type, weight_dims=list(weight_dims))
        _OP_CALL = wheel_call
    except Exception:
        module = _jit_load_op_module()

        def jit_call(x, weight, scale_b, scale_a, group_list, beta, linear_beta,
                     activate_left, group_list_type, weight_dims):
            return module.grouped_matmul_situ_quant(
                x, weight, scale_b, scale_a, group_list, beta, linear_beta,
                activate_left, group_list_type, weight_dims)
        _OP_CALL = jit_call
    return _OP_CALL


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
    kk = np.arange(k, dtype=np.uint16)[:, None]
    nn = np.arange(n, dtype=np.uint16)[None, :]
    for expert in range(e):
        codes = ((kk + nn + expert) & 0xF).astype(np.uint8)[None, ...]
        packed[expert] = pack_mxfp4_zn_carrier(codes).numpy()[0]
    return torch.from_numpy(packed)


def unpack_mxfp4_zn_expert(packed_expert, k, n):
    raw = packed_expert.numpy()
    zn = np.empty((k // 32, n // 16, 16, 32), dtype=np.uint8)
    zn[..., 0::2] = raw & np.uint8(0xF)
    zn[..., 1::2] = raw >> np.uint8(4)
    return np.ascontiguousarray(zn.transpose(0, 3, 1, 2).reshape(k, n))


def situ_quant_reference(x_bf16, beta, linear_beta, activate_left):
    gate, up = x_bf16.float().chunk(2, dim=-1)
    if not activate_left:
        gate, up = up, gate
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta > 0:
        up = linear_beta * torch.tanh(up / linear_beta)
    situ = gate * up
    scale = situ.abs().amax(dim=-1) / 127.0
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    y = torch.round(situ / scale.unsqueeze(-1)).clamp(-128, 127).to(torch.int8)
    return y, scale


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
    _case("linear_beta_off", 2, 32, 256, 64, [16, 16], linear_beta=0.0),
    _case("activate_right", 2, 32, 256, 64, [16, 16], activate_left=False),
]

BUSINESS_CASES = [
    _case(f"business_m{m}", BUSINESS_E, m, BUSINESS_K, BUSINESS_N, _balanced_groups(m))
    for m in (1, 128, 512, 1024, 21504, 25600, 516096, 512000)
]


def select_cases(suite):
    if suite == "regression":
        return list(REGRESSION_CASES)
    if suite == "business":
        return BUSINESS_CASES[:4]
    if suite == "all-business":
        return list(BUSINESS_CASES)
    if suite == "all":
        return list(REGRESSION_CASES) + list(BUSINESS_CASES)
    raise ValueError(f"unknown suite: {suite}")


def make_inputs(case):
    _, e, m, k, n, groups, *_ = case
    x = torch.from_numpy(np.resize(MX_FP8_E4M3_CODES, (m, k)).copy())
    weight = make_mxfp4_zn_carrier(e, k, n)
    scale_a = torch.full((m, k // 64, 2), 127, dtype=torch.uint8)
    scale_b = torch.full((e, n, k // 32), 127, dtype=torch.uint8)
    group_list = torch.tensor(groups, dtype=torch.int64)
    return x, weight, scale_b, scale_a, group_list


def run_mx_case(case, row_chunk=4096):
    name, e, m, k, n, groups, beta, linear_beta, activate_left = case
    assert k % 64 == 0 and n % 64 == 0
    assert len(groups) == e and sum(groups) == m and all(value >= 0 for value in groups)
    x, weight_cpu, scale_b, scale_a, group_list = make_inputs(case)
    y_npu, scale_npu = load_op()(
        x.npu(), weight_cpu.npu(), scale_b.npu(), scale_a.npu(), group_list.npu(),
        beta, linear_beta, activate_left, 1, (e, k, n))
    assert tuple(y_npu.shape) == (m, n // 2)
    assert tuple(scale_npu.shape) == (m,)

    x_row = np.resize(MX_FP8_E4M3_VALUES, (1, k)).copy()
    offsets = np.concatenate(([0], np.cumsum(groups))).astype(np.int64)
    max_y_diff, max_scale_rel = 0, 0.0
    for expert in range(e):
        row_start, row_end = int(offsets[expert]), int(offsets[expert + 1])
        if row_end <= row_start:
            continue
        codes = unpack_mxfp4_zn_expert(weight_cpu[expert], k, n)
        gmm_row = torch.from_numpy(x_row @ MX_FP4_E2M1_VALUES[codes]).to(torch.bfloat16)
        y_ref, scale_ref = situ_quant_reference(gmm_row, beta, linear_beta, activate_left)
        del codes, gmm_row
        for begin in range(row_start, row_end, row_chunk):
            end = min(begin + row_chunk, row_end)
            rows = end - begin
            actual_y = y_npu[begin:end].cpu()
            actual_scale = scale_npu[begin:end].cpu()
            expected_y = y_ref.expand(rows, -1)
            expected_scale = scale_ref.expand(rows)
            y_diff = (actual_y.int() - expected_y.int()).abs()
            scale_rel = ((actual_scale - expected_scale).abs() /
                         expected_scale.abs().clamp_min(1e-30))
            max_y_diff = max(max_y_diff, int(y_diff.max()) if y_diff.numel() else 0)
            max_scale_rel = max(max_scale_rel, float(scale_rel.max()) if scale_rel.numel() else 0.0)
            if bool((y_diff > 1).any()) or bool(((actual_scale - expected_scale).abs() >
                                                (5e-3 * expected_scale.abs() + 1e-5)).any()):
                bad_rows = torch.nonzero((y_diff > 1).any(dim=1)).flatten()
                print(f"[FAIL-DETAIL] {name} expert={expert} rows=[{begin}:{end}) "
                      f"max_y_diff={int(y_diff.max())} bad_rows={bad_rows[:16].tolist()}")
            torch.testing.assert_close(actual_y, expected_y, rtol=0, atol=1)
            torch.testing.assert_close(actual_scale, expected_scale, rtol=5e-3, atol=1e-5)
    print(f"[PASS] {name}: E={e} M={m} K={k} N={n}, "
          f"y max|diff|={max_y_diff}, scale max rel={max_scale_rel:.3e}")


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
        pytest.skip(reason)
    run_mx_case(case)


def main():
    parser = argparse.ArgumentParser(description="MXFP8 x MXFP4 GMSQ verification")
    parser.add_argument("--suite", choices=("regression", "business", "all-business", "all"),
                        default="regression")
    parser.add_argument("--only", help="run one named case from any suite")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    reason = _skip_reason()
    if reason is not None:
        raise SystemExit(f"ERROR: {reason}")
    all_cases = REGRESSION_CASES + BUSINESS_CASES
    cases = select_cases(args.suite)
    if args.only:
        cases = [case for case in all_cases if case[0] == args.only]
        if not cases:
            raise SystemExit(f"ERROR: unknown case '{args.only}'")
    failed = []
    for case in cases:
        try:
            if args.benchmark:
                benchmark_case(case, args.warmup, args.repeats)
            else:
                run_mx_case(case)
        except Exception as exc:
            failed.append(case[0])
            print(f"[FAIL] {case[0]}: {exc}")
    if failed:
        print(f"{len(failed)} case(s) failed: {failed}")
        return 1
    print(f"All {len(cases)} case(s) passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
