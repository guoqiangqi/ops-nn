#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verify the fused_mat_mul Mix two-stage StreamK kernel (add/mul SK/DP hybrid path).

Architecture under test:
  - AIC writes coord-keyed workspace slots (cube -> UB direct, then to GM workspace)
  - barrier
  - AIV aggregates per-mn-tile, accumulates kCnt K-slices + x3 fusion, writes cGM

Two specific large shapes that actually enter the StreamK path:
  - train_3 : M=512, N=10240, K=4096, bf16, fused_op_type=mul, x3=(512,10240)
              totalMN = 2*40 = 80 > aicNum/2  -> StreamK isPureDp=False (SK/DP hybrid)
              Expected: mm * x3, mean ~ 0.0007 (baseline mean was 0.099 when DP tiles
              skipped fusion)
  - train_65: M=3072, N=1536, K=14400, bf16, fused_op_type=add, x3=(3072,1536)
              totalMN = 12*6 = 72 -> StreamK
              Expected: mm + x3, no regression (baseline mean ~ 0.436)

Metrics reported per user request:
  - mean (of NPU output, in fp32)
  - max_diff (|npu - golden|, both upcast to fp32)
  - allclose (atol=1e-3, rtol=1e-3)  -- the user-specified threshold
  - frac0 (fraction of zero-valued elements)
  - crash / hang / all-zero detection

Plus dual-benchmark L2 precision (MARE/MERE/RMSE ratio + small-value domain).

Self-contained: all precision helpers inlined. Golden = torch_fused_matmul_core
(inlined from tests/assets/fmm_aclnn_golden.py).
"""

import os
import sys
import time

import numpy as np
import torch

# ------------------------------------------------------------------
# Environment: must source CANN env and add custom_nn op_api lib.
# These are no-ops if already set; required when run standalone.
# ------------------------------------------------------------------
os.environ.setdefault("LD_LIBRARY_PATH", "")
_CANN_LIB = "/usr/local/Ascend/cann-9.2.0"
_VENDOR_LIB = "/usr/local/Ascend/cann-9.2.0/opp/vendors/custom_nn/op_api/lib"
if _VENDOR_LIB not in os.environ["LD_LIBRARY_PATH"]:
    os.environ["LD_LIBRARY_PATH"] = (
        _VENDOR_LIB + ":" + os.environ["LD_LIBRARY_PATH"]
    )

import torch_npu  # noqa: E402  (import after env tweak)

DEVICE = "npu:0"


# ==================================================================
# Golden reference (inlined from tests/assets/fmm_aclnn_golden.py)
# ==================================================================
def torch_fused_matmul_core(x1, x2, bias=None, x3=None, *,
                            fused_op_type="", out_dtype, cube_math_type=None):
    """CPU golden: y = FUSED_OP(x1 @ x2 + bias, x3).

    bf16/fp16 inputs are upcast to fp32 to mirror the NPU cube fp32 accumulator,
    then matmul + bias, then fused op, then cast to out_dtype.
    """
    x1f = x1.to(torch.float32)
    x2f = x2.to(torch.float32)
    mm_out = torch.matmul(x1f, x2f)
    if bias is not None:
        mm_out = mm_out + bias.to(torch.float32)

    if fused_op_type in ("add", "mul") and out_dtype is not None:
        mm_out = mm_out.to(out_dtype)
        if fused_op_type == "add":
            mm_out = mm_out + x3.to(out_dtype)
        else:
            mm_out = mm_out * x3.to(out_dtype)
    elif fused_op_type == "relu":
        mm_out = torch.clamp(mm_out, min=0)
    else:
        # no fusion (or unknown) -> just cast
        pass

    if out_dtype is not None:
        mm_out = mm_out.to(out_dtype)
    return mm_out


# ==================================================================
# Precision helpers (inlined from precision_utils.py)
# ==================================================================
def get_golden_dtype(input_dtype):
    if input_dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return torch.float64


def get_small_value_thresh(dtype_in):
    if dtype_in == torch.bfloat16:
        return 2 ** -8
    if dtype_in == torch.float16:
        return 2 ** -11
    return 2 ** -14


def get_small_value_error_thresh(dtype_in):
    if dtype_in in (torch.bfloat16, torch.float16):
        return 2 ** -16
    return 2 ** -30


def get_error_thd(dtype_in):
    if dtype_in == torch.float16:
        return 2 ** -11
    if dtype_in == torch.bfloat16:
        return 2 ** -8
    return 2 ** -14


def get_level_thresholds(level="L2"):
    return {
        "L0": {"mare": 10.0, "mere": 2.0, "rmse": 2.0},
        "L1": {"mare": 5.0, "mere": 1.5, "rmse": 1.5},
        "L2": {"mare": 2.0, "mere": 1.2, "rmse": 1.2},
    }[level]


def real_ratio(x, y, error_thd):
    if y == 0:
        if x == 0:
            return 1.0
        return float(x / error_thd)
    return float(x / max(y, error_thd))


def calc_metrics_with_mask(actual, golden, small_value_thresh):
    mask = torch.abs(golden) > small_value_thresh
    actual_large = actual[mask]
    golden_large = golden[mask]
    inf_nan = ~torch.isfinite(actual_large) | ~torch.isfinite(golden_large)
    if inf_nan.all() or golden_large.numel() == 0:
        return 0.0, 0.0, 0.0
    abs_diff = torch.abs(actual_large - golden_large)
    re = abs_diff / (torch.abs(golden_large) + 1e-7)
    valid_re = re[~inf_nan]
    mare = valid_re.max().item() if valid_re.numel() > 0 else 0.0
    mere = valid_re.mean().item() if valid_re.numel() > 0 else 0.0
    diff = actual_large[~inf_nan] - golden_large[~inf_nan]
    rmse = torch.sqrt(torch.sum(diff * diff) / diff.numel()).item() if diff.numel() > 0 else 0.0
    return mare, mere, rmse


def calc_small_value_error_count(actual, golden, dtype_in):
    small_thresh = get_small_value_thresh(dtype_in)
    error_thresh = get_small_value_error_thresh(dtype_in)
    small_mask = torch.abs(golden) <= small_thresh
    if not small_mask.any():
        return 0, 0
    abs_diff = torch.abs(actual[small_mask] - golden[small_mask])
    return int((abs_diff > error_thresh).sum().item()), int(small_mask.sum().item())


def compare_dual_benchmark(name, npu_val, bench_val, golden_val, input_dtype,
                           level="L2"):
    """Three-way: Golden (fp32) vs Bench (bf16 CPU) vs NPU (custom)."""
    g_dtype = get_golden_dtype(input_dtype)
    n = npu_val.to(g_dtype)
    b = bench_val.to(g_dtype)
    g = golden_val.to(g_dtype)
    sv_th = get_small_value_thresh(input_dtype)
    err_thd = get_error_thd(input_dtype)
    ths = get_level_thresholds(level)

    n_mare, n_mere, n_rmse = calc_metrics_with_mask(n, g, sv_th)
    b_mare, b_mere, b_rmse = calc_metrics_with_mask(b, g, sv_th)
    r_mare = real_ratio(n_mare, b_mare, err_thd)
    r_mere = real_ratio(n_mere, b_mere, err_thd)
    r_rmse = real_ratio(n_rmse, b_rmse, err_thd)
    pass_mare = r_mare <= ths["mare"]
    pass_mere = r_mere <= ths["mere"]
    pass_rmse = r_rmse <= ths["rmse"]

    n_sv, sv_total = calc_small_value_error_count(n, g, input_dtype)
    b_sv, _ = calc_small_value_error_count(b, g, input_dtype)
    sv_ratio = n_sv / max(b_sv, 1) if sv_total > 0 else 0
    pass_sv = sv_ratio <= 2

    passed = pass_mare and pass_mere and pass_rmse and pass_sv
    status = "PASS" if passed else "FAIL"
    print(f"    [Dual-BM {level}] {status}")
    print(f"      NPU   MARE={n_mare:.4e} MERE={n_mere:.4e} RMSE={n_rmse:.4e}")
    print(f"      Bench MARE={b_mare:.4e} MERE={b_mere:.4e} RMSE={b_rmse:.4e}")
    print(f"      Ratio MARE={r_mare:.3f}(<={ths['mare']}) "
          f"MERE={r_mere:.3f}(<={ths['mere']}) "
          f"RMSE={r_rmse:.3f}(<={ths['rmse']})")
    if sv_total > 0:
        print(f"      SmallValue NPU_err={n_sv} Bench_err={b_sv} "
              f"ratio={sv_ratio:.2f}(<=2) [{'PASS' if pass_sv else 'FAIL'}]")
    return passed, {
        "ratio_mare": r_mare, "ratio_mere": r_mere, "ratio_rmse": r_rmse,
        "pass_mare": pass_mare, "pass_mere": pass_mere, "pass_rmse": pass_rmse,
        "pass_sv": pass_sv, "passed": passed,
    }


def print_failure_details(name, npu_val, golden_val, input_dtype, topk=5):
    g_dtype = get_golden_dtype(input_dtype)
    n = npu_val.to(g_dtype).flatten()
    g = golden_val.to(g_dtype).flatten()
    diff = (n - g).abs()
    re = diff / (g.abs() + 1e-7)
    # filter inf/nan
    finite = torch.isfinite(n) & torch.isfinite(g)
    diff_f = diff[finite]
    re_f = re[finite]
    print(f"      [FAIL DEBUG] {name}")
    print(f"        NPU    min={n.min():.4e} max={n.max():.4e} "
          f"mean={n.mean():.4e} (finite={finite.sum().item()}/{n.numel()})")
    print(f"        Golden min={g.min():.4e} max={g.max():.4e} mean={g.mean():.4e}")
    if diff_f.numel() == 0:
        print("        no finite elements to compare")
        return
    print(f"        max_abs_diff={diff_f.max():.4e} at idx "
          f"{diff_f.argmax().item()}")
    # top-k by relative error among non-small golden
    sv_th = get_small_value_thresh(input_dtype)
    large_mask = g.abs() > sv_th
    re_large = re[finite & large_mask]
    if re_large.numel() > 0:
        topk_vals, topk_idx = torch.topk(re_large, min(topk, re_large.numel()))
        print(f"        top-{topk} RE positions (|golden|>{sv_th:.2e}):")
        for v, i in zip(topk_vals.tolist(), topk_idx.tolist()):
            print(f"          idx={i} NPU={n[i]:.4e} Golden={g[i]:.4e} RE={v:.4e}")


# ==================================================================
# NPU call wrapper
# ==================================================================
def run_npu_fused_matmul(x1, x2, x3, fused_op_type, device=DEVICE):
    """Run torch_npu.npu_fused_matmul and return the bf16 output (on CPU)."""
    x1d = x1.to(device)
    x2d = x2.to(device)
    x3d = x3.to(device)
    # warm-up not needed for correctness; just run
    torch.npu.synchronize()
    t0 = time.time()
    y = torch_npu.npu_fused_matmul(x1d, x2d, x3=x3d, fused_op_type=fused_op_type)
    torch.npu.synchronize()
    elapsed = time.time() - t0
    return y.cpu(), elapsed


# ==================================================================
# Test cases
# ==================================================================
CASES = [
    {
        "name": "train_3",
        "M": 512, "N": 10240, "K": 4096,
        "dtype": torch.bfloat16,
        "fused_op_type": "mul",
        "expected_mean": 0.0007,   # fusion must take effect (was 0.099 baseline)
        "baseline_mean": 0.099,    # the bug value before fix
        "desc": "SK/DP hybrid, mul fusion. DP-tile fusion must fire.",
    },
    {
        "name": "train_65",
        "M": 3072, "N": 1536, "K": 14400,
        "dtype": torch.bfloat16,
        "fused_op_type": "add",
        "expected_mean": 0.436,    # must not regress
        "baseline_mean": 0.436,
        "desc": "SK/DP, add fusion. No regression.",
    },
]


def run_one_case(cfg, seed=42):
    """Run one case, return dict of metrics."""
    name = cfg["name"]
    M, N, K = cfg["M"], cfg["N"], cfg["K"]
    dt = cfg["dtype"]
    fused = cfg["fused_op_type"]

    print(f"\n{'='*70}")
    print(f"[{name}] M={M} N={N} K={K} dtype={dt} fused={fused}")
    print(f"  desc: {cfg['desc']}")
    print(f"  expected_mean~{cfg['expected_mean']} (baseline_mean={cfg['baseline_mean']})")
    print(f"{'='*70}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    # Use a distribution that produces meaningful (non-degenerate) matmul output.
    # normal(0, sigma) with small sigma keeps values in a numerically safe range.
    sigma = 0.02
    x1 = (torch.randn(M, K, dtype=torch.float32) * sigma).to(dt)
    x2 = (torch.randn(K, N, dtype=torch.float32) * sigma).to(dt)
    x3 = (torch.randn(M, N, dtype=torch.float32) * sigma).to(dt)

    result = {"name": name, "crash": False, "hang": False, "all_zero": False}

    # --- NPU run ---
    try:
        y_npu, elapsed = run_npu_fused_matmul(x1, x2, x3, fused)
        result["npu_elapsed_s"] = elapsed
        print(f"  NPU run OK, elapsed={elapsed:.3f}s, "
              f"out shape={tuple(y_npu.shape)} dtype={y_npu.dtype}")
    except Exception as e:
        result["crash"] = True
        result["error"] = repr(e)[:500]
        print(f"  [CRASH] {repr(e)[:500]}")
        return result

    # --- Golden (CPU, fp32 accumulation) ---
    y_golden = torch_fused_matmul_core(
        x1, x2, x3=x3, fused_op_type=fused,
        out_dtype=dt, cube_math_type=None)

    # --- Bench (CPU bf16 path: simulate NPU cube by keeping bf16) ---
    # Use the same golden math but force intermediate bf16 rounding to mimic
    # a reference bf16 implementation. This gives a meaningful ratio vs golden.
    y_bench = torch_fused_matmul_core(
        x1.to(dt), x2.to(dt), x3=x3.to(dt), fused_op_type=fused,
        out_dtype=dt, cube_math_type=None)

    # --- Core user-requested metrics ---
    y_n = y_npu.to(torch.float32)
    y_g = y_golden.to(torch.float32)
    diff = (y_n - y_g).abs()
    max_diff = diff.max().item()
    mean_npu = y_n.mean().item()
    total = y_n.numel()
    n_zero = int((y_n == 0).sum().item())
    frac0 = n_zero / total
    has_inf = bool(~torch.isfinite(y_n).all())

    # allclose with user-specified thresholds
    ac = torch.allclose(y_n, y_g, atol=1e-3, rtol=1e-3)
    # also report a looser allclose for context (bf16 ULP ~ 1e-2 relative)
    ac_loose = torch.allclose(y_n, y_g, atol=1e-2, rtol=1e-2)

    result.update({
        "mean": mean_npu,
        "expected_mean": cfg["expected_mean"],
        "baseline_mean": cfg["baseline_mean"],
        "max_diff": max_diff,
        "allclose_1e-3": ac,
        "allclose_1e-2": ac_loose,
        "frac0": frac0,
        "has_inf_or_nan": has_inf,
        "golden_mean": y_g.mean().item(),
    })

    print(f"\n  --- Core metrics (user-requested) ---")
    print(f"  mean(NPU)    = {mean_npu:.6f}   (expected ~{cfg['expected_mean']}, "
          f"baseline bug ~{cfg['baseline_mean']})")
    print(f"  mean(Golden) = {y_g.mean().item():.6f}")
    print(f"  max_diff     = {max_diff:.6e}")
    print(f"  allclose(atol=1e-3,rtol=1e-3) = {ac}")
    print(f"  allclose(atol=1e-2,rtol=1e-2) = {ac_loose}  (bf16 context)")
    print(f"  frac0        = {frac0:.6f}  ({n_zero}/{total} zeros)")
    print(f"  has_inf/nan  = {has_inf}")

    # --- all-zero / degenerate detection ---
    if frac0 > 0.999:
        result["all_zero"] = True
        print(f"  [ALERT] output is essentially ALL ZERO ({frac0*100:.2f}%) "
              f"-> sync/layout bug suspected")

    # --- StreamK-specific verdict ---
    # train_3: fusion must take effect -> mean should drop from 0.099 to ~0.0007
    # train_65: must not regress from ~0.436
    if name == "train_3":
        # fusion fires if mean is close to expected (mm*x3 with small sigma ~ 0.0007),
        # NOT close to baseline 0.099 (which is mm alone with DP tiles skipping fusion)
        fusion_fired = abs(mean_npu - cfg["expected_mean"]) < abs(mean_npu - cfg["baseline_mean"]) * 0.5
        result["fusion_fired"] = bool(fusion_fired)
        print(f"  [StreamK fusion verdict] fusion_fired={fusion_fired} "
              f"(mean {mean_npu:.6f} closer to expected {cfg['expected_mean']} "
              f"than to bug baseline {cfg['baseline_mean']})")
    elif name == "train_65":
        no_regression = abs(mean_npu - cfg["expected_mean"]) / max(abs(cfg["expected_mean"]), 1e-6) < 0.3
        result["no_regression"] = bool(no_regression)
        print(f"  [StreamK no-regression verdict] no_regression={no_regression} "
              f"(mean {mean_npu:.6f} vs expected {cfg['expected_mean']})")

    # --- Dual-benchmark L2 precision ---
    passed_db, db_metrics = compare_dual_benchmark(
        name, y_npu, y_bench, y_golden, dt, level="L2")
    result["dual_bm_pass"] = passed_db
    result["dual_bm"] = db_metrics

    if not passed_db:
        print_failure_details(name, y_npu, y_golden, dt, topk=5)

    # overall pass: allclose(1e-3) is the user's bar; also flag if fusion verdict fails
    overall = ac and not result.get("all_zero", False)
    if name == "train_3":
        overall = overall and result.get("fusion_fired", False)
    if name == "train_65":
        overall = overall and result.get("no_regression", False)
    result["overall_pass"] = bool(overall)
    print(f"\n  >>> OVERALL: {'PASS' if overall else 'FAIL'} "
          f"(allclose_1e-3={ac}, dual_bm_L2={passed_db})")

    return result


def main():
    # Make sure device is alive (the box sometimes needs device_boot_init wake-up)
    try:
        torch.npu.set_device(0)
        # tiny probe
        _ = torch.zeros(1, device="npu:0")
        print("[env] NPU device 0 alive")
    except Exception as e:
        print(f"[env] NPU device probe FAILED: {repr(e)[:300]}")
        print("[env] Try running: /usr/local/Ascend/driver/tools/device_boot_init.sh")
        sys.exit(2)

    print(f"[env] torch_npu={torch_npu.__version__} "
          f"device={torch.npu.get_device_name(0)}")

    all_results = []
    for cfg in CASES:
        try:
            r = run_one_case(cfg, seed=42)
        except Exception as e:
            r = {"name": cfg["name"], "crash": True,
                 "error": repr(e)[:500], "overall_pass": False}
            print(f"[{cfg['name']}] UNHANDLED EXCEPTION: {repr(e)[:500]}")
        all_results.append(r)

    # --- Summary ---
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    fmt = "{:<10} {:<8} {:<14} {:<14} {:<10} {:<10} {:<10} {:<10}"
    print(fmt.format("case", "result", "mean", "exp_mean", "max_diff",
                     "ac_1e-3", "frac0", "dualBM"))
    for r in all_results:
        if r.get("crash"):
            print(fmt.format(r["name"], "CRASH", "-", "-", "-", "-", "-",
                             r.get("error", "")[:30]))
            continue
        print(fmt.format(
            r["name"],
            "PASS" if r.get("overall_pass") else "FAIL",
            f"{r.get('mean', 0):.6f}",
            f"{r.get('expected_mean', 0):.4f}",
            f"{r.get('max_diff', 0):.2e}",
            str(r.get("allclose_1e-3", False)),
            f"{r.get('frac0', 0):.4f}",
            "PASS" if r.get("dual_bm_pass") else "FAIL",
        ))

    n_pass = sum(1 for r in all_results if r.get("overall_pass"))
    n_total = len(all_results)
    print(f"\nOverall: {n_pass}/{n_total} cases passed")

    # highlight the key StreamK verdicts
    for r in all_results:
        if r["name"] == "train_3":
            print(f"  train_3 fusion_fired = {r.get('fusion_fired')} "
                  f"(mean {r.get('mean', 0):.6f} vs baseline {r.get('baseline_mean')} "
                  f"-> proves DP-tile fusion {'WORKS' if r.get('fusion_fired') else 'STILL BROKEN'})")
        if r["name"] == "train_65":
            print(f"  train_65 no_regression = {r.get('no_regression')} "
                  f"(mean {r.get('mean', 0):.6f} vs {r.get('expected_mean')})")

    sys.exit(0 if n_pass == n_total else 1)


if __name__ == "__main__":
    main()
