#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Shared per-output comparison hook for FusedLinearOnlineMaxSum.

为什么这个文件存在
-------------------
output[5] (vocab_parallel_logits, fp16/bf16) 在 near-zero golden 值上会被
stat_rel_err 误判：fp16 cast 舍入使 rel_err 略超阈值，但 abs_err 极小。
按 ops-precision-standard，fp16/bf16 应使用 isclose 混合容差 (rtol+atol)。

但 ttk 的 Spec.tolerance 只接受 2.1 四标准 (stat_rel_err/binary_equal/
cross_check/quant)，isclose 是 CLI-only 别名 (走 --compare)，且即便写入
spec，其 rtol/atol 键也会被 _resolve_params 丢弃 (isclose 的 rtol/atol 只从
CSV precision_tolerances/absolute_precision 取)。--compare close 又会无差别
作用到所有 float 输出，波及 float32 的 output[0..2]。

因此用 TestSpec 的 compare 钩子做 per-output 路由：
  - output[5] (vocab_parallel_logits, fp16/bf16) -> isclose 混合容差 (rtol+atol)
  - float32 输出              -> stat_rel_err (threshold=0.001)，逐字复刻框架
  - int/uint 输出             -> binary_equal，逐字复刻框架

文件名以 _ 前缀开头，SpecLoader._iter_py_files 会跳过，不会被当作 spec 扫描；
各 golden 文件通过 importlib 显式加载本模块并取 compare 钩子。

调用约定（ttk try_custom_compare）
----------------------------------
func(*nested_outputs, *nested_goldens, **kwargs)，前半 NPU 输出、后半 golden。
注意 aclnn 通路下 optional 输出缺席时 NPU 侧仍有 None 槽位（6 个）、golden 侧
少一个（5 个），总数为奇数；此时 NPU 侧取 ceil、golden 侧取 floor，对缺席的
golden 槽位按 SUPPRESSED 放行（与默认 compare 用 zip 截断的语义一致）。
"""
import numpy as np

# ---- stat_rel_err 参数（与 ttk StatRelErrComparison 逐字对齐）----
_STAT_REL_ERR_THRESHOLD = 0.001      # float32 阈值（与原 Spec.tolerance 一致）
_MARE_RATIO = 10                      # mare 上限 = MARE_RATIO * threshold
_FLOOR = 1e-7                         # 分母兜底，避免除零

# ---- isclose 参数（ops-precision-standard 混合容差）----
# float16: rtol = atol = 2^-9 = 0.001953125；bfloat16: rtol = atol = 2^-6 = 0.015625
_ISCLOSE_RTOL = {"float16": 2 ** -9, "bfloat16": 2 ** -6}
_ISCLOSE_ATOL = {"float16": 2 ** -9, "bfloat16": 2 ** -6}
_ISCLOSE_PTOL = 0.01                  # required_matched_ratio = 0.99 → 允许 1% 不匹配

# output[5] = vocab_parallel_logits 的位置与 dtype
_TARGET_IDX = 5
_TARGET_DTYPES = ("float16", "bfloat16")


def _raw_dtype_name(arr):
    """取原始 dtype 名（在 bf16->f32 提升之前），用于路由判定。

    torch.bfloat16 -> "bfloat16"；numpy bfloat16(ml_dtypes) -> "bfloat16"；
    None/其它 -> 类型名字符串（不会命中 _TARGET_DTYPES）。
    """
    if hasattr(arr, "dtype"):
        d = arr.dtype
        if hasattr(d, "name"):                     # numpy dtype
            return d.name
        return str(d).split(".")[-1]               # torch.dtype -> "bfloat16"/"float16"
    return type(arr).__name__


def _to_numpy(arr):
    """torch.Tensor / numpy.ndarray / 其它 -> numpy.ndarray。

    bfloat16 无损提升为 float32 (bf16 是 fp32 的子集)，供 numpy 比对。
    """
    if hasattr(arr, "detach"):  # torch.Tensor
        import torch
        t = arr.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.to(torch.float32)          # bf16 -> fp32 精确无损
        arr = t.numpy()
    elif not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    if arr.dtype.name == "bfloat16":         # ml_dtypes bf16 numpy
        arr = arr.astype(np.float32, copy=False)
    return arr


def _stat_rel_err(output, golden, threshold=_STAT_REL_ERR_THRESHOLD):
    """逐字复刻 ttk StatRelErrComparison.compare_impl。

    pass iff mere < threshold AND mare < MARE_RATIO * threshold（仅 finite 点）。
    NaN/Inf 不一致直接 FAIL；全非有限且一致 PASS。
    返回 (is_pass: bool, precision_str: "PASS"|"FAIL")。
    """
    T = np.promote_types(np.dtype(np.float32),
                         np.promote_types(output.dtype, golden.dtype))
    a = output.astype(T)
    g = golden.astype(T)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel_err = np.abs(a - g) / (np.abs(g) + _FLOOR)
        a_nan, g_nan = np.isnan(a), np.isnan(g)
        a_inf, g_inf = np.isinf(a), np.isinf(g)
        same_nan = a_nan & g_nan                                   # 都 NaN
        same_inf = a_inf & g_inf & (np.sign(a) == np.sign(g))      # 都 Inf 且同号
        mismatch = (a_nan | g_nan | a_inf | g_inf) & ~same_nan & ~same_inf
        if mismatch.any():
            return False, "FAIL"
        mask = np.isfinite(a) & np.isfinite(g)
        n_finite = int(mask.sum())
        if n_finite == 0:
            return True, "PASS"
        mere = float(np.mean(rel_err[mask]))
        mare = float(np.max(rel_err[mask]))
        if mere < threshold and mare < _MARE_RATIO * threshold:
            return True, "PASS"
        return False, "FAIL"


def _binary_equal(output, golden):
    """逐字复刻 ttk BinaryComparison（int/uint 场景）。

    int/uint 无 NaN，逐元素相等即通过；跨整数 dtype 做 promote 后比较。
    返回 is_pass: bool。
    """
    if output.shape != golden.shape:
        return False
    od, gd = output.dtype, golden.dtype
    if od != gd:
        out_int = np.issubdtype(od, np.integer) or od.kind == "b"
        gold_int = np.issubdtype(gd, np.integer) or gd.kind == "b"
        if out_int and gold_int:
            promoted = np.promote_types(od, gd)
            if np.issubdtype(promoted, np.integer):
                output = output.astype(promoted)
                golden = golden.astype(promoted)
            else:
                return False
        else:
            return False
    equal = output == golden
    both_nan = np.isnan(output) & np.isnan(golden)     # int 无 NaN，防御性
    return bool((equal | both_nan).all())


def _isclose_compare(output, golden, dtype_name):
    """逐字复刻 ttk CloseComparison：pass iff 不匹配比例 < ptol。

    np.isclose(output, golden, rtol, atol, equal_nan=True)。
    返回 (is_pass: bool, precision_ratio: float)。
    """
    rtol = _ISCLOSE_RTOL.get(dtype_name, 2 ** -9)
    atol = _ISCLOSE_ATOL.get(dtype_name, 2 ** -9)
    if rtol == 0 and atol == 0:
        match = output == golden
    else:
        match = np.isclose(output, golden, rtol=rtol, atol=atol, equal_nan=True)
    golden_size = golden.size
    n_match = int(match.sum())
    precision = (n_match / golden_size) if golden_size else 1.0
    passed = (1.0 - precision) <= _ISCLOSE_PTOL
    return passed, precision


def compare(*args, **kwargs):
    """TestSpec compare 钩子。

    调用约定（try_custom_compare）：func(*npu_outputs, *goldens, **kwargs)，
    即前半为 NPU 输出、后半为 golden。aclnn 下 optional 输出缺席时 NPU 侧仍占
    None 槽位（多于 golden），故 NPU 侧取 ceil、golden 侧取 floor；对缺席的
    golden 槽位按 SUPPRESSED 放行（与默认 compare 用 zip 截断的语义一致）。

    per-output 路由：
      output[5] (vocab_parallel_logits, fp16/bf16, 非空) -> isclose 混合容差
      float32 输出                                          -> stat_rel_err(0.001)
      int/uint 输出                                         -> binary_equal

    返回 list[dict]，每个 dict 含 pass(bool)、precision(str)。
    """
    total = len(args)
    # NPU 侧取 ceil（optional 缺席时 NPU 仍占 None 槽位，>= golden 数量）
    n_npu = (total + 1) // 2
    n_gold = total - n_npu
    npu_outputs = list(args[:n_npu])
    goldens = list(args[n_npu:n_npu + n_gold])
    num_out = n_npu

    results = []
    for idx in range(num_out):
        o_raw = npu_outputs[idx]
        g_raw = goldens[idx] if idx < n_gold else None   # golden 缺席 -> None(忽略)

        # 与默认 compare 的 None 语义对齐：golden 缺席/None -> SUPPRESSED 放行
        if g_raw is None:
            results.append({"pass": True, "precision": "SUPPRESSED",
                            "metrics": {"standard": "suppressed", "pass": True}})
            continue
        # output 为 None：golden 为空占位（输出未请求，NPU 正确未产出）-> 放行；
        # golden 非空（NPU 应产出却未产出）-> NO_OUTPUT 失败。
        if o_raw is None:
            try:
                g_size = _to_numpy(g_raw).size
            except Exception:
                g_size = 0
            if g_size == 0:
                results.append({"pass": True, "precision": "SUPPRESSED",
                                "metrics": {"standard": "suppressed", "pass": True}})
            else:
                results.append({"pass": False, "precision": "NO_OUTPUT",
                                "metrics": {"standard": "no_output", "pass": False}})
            continue

        # 原始 dtype（bf16 提升前）用于路由判定
        o_dtype_name = _raw_dtype_name(o_raw)
        o = _to_numpy(o_raw)
        g = _to_numpy(g_raw)
        o_flat = o.reshape(-1)
        g_flat = g.reshape(-1)

        # 空数组短路（与 ttk ComparisonBase._check_empty 一致）
        if o_flat.size == 0 and g_flat.size == 0:
            results.append({"pass": True, "precision": "100%",
                            "metrics": {"standard": "empty", "pass": True}})
            continue
        if o_flat.size == 0 or g_flat.size == 0:
            results.append({"pass": False, "precision": "0%",
                            "metrics": {"standard": "empty", "pass": False}})
            continue

        is_target = (idx == _TARGET_IDX and num_out == _TARGET_IDX + 1
                     and o_dtype_name in _TARGET_DTYPES)

        if is_target:
            passed, precision = _isclose_compare(o_flat, g_flat, o_dtype_name)
            results.append({
                "pass": bool(passed),
                "precision": f"{precision * 100}%",
                "metrics": {"standard": "isclose",
                            "rtol": _ISCLOSE_RTOL.get(o_dtype_name),
                            "atol": _ISCLOSE_ATOL.get(o_dtype_name),
                            "required_matched_ratio": 1 - _ISCLOSE_PTOL,
                            "pass": bool(passed)},
            })
        elif np.issubdtype(o.dtype, np.floating) or np.issubdtype(o.dtype, np.complexfloating):
            passed, prec_str = _stat_rel_err(o_flat, g_flat)
            results.append({
                "pass": passed,
                "precision": prec_str,
                "metrics": {"standard": "stat_rel_err",
                            "threshold": _STAT_REL_ERR_THRESHOLD, "pass": passed},
            })
        else:
            passed = _binary_equal(o_flat, g_flat)
            results.append({
                "pass": passed,
                "precision": "100%" if passed else "0%",
                "metrics": {"standard": "binary_equal", "pass": passed},
            })
    return results
