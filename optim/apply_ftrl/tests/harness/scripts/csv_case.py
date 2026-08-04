# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# CSV-driven ST case model — parses each design CSV row from tests/st/testcases/
# into a fully-materialised ST case that the kernel-direct harness can execute on
# the PRODUCTION RegBase kernel (op_kernel/arch35/apply_ftrl_regbase.h) on real NPU.
#
# Row schema (9 tensor_view_shapes tuples): var, accum, linear, grad, lr, l1, l2,
# lr_power, out. First 4 = data tensors (same shape); positions 4..7 = scalars
# (0-D or size-1, numel==1); position 8 = output (== var shape).
#
# Each row carries `input_data_ranges` = 8 intervals (var/accum/linear/grad/lr/l1/
# l2/lr_power). Interval (lo,hi): lo==hi -> constant fill; nan/inf/-inf tokens ->
# special-value fill; else uniform(lo,hi) with a fixed per-row seed (reproducible).
#
# Case classification (drives harness dispatch + verify policy):
#   ORACLE   : legal input -> run kernel, compare 3 in-place writebacks vs CPU golden
#              at the row's per-dtype spec tolerance (Inf/NaN pointwise classified).
#   EMPTY    : numel==0 -> returns_empty structural pass (no kernel launch).
#   NEGATIVE : illegal input (unsupported dtype / non-uniform tensor shapes / rank>8
#              / format anomaly) -> host validation rejects, kernel NOT launched.
#              "pass" == the harness correctly refuses the illegal input, mirroring
#              spec.error_codes (shape_mismatch/null_input) + TEST.md §7 host-check.
#
# Elementwise-cap note: ApplyFtrl is a pure elementwise op (per-element independent,
# no reduce / no cross-core dependency; spec.determinism element-wise tiling). Per-
# element numerical semantics are independent of total numel, so rows whose design
# numel exceeds EXEC_NUMEL_CAP are executed at the cap (down-sampled elements). The
# kernel still runs on real NPU through the multi-tile Process() loop + tail. Both
# design_numel and exec_numel are recorded per case (transparent, never hidden).
# ============================================================================

import ast
import re

# Supported compute dtypes on the direct-invoke harness (spec dtype_set).
SUPPORTED_DTYPES = {"bfloat16", "float16", "float32"}
DTYPE_SHORT = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}

# Max element count executed per tensor on device. ApplyFtrl is elementwise, so
# capping the element count preserves per-element precision semantics while keeping
# real-NPU execution within HBM/time budget. 1<<20 covers multi-tile + tail paths.
EXEC_NUMEL_CAP = 1 << 20  # 1,048,576

MAX_RANK = 8

CHECK_ORACLE = "oracle"
CHECK_EMPTY = "returns_empty"
CHECK_NEGATIVE = "negative"


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def _normalize_shape(raw):
    """Normalize a tensor_view_shapes tuple element into a shape list.

    In the design CSV, each tensor's shape is a tuple:
      (8,)              -> shape [8]
      (1,1,1,2,3)       -> shape [1,1,1,2,3]
      ((),)             -> rank0 marker (a 1-tuple wrapping the empty tuple) -> []
      (0,)              -> empty tensor [0]
    """
    if isinstance(raw, int):
        return [int(raw)]
    if not isinstance(raw, tuple):
        return []
    # rank0 marker: a tuple whose only element is the empty tuple, e.g. ((),)
    if len(raw) == 1 and isinstance(raw[0], tuple) and len(raw[0]) == 0:
        return []
    # otherwise it is the shape tuple itself (ints)
    out = []
    for d in raw:
        if isinstance(d, tuple):
            # nested tuple that is not the rank0 marker -> flatten defensively
            out.extend(int(x) for x in d)
        else:
            out.append(int(d))
    return out


def _parse_intervals(raw):
    """Parse input_data_ranges '((lo,hi,),(lo,hi,),...)' into list of [lo,hi] token pairs."""
    if not raw or not str(raw).strip():
        return None
    groups = re.findall(r"\(([^()]*)\)", str(raw))
    out = []
    for g in groups:
        parts = [p.strip() for p in g.split(",") if p.strip() != ""]
        if len(parts) >= 2:
            out.append([parts[0], parts[1]])
        elif len(parts) == 1:
            out.append([parts[0], parts[0]])
    return out or None


def _token_to_float(tok):
    """Map a data-range token to a python float. Returns (value, is_special)."""
    t = str(tok).strip().lower()
    if t in ("nan", "+nan", "-nan"):
        return float("nan"), True
    if t in ("inf", "+inf", "infinity", "+infinity"):
        return float("inf"), True
    if t in ("-inf", "-infinity"):
        return float("-inf"), True
    # +0 / -0 / plain numbers
    return float(t), False


def _fill_from_interval(rng, n, interval):
    """Materialise an (n,) float32-range array from a [lo,hi] token pair."""
    import numpy as np

    lo_tok, hi_tok = interval
    lo, lo_sp = _token_to_float(lo_tok)
    hi, hi_sp = _token_to_float(hi_tok)

    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    # Special-value fills (nan/inf) when either endpoint is special OR lo==hi special.
    if lo_sp or hi_sp:
        # If both endpoints identical special -> constant special fill.
        val = lo if lo_sp else hi
        return np.full((n,), val, dtype=np.float32)

    if lo == hi:
        return np.full((n,), lo, dtype=np.float32)

    if lo > hi:
        lo, hi = hi, lo
    return (rng.uniform(lo, hi, size=n)).astype(np.float32)


def _row_seed(case_id):
    """Deterministic per-row seed (reproducible) from the case_id string."""
    h = 0
    for ch in case_id:
        h = (h * 131 + ord(ch)) & 0x7FFFFFFF
    return h or 1


def classify_row(tensor_shapes, dtypes):
    """Return (check_kind, reason). NEGATIVE for illegal input rows."""
    var_dt = dtypes[0] if dtypes else ""
    # illegal / unsupported dtype (float64, int64, ... or mixed dtypes across inputs)
    if var_dt not in SUPPORTED_DTYPES:
        return CHECK_NEGATIVE, f"unsupported dtype {var_dt}"
    tensor_dts = dtypes[:4]
    if any(dt not in SUPPORTED_DTYPES for dt in tensor_dts):
        return CHECK_NEGATIVE, "unsupported tensor dtype in {accum,linear,grad}"
    if len(set(tensor_dts)) != 1:
        return CHECK_NEGATIVE, f"mixed input dtypes {tensor_dts}"

    var_shape = tensor_shapes[0]
    if len(var_shape) > MAX_RANK:
        return CHECK_NEGATIVE, f"rank {len(var_shape)} exceeds max {MAX_RANK}"

    # 4 data tensors must be strictly same shape.
    data_shapes = tensor_shapes[:4]
    if any(s != var_shape for s in data_shapes):
        return CHECK_NEGATIVE, "tensor shape mismatch (var/accum/linear/grad differ)"

    if _numel(var_shape) == 0:
        return CHECK_EMPTY, "empty tensor (numel 0)"

    return CHECK_ORACLE, "legal input"


def build_row_case(row):
    """Materialise one CSV row into a case dict.

    Returns dict:
      case_id, level, check, reason, design_numel, exec_numel, ub_former, dtype_short,
      and (for ORACLE/EMPTY) numpy fp32 arrays var/accum/linear/grad + scalars.
    """
    import numpy as np

    case_id = str(row.get("testcase_name") or row.get("case_id") or "").strip()
    level = str(row.get("level") or "").strip().upper()

    tv = ast.literal_eval(row["tensor_view_shapes"])
    tensor_shapes = [_normalize_shape(x) for x in tv[:4]]
    dtypes = list(ast.literal_eval(row["tensor_dtypes"]))

    check, reason = classify_row(tensor_shapes, dtypes)

    var_dt = dtypes[0]
    dtype_short = DTYPE_SHORT.get(var_dt, "fp32")

    design_numel = _numel(tensor_shapes[0])
    result = {
        "case_id": case_id,
        "level": level,
        "check": check,
        "reason": reason,
        "design_numel": design_numel,
        "exec_numel": 0,
        "ub_former": 512,
        "dtype_short": dtype_short,
        "var_dtype": var_dt,
    }

    if check == CHECK_NEGATIVE:
        return result

    # exec numel: cap for real-NPU feasibility (elementwise -> semantics preserved).
    n = min(design_numel, EXEC_NUMEL_CAP)
    result["exec_numel"] = n

    if check == CHECK_EMPTY or n == 0:
        z = np.zeros((0,), dtype=np.float32)
        result.update(
            var=z, accum=z, linear=z, grad=z, lr=0.5, l1=0.1, l2=0.0, lr_power=0.5
        )
        return result

    intervals = _parse_intervals(row.get("input_data_ranges"))
    rng = np.random.default_rng(_row_seed(case_id))

    if intervals and len(intervals) >= 4:
        var = _fill_from_interval(rng, n, intervals[0])
        accum = _fill_from_interval(rng, n, intervals[1])
        linear = _fill_from_interval(rng, n, intervals[2])
        grad = _fill_from_interval(rng, n, intervals[3])
    else:
        var = (rng.standard_normal(n) * 0.5).astype(np.float32)
        accum = (np.abs(rng.standard_normal(n)) + 0.3).astype(np.float32)
        linear = (rng.standard_normal(n) * 0.3).astype(np.float32)
        grad = (rng.standard_normal(n) * 0.2).astype(np.float32)

    def _scalar(idx, default):
        if intervals and len(intervals) > idx:
            arr = _fill_from_interval(
                np.random.default_rng(_row_seed(case_id) + idx), 1, intervals[idx]
            )
            return float(arr[0])
        return default

    lr = _scalar(4, 0.5)
    l1 = _scalar(5, 0.1)
    l2 = _scalar(6, 0.01)
    lr_power = _scalar(7, 0.5)

    # ubFormer: pick <= n so multi-tile Process() loop + tail are exercised.
    ub = 512 if n > 512 else max(1, n)
    result.update(
        var=var,
        accum=accum,
        linear=linear,
        grad=grad,
        lr=lr,
        l1=l1,
        l2=l2,
        lr_power=lr_power,
        ub_former=ub,
    )
    return result
