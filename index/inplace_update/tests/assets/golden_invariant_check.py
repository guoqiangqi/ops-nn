#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""InplaceUpdate golden invariant self-check.

Loads the sibling golden.py TestSpecs and verifies the public contract of
the operator:

  formula (y = x.copy(); y[indices[i]] = v[i] for valid i):
    - random sweeps across dtypes (fp16/fp32) and ranks (1/2/3/5/8), with
      out-of-range and duplicate indices mixed in, vs an independent numpy
      fancy-assignment oracle -- bitwise equality (pure data movement,
      zero tolerance).

  boundary anchors:
    - all-out-of-range indices ([-1, 7] on n=4)  -> y == x (silent skip)
    - mixed out-of-range/valid ([-1, 2])         -> deterministic [1, 1, 9, 1]
    - duplicate indices ([1, 1])                 -> last occurrence wins
    - K=0 empty indices                          -> y == x
    - n=0 empty outer dim                        -> empty output, same shape
    - K=n full-row update                        -> every row from v
    - rank-1 / rank-8 domain bounds

  extreme inputs:
    - NaN write path / NaN retain path / +inf retain / -inf write /
      all-zero / fp16 65504 -- bit patterns moved verbatim (no
      clamp/saturate/padding).

  reference oracle: the golden core invokes tf.raw_ops.InplaceUpdate and
    selects the in-range index subset first, because the operator skips
    out-of-range indices silently while the reference API treats
    out-of-bounds indices as undefined.

  purity: the golden must not mutate caller inputs (the reference API
    updates in place and returns an alias of its input; the golden core
    copies defensively -- checked with both numpy and EagerTensor inputs).

  Promote contract (golden_mode kwarg delivered by the test framework):
    - Promote + f64 arrival (native fp32, reversible) -> fp32 output,
      bitwise identical to the raw fp32 golden
    - Promote + f32 arrival (native fp16) -> fp32 output whose values are
      exactly the moved fp16 values (lossless lift)

  third_party declaration: both Spec classes declare the reference
    ecosystem via the dotted-API form {"tf": "tf.raw_ops.InplaceUpdate"}
    (string value; the framework resolves and executes it in an isolated
    third-party subprocess).

  module structure: __spec__ union keys = {inplace_update (kernel CSV
    op_name), InplaceUpdate (GE type name), tf.raw_ops.InplaceUpdate (e2e
    CSV api_name)}; tolerance of both Spec classes == binary_equal for
    every supported dtype (float16/float32).

  deliverable discipline: no top-level torch/tensorflow import; no
    ttk/ml_dtypes import anywhere.

Exit code 0 iff every check passes.
"""

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

SEED = 20261028

SPEC_KEYS = {"inplace_update", "InplaceUpdate", "tf.raw_ops.InplaceUpdate"}
EXPECTED_TOLERANCE = {
    "float16": {"standard": "binary_equal"},
    "float32": {"standard": "binary_equal"},
}


def _load_golden():
    path = Path(__file__).resolve().parent / "golden.py"
    spec = importlib.util.spec_from_file_location("inplace_update_golden", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _np_oracle(x, indices, v):
    """Independent numpy oracle: filter out-of-range, fancy-assign (last wins)."""
    x = np.asarray(x)
    idx = np.asarray(indices).astype(np.int64)
    v = np.asarray(v)
    valid = (idx >= 0) & (idx < x.shape[0])
    y = x.copy()
    y[idx[valid]] = v[valid]
    return y


def _bitwise_equal(a, b):
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def main():
    g = _load_golden()
    failures = []

    def check(name, ok, detail=""):
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}{(' - ' + detail) if detail else ''}")
        if not ok:
            failures.append(name)

    print("== module structure ==")
    keys = set(g.__spec__.keys())
    check(
        "__spec__ keys = kernel op_name + GE type name + e2e api_name",
        keys == SPEC_KEYS,
        f"keys={sorted(keys)}",
    )
    check(
        "__spec__ class values resolvable",
        all(
            hasattr(g, cls) for cls in ("InplaceUpdateTestSpec", "TfInplaceUpdateSpec")
        ),
    )
    check(
        "kernel/GEIR Spec third_party declares the tf dotted API",
        g.InplaceUpdateTestSpec.third_party == {"tf": "tf.raw_ops.InplaceUpdate"},
    )
    check(
        "TF e2e Spec third_party declares the tf dotted API",
        g.TfInplaceUpdateSpec.third_party == {"tf": "tf.raw_ops.InplaceUpdate"},
    )

    for spec_name in ("InplaceUpdateTestSpec", "TfInplaceUpdateSpec"):
        tol = getattr(g, spec_name).tolerance
        check(
            f"{spec_name}.tolerance keys = supported dtype set",
            set(tol.keys()) == set(EXPECTED_TOLERANCE.keys()),
            f"keys={sorted(tol.keys())}",
        )
        check(
            f"{spec_name}.tolerance = binary_equal for every dtype",
            all(v.get("standard") == "binary_equal" for v in tol.values()),
        )

    print("== deliverable discipline (static source) ==")
    src = (Path(__file__).resolve().parent / "golden.py").read_text(encoding="utf-8")
    check(
        "no top-level torch/tensorflow import (lazy import discipline)",
        not re.search(r"^(import|from)\s+(torch|tensorflow)\b", src, re.M),
    )
    check(
        "no ttk/ml_dtypes import anywhere (zero test-framework coupling)",
        not re.search(r"(import|from)\s+(ttk|ml_dtypes)\b", src),
    )
    check(
        "golden core invokes the reference API (tf.raw_ops.InplaceUpdate)",
        "tf.raw_ops.InplaceUpdate" in src,
    )

    rng = np.random.default_rng(SEED)

    print("== formula sweep vs independent numpy oracle (bitwise) ==")
    sweep_cases = [
        ("fp16 rank-1", np.float16, 1),
        ("fp16 rank-2", np.float16, 2),
        ("fp16 rank-3", np.float16, 3),
        ("fp16 rank-8", np.float16, 8),
        ("fp32 rank-1", np.float32, 1),
        ("fp32 rank-2", np.float32, 2),
        ("fp32 rank-5", np.float32, 5),
        ("fp32 rank-8", np.float32, 8),
    ]
    for label, dt, rank in sweep_cases:
        shape = tuple(int(s) for s in rng.integers(1, 7, rank))
        n = shape[0]
        x = rng.standard_normal(shape).astype(dt)
        k = int(rng.integers(0, n + 3))  # K may exceed n (out-of-range mixed in)
        if k == 0:
            idx = np.zeros((0,), np.int32)
        else:
            idx = rng.integers(-2, n + 2, k).astype(np.int32)
            idx[0] = idx[-1]  # force one duplicated index (last-wins probe)
        v = rng.standard_normal((k,) + shape[1:]).astype(dt)
        y = g.InplaceUpdateTestSpec.golden(x, idx, v)[0]
        ref = _np_oracle(x, idx, v)
        check(
            f"sweep {label} (out-of-range + duplicate indices): bitwise == oracle",
            _bitwise_equal(y, ref),
            f"shape={shape} k={k}",
        )

    print("== boundary & extreme anchors ==")
    # all out-of-range [-1, 7] -> y == x
    x = rng.standard_normal((4, 3)).astype(np.float32)
    v = rng.standard_normal((2, 3)).astype(np.float32)
    y = g.InplaceUpdateTestSpec.golden(x, np.array([-1, 7], np.int32), v)[0]
    check("all out-of-range -> y == x (silent skip)", _bitwise_equal(y, x))

    # mixed out-of-range [-1, 2], x all 1, v all 9 -> [1, 1, 9, 1]
    y = g.InplaceUpdateTestSpec.golden(
        np.ones((4,), np.float32),
        np.array([-1, 2], np.int32),
        np.full((2,), 9.0, np.float32),
    )[0]
    check(
        "mixed out-of-range -> [1, 1, 9, 1] (deterministic anchor)",
        _bitwise_equal(y, np.array([1.0, 1.0, 9.0, 1.0], np.float32)),
        f"y={y}",
    )

    # duplicate indices last-wins
    y = g.InplaceUpdateTestSpec.golden(
        np.array([1, 2, 3, 4], np.float32),
        np.array([1, 1], np.int32),
        np.array([9.0, 8.0], np.float32),
    )[0]
    check(
        "duplicate indices -> last-wins ([1, 8, 3, 4])",
        _bitwise_equal(y, np.array([1.0, 8.0, 3.0, 4.0], np.float32)),
        f"y={y}",
    )

    # K=0 -> y == x
    x = rng.standard_normal((4, 3)).astype(np.float32)
    y = g.InplaceUpdateTestSpec.golden(
        x, np.zeros((0,), np.int32), np.zeros((0, 3), np.float32)
    )[0]
    check("K=0 empty indices -> y == x", _bitwise_equal(y, x))

    # n=0 empty outer dim -> empty y, same shape
    y = g.InplaceUpdateTestSpec.golden(
        np.zeros((0, 3), np.float32),
        np.array([0, 1], np.int32),
        np.ones((2, 3), np.float32),
    )[0]
    check(
        "n=0 empty outer dim -> empty y (shape preserved)",
        y.shape == (0, 3) and y.dtype == np.float32,
    )

    # K=n full-row update
    y = g.InplaceUpdateTestSpec.golden(
        np.array([1, 2, 3, 4], np.float32),
        np.array([0, 1, 2, 3], np.int32),
        np.array([10, 20, 30, 40], np.float32),
    )[0]
    check(
        "K=n full-row update -> every row from v",
        _bitwise_equal(y, np.array([10.0, 20.0, 30.0, 40.0], np.float32)),
    )

    # rank-8 upper bound
    x8 = rng.standard_normal((2, 2, 2, 2, 2, 2, 2, 2)).astype(np.float32)
    v8 = rng.standard_normal((3,) + (2,) * 7).astype(np.float32)
    i8 = np.array([1, 0, 1], np.int32)  # duplicates included
    y8 = g.InplaceUpdateTestSpec.golden(x8, i8, v8)[0]
    check(
        "rank-8 -> bitwise == oracle (duplicate indices)",
        _bitwise_equal(y8, _np_oracle(x8, i8, v8)),
    )

    # extreme inputs: NaN write / NaN retain / +inf retain / -inf write / zeros / fp16 65504
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], np.float32)
    v = np.array([[np.nan, 7.0]], np.float32)
    y = g.InplaceUpdateTestSpec.golden(x, np.array([2], np.int32), v)[0]
    check(
        "NaN in v (write path) -> NaN bit pattern written verbatim",
        np.isnan(y[2, 0]) and y[2, 1] == 7.0 and _bitwise_equal(y[:2], x[:2]),
    )

    x = np.array([[np.nan, 1.0], [2.0, 3.0]], np.float32)
    v = np.array([[9.0, 9.0]], np.float32)
    y = g.InplaceUpdateTestSpec.golden(x, np.array([1], np.int32), v)[0]
    check(
        "NaN in x (retain path) -> NaN bit pattern retained",
        np.isnan(y[0, 0]) and _bitwise_equal(y[1:], v),
    )

    x = np.array([[np.inf, 1.0], [2.0, 3.0]], np.float32)
    y = g.InplaceUpdateTestSpec.golden(
        x, np.array([1], np.int32), np.array([[-np.inf, 5.0]], np.float32)
    )[0]
    check(
        "+inf retained / -inf written (bit-pattern movement)",
        y[0, 0] == np.inf and y[1, 0] == -np.inf and y[1, 1] == 5.0,
    )

    x = np.zeros((4, 3), np.float32)
    y = g.InplaceUpdateTestSpec.golden(
        x, np.array([1], np.int32), np.zeros((1, 3), np.float32)
    )[0]
    check("all-zero input -> all-zero output (bitwise)", _bitwise_equal(y, x))

    x16 = rng.standard_normal((4, 3)).astype(np.float16)
    v16 = np.full((1, 3), 65504.0, np.float16)
    y16 = g.InplaceUpdateTestSpec.golden(x16, np.array([1], np.int32), v16)[0]
    check(
        "fp16 upper-bound 65504 moved verbatim",
        y16.dtype == np.float16
        and _bitwise_equal(y16[1], v16[0])
        and _bitwise_equal(y16[np.array([0, 2, 3])], x16[np.array([0, 2, 3])]),
    )

    print("== purity (caller inputs unmodified) ==")
    x = rng.standard_normal((5, 4)).astype(np.float32)
    v = rng.standard_normal((2, 4)).astype(np.float32)
    idx = np.array([3, -9], np.int32)
    x_ref, v_ref, i_ref = x.copy(), v.copy(), idx.copy()
    g.InplaceUpdateTestSpec.golden(x, idx, v)
    check(
        "numpy inputs unmodified (x/indices/v bitwise unchanged)",
        _bitwise_equal(x, x_ref)
        and _bitwise_equal(v, v_ref)
        and _bitwise_equal(idx, i_ref),
    )

    import tensorflow as tf

    xt = tf.constant(x)
    vt = tf.constant(v)
    it = tf.constant(idx)
    g.TfInplaceUpdateSpec.golden(xt, it, vt)
    check(
        "EagerTensor inputs unmodified (in-place reference write isolated by defensive copy)",
        _bitwise_equal(xt.numpy(), x_ref) and _bitwise_equal(vt.numpy(), v_ref),
    )

    print("== dtype passthrough (raw mode) ==")
    for dt in (np.float16, np.float32):
        x = rng.standard_normal((6, 2)).astype(dt)
        v = rng.standard_normal((2, 2)).astype(dt)
        y = g.InplaceUpdateTestSpec.golden(x, np.array([0, 5], np.int32), v)[0]
        check(
            f"raw {np.dtype(dt).name} -> same output dtype and bitwise == oracle",
            y.dtype == dt
            and _bitwise_equal(y, _np_oracle(x, np.array([0, 5], np.int32), v)),
        )

    print("== TF e2e Spec golden (shared reference core) ==")
    for dt in (np.float16, np.float32):
        x = rng.standard_normal((5, 3)).astype(dt)
        v = rng.standard_normal((3, 3)).astype(dt)
        idx = np.array([-1, 2, 2], np.int32)  # out-of-range + duplicate
        y = g.TfInplaceUpdateSpec.golden(x, idx, v)[0]
        check(
            f"e2e golden {np.dtype(dt).name} (out-of-range + duplicate) bitwise == oracle",
            _bitwise_equal(y, _np_oracle(x, idx, v)),
        )
    # EagerTensor arrival form
    xt = tf.constant(rng.standard_normal((4, 2), dtype=np.float32))
    vt = tf.constant(rng.standard_normal((2, 2), dtype=np.float32))
    it = tf.constant(np.array([1, 100], np.int32))
    yt = g.TfInplaceUpdateSpec.golden(xt, it, vt)[0]
    check(
        "e2e golden EagerTensor arrival -> numpy output bitwise == oracle",
        isinstance(yt, np.ndarray)
        and _bitwise_equal(yt, _np_oracle(xt.numpy(), it.numpy(), vt.numpy())),
    )

    print("== Promote contract (golden_mode=Promote) ==")
    # f64 arrival slot = native fp32 (reversible lift) -> fp32 output
    x = rng.standard_normal((6, 3)).astype(np.float32)
    v = rng.standard_normal((2, 3)).astype(np.float32)
    idx = np.array([0, 4], np.int32)
    z_raw = g.InplaceUpdateTestSpec.golden(x, idx, v)[0]
    z_prom = g.InplaceUpdateTestSpec.golden(
        x.astype(np.float64), idx, v.astype(np.float64), golden_mode="Promote"
    )[0]
    check(
        "Promote f64 slot (native fp32) -> fp32 output, bitwise == raw fp32",
        z_prom.dtype == np.float32 and _bitwise_equal(z_prom, z_raw),
    )
    # f32 arrival slot = native fp16 (irreversible) -> fp32 passthrough
    x16 = rng.standard_normal((6, 3)).astype(np.float16)
    v16 = rng.standard_normal((2, 3)).astype(np.float16)
    z16 = g.InplaceUpdateTestSpec.golden(x16, idx, v16)[0]
    z16p = g.InplaceUpdateTestSpec.golden(
        x16.astype(np.float32), idx, v16.astype(np.float32), golden_mode="Promote"
    )[0]
    check(
        "Promote f32 slot (native fp16) -> fp32 output, values == raw fp16 exactly",
        z16p.dtype == np.float32 and _bitwise_equal(z16p, z16.astype(np.float32)),
    )

    print("== third_party declaration (tf dotted API reference ecosystem) ==")
    check(
        "kernel/GEIR Spec third_party == {'tf': 'tf.raw_ops.InplaceUpdate'}",
        g.InplaceUpdateTestSpec.third_party == {"tf": "tf.raw_ops.InplaceUpdate"},
    )
    check(
        "TF e2e Spec third_party == {'tf': 'tf.raw_ops.InplaceUpdate'}",
        g.TfInplaceUpdateSpec.third_party == {"tf": "tf.raw_ops.InplaceUpdate"},
    )
    check(
        "third_party dotted API resolvable in tf.raw_ops namespace (callable)",
        callable(getattr(tf.raw_ops, "InplaceUpdate", None)),
    )
    check(
        "golden core and dotted declaration share the reference API",
        g.InplaceUpdateTestSpec.third_party["tf"] == "tf.raw_ops.InplaceUpdate",
    )

    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s): {failures}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
