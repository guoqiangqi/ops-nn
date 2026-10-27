# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only check of the real loader -> Golden -> normalizer -> compare path.

Fixtures and synthetic output bytes are verification inputs, never new CSV
cases, DUT results, device evidence, or credit toward the independent full2244.
"""

import argparse
import ast
import copy
import csv
import datetime
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--runtime", type=Path, required=True, help="Frozen accepted TTK runtime root"
)
parser.add_argument(
    "--baseline", type=Path, required=True, help="Frozen pre-cast Golden"
)
parser.add_argument(
    "--baseline-identity",
    type=Path,
    required=True,
    help="Frozen baseline identity manifest",
)
parser.add_argument(
    "--csv", type=Path, default=HERE / "adam_apply_one_assign_full_regression.csv"
)
parser.add_argument(
    "--output",
    type=Path,
    required=True,
    help="CPU evidence output, outside source files",
)
args = parser.parse_args()
RUNTIME = args.runtime.resolve()
PLUGIN = HERE / "golden.py"
BASELINE = args.baseline.resolve()
CSV = args.csv.resolve()
sys.path.insert(0, str(RUNTIME))

# These imports must resolve against the runtime selected by --runtime.
SWITCHES = import_module("ttk.switches").SWITCHES
SpecResolver = import_module("ttk.core_modules.common.plugin").SpecResolver
resolve_tolerance = import_module(
    "ttk.core_modules.common.comparison.resolve"
).resolve_tolerance
StatRelErrComparison = import_module(
    "ttk.core_modules.common.comparison.stat_rel_err"
).StatRelErrComparison
native = import_module("ttk.core_modules.kernel.golden")
comparing = import_module("ttk.core_modules.kernel.compare").comparing
OpInfoKeeper = import_module("ttk.core_modules.kernel.info_keeper").OpInfoKeeper
TestcaseKernel = import_module("ttk.core_modules.kernel.testcase").TestcaseKernel

torch.set_num_threads(1)


def pin(path):
    data = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    keep = ~np.isnan(b)
    assert a[keep].tobytes() == b[keep].tobytes(), (
        "Including signed zero, every non-NaN bit must match"
    )


baseline_pins = json.loads(args.baseline_identity.read_text())
for item in baseline_pins["baseline_core"]:
    assert pin(Path(item["path"])) == item
old = runpy.run_path(str(BASELINE))["AdamApplyOneAssignTestSpec"].golden
old_ast, new_ast = (ast.parse(p.read_text()) for p in (BASELINE, PLUGIN))
for name in ("_check_inputs",):
    nodes = [
        next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        for tree in (old_ast, new_ast)
    ]
    assert ast.dump(nodes[0]) == ast.dump(nodes[1]), name
# The approved CPU-reference update injects sqrt_fn without changing other nodes.
old_core, new_core = [
    next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_torch_compute"
    )
    for tree in (old_ast, new_ast)
]
assert [a.arg for a in new_core.args.kwonlyargs] == ["sqrt_fn"]
assert ast.dump(new_core.args.kw_defaults[0]) == ast.dump(
    ast.parse("torch.sqrt", mode="eval").body
)
normalized_core = copy.deepcopy(new_core)
normalized_core.args.kwonlyargs = []
normalized_core.args.kw_defaults = []
sqrt_calls = 0
for node in ast.walk(normalized_core):
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt_fn"
    ):
        node.func = ast.parse("torch.sqrt", mode="eval").body
        sqrt_calls += 1
assert sqrt_calls == 1 and ast.dump(old_core) == ast.dump(normalized_core)
classes = [
    next(n for n in tree.body if isinstance(n, ast.ClassDef))
    for tree in (old_ast, new_ast)
]
providers = [
    next(
        n for n in c.body if isinstance(n, ast.ClassDef) and n.name == "ThirdPartyImpl"
    )
    for c in classes
]
assert ast.dump(providers[0]) == ast.dump(providers[1])

switches = SWITCHES()
switches.plugin_path = (str(PLUGIN),)
switches.golden_mode = "Enable"
switches.dev_plat = "Ascend950PR_9579"
switches.short_soc_version = "Ascend950"
switches.activate()
resolver = SpecResolver("adam_apply_one_assign", "kernel", switches.plugin_path)
golden = resolver.resolve_golden()
assert Path(golden.__code__.co_filename).resolve() == PLUGIN
assert Path(native.__file__).resolve() == RUNTIME / "ttk/core_modules/kernel/golden.py"
real_core = golden.__globals__["_torch_compute"]
real_normalize = native.__normalize_goldens
real_compare = StatRelErrComparison.compare_impl
compute_observations, normalizer_observations, compare_observations, checks = (
    [],
    [],
    [],
    [],
)


def observed_core(*inputs, **kwargs):
    compute_observations.append([str(x.dtype) for x in inputs])
    return real_core(*inputs, **kwargs)


native_sqrt = torch.sqrt


def reference_sqrt(value):
    """Independent NumPy FP64 sqrt oracle, immediately rounded to binary32."""
    if value.device.type == "cpu" and value.dtype == torch.float32:
        with np.errstate(invalid="ignore"):
            result = np.asarray(
                np.sqrt(value.numpy().astype(np.float64)), dtype=np.float32
            )
        return torch.from_numpy(result)
    return native_sqrt(value)


def reference_high(*inputs):
    # Keep the frozen baseline's formula and dtype handling; replace only sqrt.
    with patch.object(torch, "sqrt", reference_sqrt):
        return old(*inputs)


def observed_normalize(arrays, dtypes):
    entry = [{"dtype": a.dtype.name, "sha256": digest(a)} for a in arrays]
    real_normalize(arrays, dtypes)
    exit_values = [{"dtype": a.dtype.name, "sha256": digest(a)} for a in arrays]
    assert [a.dtype.name for a in arrays] == [np.dtype(d).name for d in dtypes]
    normalizer_observations.append(
        {
            "actual_output_dtypes": list(map(str, dtypes)),
            "entry": entry,
            "exit": exit_values,
        }
    )


def observed_compare(self):
    compare_observations.append(
        {
            "output_idx": self.output_idx,
            "golden_dtype": self.golden.dtype.name,
            "golden_sha256": digest(self.golden),
            "actual_dtype": self.output.dtype.name,
        }
    )
    return real_compare(self)


def context(arrays, dtype, label):
    c = TestcaseKernel()
    c.op_name = "adam_apply_one_assign"
    c.testcase_name = "CPU_FIXTURE_NOT_PUBLISHED_" + label
    c.attributes = {}
    c.input_shapes = c.input_ori_shapes = tuple(a.shape for a in arrays)
    c.output_shapes = c.output_ori_shapes = tuple(arrays[i].shape for i in (1, 2, 3))
    c.input_dtypes = (dtype,) * 10
    c.output_dtypes = (dtype,) * 3
    c.input_formats = c.input_ori_formats = ("ND",) * 10
    c.output_formats = c.output_ori_formats = ("ND",) * 3
    c.input_arrays = c.original_input_arrays = tuple(arrays)
    c.output_inplace_indexes = (1, 2, 3)
    c.output_shape_unknown_indexes = ()
    return c


def fixture(dtype, layout):
    dt = np.dtype(dtype)
    if layout == "finite_vector":
        values = [
            [1, 1, 4, 256, 0.5, 0.25, 2, 3],
            [1, 2, 65504, 65504, 0.5, 0.25, 2, 3],
            [1, 0.33325, 65504, 1, 0.5, 0.25, 2, 3],
            [1, 2, 3, 4, 0.5, 0.25, 2, 3],
            [0.125, 0.25, 0.5, 0.125, 0.5, 0.25, 0.125, 0.25],
            [0.5, 0.75, 1, 0.5, 0.5, 0.25, 0.5, 0.75],
            [0.3, 0.7, 4, 0.5, 0.5, 0.25, 0.5, 0.75],
            [1] * 8,
            [1] * 8,
            [0.1, 0.01, 0, 0.1, 0.25, 0.5, 0.125, 0.25],
        ]
        return tuple(np.asarray(v, dtype=dt) for v in values)
    if layout == "special_vector":
        arrays = [np.ones(8, dtype=dt) for _ in range(10)]
        arrays[0] = np.asarray([0, 0, 1, np.inf, -np.inf, np.nan, 1, -0.0], dtype=dt)
        arrays[1] = np.asarray([0, -1, 0, 1, 1, 1, np.inf, -0.0], dtype=dt)
        arrays[2][0] = 0
        arrays[4][4] = 0
        arrays[9] = np.asarray([-0.0, 0, -1, 0, 1, 1, 1, 0], dtype=dt)
        return tuple(arrays)
    if layout == "mixed_broadcast":
        shapes = (
            (3, 1),
            (2, 3, 5),
            (2, 3, 5),
            (2, 3, 5),
            (),
            (1, 5),
            (3, 1),
            (),
            (1,),
            (5,),
        )
        return tuple(
            (
                np.arange(np.prod(s, dtype=int), dtype=np.float64).reshape(s) / 128
                + [0.5, 0.75, 0.25, 2, 0.125, 0.5, 0.25, 0.75, 0.5, 0.125][i]
            ).astype(dt)
            for i, s in enumerate(shapes)
        )
    shape = () if layout == "scalar" else (0, 3)
    return tuple(
        np.full(shape, v, dtype=dt)
        for v in (0.5, 0.75, 0.25, 2, 0.125, 0.5, 0.25, 0.75, 0.5, 0.125)
    )


def compare(c, values):
    standards = resolve_tolerance(
        resolver.resolve_tolerance(),
        (((0.001, 0.001) if c.output_dtypes[0] == "float16" else (0.0001, 0.0001)),)
        * 3,
        (0.0,) * 3,
        c.output_dtypes,
        "stat_rel_err",
    )
    with patch.object(StatRelErrComparison, "compare_impl", observed_compare):
        return comparing(
            "DYN_OFF",
            "CST_OFF",
            "CPU_FIXTURE_NOT_DUT",
            ["DYN_OFF"],
            ["CST_OFF"],
            [a.tobytes() for a in values],
            c.golden_arrays,
            c.output_dtypes,
            standards=standards,
            testcase=c,
        )


for dtype in ("float16", "float32"):
    for layout in (
        "finite_vector",
        "special_vector",
        "mixed_broadcast",
        "scalar",
        "empty",
    ):
        arrays = fixture(dtype, layout)
        before = [(a.dtype.str, a.shape, a.strides, a.tobytes()) for a in arrays]
        high = reference_high(*arrays)
        with np.errstate(over="ignore", invalid="ignore"):
            expected = [a.astype(dtype) for a in high]
        direct = golden(*arrays)
        for a, b in zip(direct, expected):
            same(a, b)
        c = context(arrays, dtype, layout)
        # Only metadata discovery is mocked: no SDK/device query or signature registration.
        with (
            patch.object(OpInfoKeeper, "info_of", return_value=None),
            patch.dict(golden.__globals__, {"_torch_compute": observed_core}),
            patch.object(native, "__normalize_goldens", observed_normalize),
        ):
            native.gen_output(c)
        for output_idx, (actual, target, buffer) in enumerate(
            zip(c.golden_arrays, expected, c.output_arrays)
        ):
            same(actual, target)
            # Native in-place outputs are input-index tokens, not new arrays.
            assert isinstance(buffer, int) and buffer == output_idx + 1
            assert c.input_arrays[buffer].dtype == target.dtype
        assert before == [
            (a.dtype.str, a.shape, a.strides, a.tobytes()) for a in arrays
        ]
        assert compute_observations[-1] == ["torch.float32"] * 10
        for j in (1, 2, 3):
            assert c.golden_arrays[j - 1].shape == arrays[j].shape
            assert not np.shares_memory(c.golden_arrays[j - 1], arrays[j])
        count_before = len(compare_observations)
        assert compare(c, expected).passed == "PASS"
        if layout != "empty":
            consumed = compare_observations[count_before:]
            assert len(consumed) == 3
            assert [r["golden_dtype"] for r in consumed] == [dtype] * 3
            # Prove that compare consumed the actual normalized Golden payload.
            # The independent oracle may use different NaN payload bits; same()
            # above still checks every non-NaN bit and every NaN position.
            assert [r["golden_sha256"] for r in consumed] == [
                digest(a) for a in c.golden_arrays
            ]
        finite_rounding = sum(
            int(
                np.count_nonzero(
                    a[np.isfinite(a) & np.isfinite(b)]
                    != b[np.isfinite(a) & np.isfinite(b)].astype(a.dtype)
                )
            )
            for a, b in zip(high, expected)
        )
        if dtype == "float16" and layout == "finite_vector":
            assert finite_rounding > 0
            assert np.isinf(expected[0][2]) and np.isinf(expected[1][2])
            assert np.isfinite(expected[2][2]), "p must use uncast internal v/m"
        if layout == "special_vector":
            wrong = [a.copy() for a in expected]
            wrong[0].reshape(-1)[np.flatnonzero(np.isnan(wrong[0]))[0]] = 1
            assert compare(c, wrong).passed == "FAIL", (
                "NaN mismatch must remain a failure"
            )
        if layout == "finite_vector":
            wrong = [np.zeros_like(a) for a in expected]
            assert compare(c, wrong).passed == "FAIL", "No blanket comparison PASS"
        checks.append(
            {
                "dtype": dtype,
                "layout": layout,
                "three_outputs": "PASS",
                "finite_values_changed_by_final_cast": finite_rounding,
                "actual_native_compare": True,
                "CPU_fixture_not_DUT": True,
            }
        )

# Native Promote uses temporary metadata; the restored actual output dtype must win.
for dtype in ("float16", "float32"):
    arrays = fixture(dtype, "scalar")
    promoted = "float32" if dtype == "float16" else "float64"
    with np.errstate(over="ignore", invalid="ignore"):
        expected = [
            a.astype(dtype)
            for a in reference_high(*(a.astype(promoted) for a in arrays))
        ]
    switches.golden_mode = "Promote"
    c = context(arrays, dtype, "Promote")
    with (
        patch.object(OpInfoKeeper, "info_of", return_value=None),
        patch.dict(golden.__globals__, {"_torch_compute": observed_core}),
        patch.object(native, "__normalize_goldens", observed_normalize),
    ):
        native.gen_output(c)
    for a, b in zip(c.golden_arrays, expected):
        same(a, b)
    assert c.output_dtypes == (dtype,) * 3
    assert compute_observations[-1] == ["torch." + promoted] * 10
    assert compare(c, expected).passed == "PASS"
    checks.append(
        {
            "dtype": dtype,
            "layout": "Promote_metadata_restored",
            "three_outputs": "PASS",
            "compute_dtype": promoted,
            "actual_compare_dtype": dtype,
            "CPU_fixture_not_DUT": True,
        }
    )
switches.golden_mode = "Enable"

# Diagnostic FP64 must remain FP64 internally, even with an explicit lower output dtype.
arrays = tuple(
    np.asarray(v, dtype=np.float64)
    for v in (0, 1 + 2**-40, 1 + 2**-41, 2, 0.125, 1, 1, 1, 1, 0.125)
)
high = reference_high(*arrays)
for a, b in zip(golden(*arrays), high):
    same(a, b)
assert high[0].item() != np.float64(np.float32(high[0].item()))
with patch.dict(golden.__globals__, {"_torch_compute": observed_core}):
    cast = golden(*arrays, output_dtypes=("float16",) * 3)
assert compute_observations[-1] == ["torch.float64"] * 10
for a, b in zip(cast, high):
    same(a, b.astype("float16"))
c = context(fixture("float16", "scalar"), "float16", "stored_FP64_reference")
native.gen_output(c, stored_goldens=high)
for a, b in zip(c.golden_arrays, high):
    same(a, b.astype("float16"))
assert compare(c, c.golden_arrays).passed == "PASS"
checks.append(
    {
        "layout": "FP64_diagnostic_and_stored_reference",
        "FP64_compute_preserved": True,
        "declared_output_cast_and_native_compare": "PASS",
        "CPU_fixture_not_DUT": True,
    }
)

rows = list(csv.DictReader(CSV.open(newline="")))
assert len(rows) == len({r["testcase_name"] for r in rows}) == 2244
assert sum(any(0 in s for s in ast.literal_eval(r["input_shapes"])) for r in rows) == 4
for row in rows:
    assert row["is_enabled"].upper() == "TRUE"
    assert ast.literal_eval(row["manual_input_binaries"]) == ()
    assert ast.literal_eval(row["manual_golden_binaries"]) == ()
    assert ast.literal_eval(row["output_inplace_indexes"]) == (1, 2, 3)
    assert set(ast.literal_eval(row["input_dtypes"])) == set(
        ast.literal_eval(row["output_dtypes"])
    )
for item in baseline_pins["baseline_core"]:
    assert pin(Path(item["path"])) == item

report = {
    "UTC": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "status": "PASS_CPU_REAL_NATIVE_LOADER_GOLDEN_NORMALIZER_COMPARE_NOT_DUT",
    "plugin": pin(PLUGIN),
    "runtime": str(RUNTIME),
    "checks": checks,
    "check_count": len(checks),
    "compute_observations": compute_observations,
    "normalizer_observations": normalizer_observations,
    "actual_compare_consumed_arrays": compare_observations,
    "input_checks_and_provider_AST_unchanged": True,
    "compute_AST_equivalent_except_approved_sqrt_injection": True,
    "expected_reference": "Frozen formula with independent NumPy FP64 sqrt rounded immediately to FP32",
    "CSV": pin(CSV),
    "original2244_preserved": True,
    "published_cases_added": 0,
    "all_baseline_core_postpins_unchanged": True,
    "device_or_formal_full_regression_PASS_credit": 0,
    "CPU_affinity": sorted(os.sched_getaffinity(0)),
    "old_or_CPU_credit_to_new2244": 0,
}
args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(
    json.dumps(
        {
            "status": report["status"],
            "checks": len(checks),
            "report": str(args.output),
            "DUT_execution": False,
        }
    )
)
