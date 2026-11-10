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

"""TTK plugin: branch NPU vs existing NumPy golden vs native PyTorch CPU.

Uses compare_context from ops-test-kit 2.8+. No remote service is required.
Every element is checked. NaN locations and infinity signs must match. For
floating accumulation the bound is gamma(count, float32) * sum(abs(grad)) plus
one destination epsilon and float32 flush-to-zero allowance. It never accepts
an arbitrary fraction of mismatches. Integer results must match exactly.
"""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch


def _load(filename):
    path = Path(__file__).resolve().parents[2] / "assets" / filename
    spec = importlib.util.spec_from_file_location("max_pool_review_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_golden = _load("golden.py")
_reference = _load("torch_reference.py")
_numpy_reference = _load("numpy_reference.py")
torch.set_num_threads(2)

__spec__ = {"max_pool_v3_grad": "MaxPoolV3GradThreeWaySpec"}


def _mismatches(actual, expected, bound):
    actual, expected = np.asarray(actual), np.asarray(expected)
    special_equal = (np.isnan(actual) & np.isnan(expected)) | (actual == expected)
    with np.errstate(invalid="ignore", over="ignore"):
        finite_equal = (
            np.isfinite(actual)
            & np.isfinite(expected)
            & (np.abs(actual.astype(np.float64) - expected.astype(np.float64)) <= bound)
        )
    return int(np.count_nonzero(~(special_equal | finite_equal)))


class MaxPoolV3GradThreeWaySpec:
    @staticmethod
    def golden(orig_input, orig_output, grad, **kwargs):
        attrs = _reference._attributes(kwargs)
        result = _numpy_reference.vectorized_reference(
            orig_input, orig_output, grad, **attrs
        )
        if str(orig_input.dtype).startswith(("int", "uint")):
            result = result.astype(orig_input.dtype)
        # Check equivalence to the repository's original golden on small cases.
        # Large cases use the same NumPy selection semantics vectorized by row.
        if orig_input.size <= 65536:
            original = _golden._golden(orig_input, orig_output, grad, attrs, exact=True)
            if not np.array_equal(result, original, equal_nan=True):
                raise AssertionError(
                    "Vectorized NumPy reference differs from original golden"
                )
        return [result]

    @staticmethod
    def customize_inputs(orig_input, orig_output, grad, **kwargs):
        # Infinite CSV endpoints are finite-clamped by some input generators.
        # These named cases require every input element to be exactly -inf.
        if str(kwargs.get("testcase_name", "")).endswith("_neginf"):
            orig_input.fill(-np.inf)
        return orig_input, orig_output, grad

    @staticmethod
    def compare(npu, golden, *, compare_context, **kwargs):
        context = compare_context
        inputs = context.input_tensors
        if inputs is None:
            raise RuntimeError("Independent three-way check needs the original inputs")
        dtype = str(np.asarray(npu).dtype)
        integer = dtype.startswith(("int", "uint"))
        native, absolute, counts = _reference.native_reference(
            *inputs, return_bounds=True, **dict(context.attributes)
        )
        if integer:
            target = native.astype(np.asarray(npu).dtype)
            pair_errors = {
                "numpy_vs_torch": int(np.count_nonzero(np.asarray(golden) != target)),
                "npu_vs_numpy": int(
                    np.count_nonzero(np.asarray(npu) != np.asarray(golden))
                ),
                "npu_vs_torch": int(np.count_nonzero(np.asarray(npu) != target)),
            }
            max_bound = 0.0
        else:
            epsilon = {"float32": 2.0**-23, "float16": 2.0**-10, "bfloat16": 2.0**-7}[
                dtype
            ]
            # NumPy and torch both accumulate exact source dtype values in f64.
            u64 = 2.0**-53
            ref_bound = (counts + 1) * u64 * absolute
            u32 = 2.0**-24
            gamma = counts * u32 / (1 - counts * u32)
            bound = gamma * absolute + epsilon * np.abs(native)
            bound += np.finfo(np.float32).tiny * np.maximum(counts, 1)
            with np.errstate(over="ignore", invalid="ignore"):
                target = native.astype(np.asarray(npu).dtype)
                rounded_golden = np.asarray(golden).astype(np.asarray(npu).dtype)
            pair_errors = {
                "numpy_vs_torch": _mismatches(golden, native, ref_bound),
                "npu_vs_numpy": _mismatches(npu, rounded_golden, bound),
                "npu_vs_torch": _mismatches(npu, target, bound),
            }
            finite_bounds = bound[np.isfinite(bound)]
            max_bound = float(finite_bounds.max()) if finite_bounds.size else 0.0
        record = {
            "testcase_name": context.testcase_name,
            "dtype": dtype,
            "shape": list(np.asarray(npu).shape),
            "elements": int(np.asarray(npu).size),
            "pair_mismatches": pair_errors,
            "max_forward_error_bound": max_bound,
            "pass": not any(pair_errors.values()),
        }
        output_dir = Path(
            os.environ.get("MAX_POOL_REVIEW_RESULTS", "/tmp/max_pool_v3_grad_three_way")
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / (context.testcase_name + ".json")).write_text(
            json.dumps(record, indent=2) + "\n"
        )
        return {
            "pass": record["pass"],
            "precision": 100.0 if record["pass"] else 0.0,
            "error_info": None if record["pass"] else json.dumps(pair_errors),
            "metrics": pair_errors,
        }
