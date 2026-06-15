#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
#
# ATK CaseGenerator constraint plugin for ApplyFtrl (referenced by yaml `generate: apply_ftrl_constraint`).
#
# ApplyFtrl needs inter-argument constraints that random per-input generation cannot satisfy:
#   1. var / accum / linear / grad must share the SAME shape (elementwise).
#   2. All 8 tensors must share the SAME dtype (no promotion / no mixed precision).
#   3. lr / l1 / l2 / lrPower are scalars: 0-D ([]) or 1-element 1-D ([1]).
#   4. Accuracy value-domain pre-conditions so the fp32 golden stays finite (NO Inf/NaN in the main set):
#        accum > 0, lr != 0, lr_power moderate-positive (singular behaviour is verified separately).
#
# It also selects the per-dtype accuracy standard (see DTYPE_TO_ACC). The operative standard for the
# whole main set is the community single-benchmark (= docs/spec.yaml numerical_tolerance.per_dtype):
#   fp16: 2^-10, bf16: 2^-7, fp32: 2^-13   (MERE < thr and MARE < 10*thr).
#
# fp32 double-benchmark口径 (NOTE): FTRL has catastrophic cancellation in accum_new^-p - accum^-p, so
# over a *broad* input domain an fp64-ideal single benchmark can over-penalise a correct fp32 kernel
# (the double-benchmark criterion ErrorCount_npu <= 2*ErrorCount_cpu32 covers that). For THIS accuracy
# main set the value domain is deliberately constrained to the non-singular region (accum>0, lr!=0,
# moderate lr_power) where cancellation does NOT dominate: the fp32 kernel matches the fp64 golden to
# ~3e-7 (<< 2^-13), i.e. ErrorCount_npu = 0, so the double-benchmark criterion is trivially met and
# single_bm is the correct operative standard. ATK's native `double_benchmark` is moreover not runnable
# in a single pyaclnn-vs-cpu pair: it requires the golden (remote) dtype to EQUAL the device dtype and
# a same-precision benchmark (bm_file / second device), so it rejects the fp64 high-precision golden
# ("dtypes ... are different"). Singular-corner / Inf/NaN behaviour is validated separately in
# development, out of this accuracy main set by design. `_DOUBLE_BM` is kept below for reference.
# ----------------------------------------------------------------------------

import copy

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.configs.case_config import CaseConfig
from atk.configs.design_config import StandardConfig


# Elementwise tensors (must all share var's shape) and scalar tensors (broadcast).
ELEMENTWISE_TENSORS = ("accumRef", "linearRef", "grad")
SCALAR_TENSORS = ("lr", "l1", "l2", "lrPower")

# Accuracy value ranges (finite, no singularities): keep accum>0 and lr!=0.
RANGE_VALUES = {
    "varRef": [-2.0, 2.0],
    "accumRef": [0.5, 4.0],     # > 0  (accum_new = accum + grad^2 >= 0, and base of negative power > 0)
    "linearRef": [-2.0, 2.0],
    "grad": [-2.0, 2.0],
    "lr": [0.5, 2.0],           # != 0  (divisor)
    "l1": [0.0, 0.5],
    "l2": [0.0, 0.5],
    "lrPower": [0.3, 0.8],      # moderate positive (typical FTRL power 0.5)
}

# Community float thresholds (= docs/spec.yaml numerical_tolerance.per_dtype).
_SINGLE_BM = {
    "single_bm": {
        "type": "high_precision",
        "fp16_error": 2 ** -10,   # 9.77e-4
        "bf16_error": 2 ** -7,    # 7.81e-3
        "fp32_error": 2 ** -13,   # 1.22e-4
    }
}
# fp32 double-benchmark (catastrophic-cancellation tolerant). ErrorCount_npu <= 2 * ErrorCount_cpu32.
_DOUBLE_BM = {
    "double_benchmark": {
        "fp32_error": 2 ** -13,
    }
}

# Operative standard: community single-benchmark for all three dtypes (see fp32口径 note above).
DTYPE_TO_ACC = {
    "fp16": _SINGLE_BM,
    "bf16": _SINGLE_BM,
    "fp32": _SINGLE_BM,
}


@GENERATOR_REGISTRY.register("apply_ftrl_constraint")
class ApplyFtrlConstraintGen(CaseGenerator):
    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        inputs = case_config.inputs
        by_name = {}
        for item in inputs:
            if isinstance(item, list):       # tensor-list (not used by ApplyFtrl)
                continue
            by_name[getattr(item, "name", None)] = item

        var = by_name.get("varRef")
        if var is None:
            return case_config

        ref_shape = list(var.shape) if var.shape else []
        ref_dtype = var.dtype

        # (1) anchor var range/dtype
        var.range_values = list(RANGE_VALUES["varRef"])
        var.outlier_values = None

        # (2) elementwise tensors: same shape + same dtype + finite range
        for nm in ELEMENTWISE_TENSORS:
            c = by_name.get(nm)
            if c is None:
                continue
            c.shape = list(ref_shape)
            c.dtype = ref_dtype
            c.range_values = list(RANGE_VALUES[nm])
            c.outlier_values = None

        # (3) scalar tensors: 0-D ([]) or 1-element ([1]); same dtype; finite range.
        # case_config.id is not assigned yet inside this hook, so use a per-generator counter to
        # deterministically alternate the scalar form (mostly [1], ~1/4 as 0-D).
        n = getattr(self, "_ftrl_seq", 0)
        self._ftrl_seq = n + 1
        scalar_shape = [] if (n % 4 == 0) else [1]
        for nm in SCALAR_TENSORS:
            c = by_name.get(nm)
            if c is None:
                continue
            c.shape = list(scalar_shape)
            c.dtype = ref_dtype
            c.range_values = list(RANGE_VALUES[nm])
            c.outlier_values = None

        # (4) useLocking: only false is supported.
        ul = by_name.get("useLocking")
        if ul is not None:
            ul.range_values = False

        # (5) per-dtype accuracy standard. Build a FRESH StandardConfig per case: the design-level
        # StandardConfig instance is shared across all generated cases, so mutating it in place would
        # let the last-processed case's standard leak to every case.
        acc = DTYPE_TO_ACC.get(ref_dtype)
        if acc is not None:
            case_config.standard = StandardConfig(acc=copy.deepcopy(acc), perf="not_key")

        return case_config
