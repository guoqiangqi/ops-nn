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

"""Golden reference for FakeQuantWithMinMaxVarsPerChannelGradient.

Per-channel QAT backward. Implements the documented contract (README):

  - per-channel nudge: q_min = 1 if narrow_range else 0, q_max = 2^num_bits - 1,
    scale = (max - min) / (q_max - q_min), nudged zero point = round(q_min - min/scale)
    clipped to [q_min, q_max], nudged_min = (q_min - zp) * scale,
    nudged_max = (q_max - zp) * scale.
  - degenerate channel (max <= min): pass gradients through, bp_min/bp_max = 0, realised with
    -inf/+inf nudged bounds to match the forward/TF reference.
  - backprops_wrt_x = gradients * mask with mask = (nudged_min <= x <= nudged_max); a NaN
    element yields mask = 0 (documented).
  - backprops_wrt_min = sum_{x < nudged_min} gradients, backprops_wrt_max = sum_{x > nudged_max}
    over all leading axes (per channel). The nudge is computed in float64 for reference precision.

Inputs arrive as numpy.ndarray on the Kernel/GEIR route; num_bits / narrow_range are attributes.
"""

import numpy as np

__golden__ = {
    "kernel": {
        "FakeQuantWithMinMaxVarsPerChannelGradient": (
            "fake_quant_with_min_max_vars_per_channel_gradient_golden"
        ),
        # Compatibility alias: some prepared TTK case CSVs bind op_name to the installed
        # opInterface value (snake_case) instead of the GE op_type (CamelCase).
        "fake_quant_with_min_max_vars_per_channel_gradient": (
            "fake_quant_with_min_max_vars_per_channel_gradient_golden"
        ),
    }
}

# Explicit module-level TestSpec registration (newer TTK spec convention) alongside the legacy
# __golden__ mapping above, so both discovery mechanisms resolve this operator.
__spec__ = {
    "FakeQuantWithMinMaxVarsPerChannelGradient": (
        "FakeQuantWithMinMaxVarsPerChannelGradientTestSpec"
    )
}


def fake_quant_with_min_max_vars_per_channel_gradient_golden(
    gradients, x, min, max, *, num_bits=8, narrow_range=False, **kwargs
):
    g = np.asarray(gradients, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    mn = np.asarray(min, dtype=np.float32).reshape(-1)
    mx = np.asarray(max, dtype=np.float32).reshape(-1)
    if x.ndim == 0:
        x = x.reshape(1)

    q_min = 1 if narrow_range else 0
    q_max = 2 ** int(num_bits) - 1
    channel = mn.shape[-1]

    mn_d = mn.astype(np.float64)
    mx_d = mx.astype(np.float64)
    degenerate = mx_d <= mn_d
    safe_min = np.where(degenerate, np.zeros_like(mn_d), mn_d)
    safe_max = np.where(degenerate, np.ones_like(mx_d), mx_d)
    scale = (safe_max - safe_min) / float(q_max - q_min)
    zp = q_min - safe_min / scale
    nudged_zp = np.clip(np.round(zp), float(q_min), float(q_max))
    nudged_min = ((q_min - nudged_zp) * scale).astype(np.float32)
    nudged_max = ((q_max - nudged_zp) * scale).astype(np.float32)
    nudged_min = np.where(
        degenerate, np.float32(-np.inf), nudged_min
    ).astype(np.float32)
    nudged_max = np.where(
        degenerate, np.float32(np.inf), nudged_max
    ).astype(np.float32)

    shape = [1] * x.ndim
    shape[-1] = channel
    n_min = nudged_min.reshape(shape)
    n_max = nudged_max.reshape(shape)

    # mask: ordered comparisons so a NaN element yields 0 (README contract).
    mask = ((x >= n_min) & (x <= n_max)).astype(x.dtype)
    bpx = (g * mask).astype(np.float32)

    min_mask = (x < n_min).astype(x.dtype)
    max_mask = (x > n_max).astype(x.dtype)
    not_deg = (~degenerate).astype(np.float32)
    if x.ndim > 1:
        dims = tuple(range(x.ndim - 1))
        bpm = (g * min_mask).astype(np.float64).sum(axis=dims).astype(np.float32)
        bpmx = (g * max_mask).astype(np.float64).sum(axis=dims).astype(np.float32)
    else:
        bpm = (g * min_mask).astype(np.float32)
        bpmx = (g * max_mask).astype(np.float32)

    return [
        (bpx * 1.0).astype(np.float32),
        (bpm * not_deg).astype(np.float32),
        (bpmx * not_deg).astype(np.float32),
    ]


class FakeQuantWithMinMaxVarsPerChannelGradientTestSpec:
    """TestSpec class for the newer TTK spec convention (Kernel/GEIR route)."""

    def golden(gradients, x, min, max, *, num_bits=8, narrow_range=False, **kwargs):
        return fake_quant_with_min_max_vars_per_channel_gradient_golden(
            gradients, x, min, max, num_bits=num_bits, narrow_range=narrow_range
        )
