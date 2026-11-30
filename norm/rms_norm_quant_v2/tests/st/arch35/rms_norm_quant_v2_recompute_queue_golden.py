# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent FP32 formula for the recompute merged-queue regression."""

import numpy as np


def golden(
    x,
    gamma,
    scales1,
    scales2=None,
    zero_points1=None,
    zero_points2=None,
    beta=None,
    **kwargs,
):
    xf = np.asarray(x, dtype=np.float32)
    normalized = xf * np.reciprocal(
        np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + kwargs.get("epsilon", 1e-6))
    )
    value = normalized * np.asarray(gamma, dtype=np.float32)
    if beta is not None:
        value = value + np.asarray(beta, dtype=np.float32)

    def quantize(scale, offset):
        scaled = (
            value / np.asarray(scale, dtype=np.float32)
            if kwargs.get("div_mode", True)
            else value * np.asarray(scale, dtype=np.float32)
        )
        if offset is not None:
            scaled = scaled + np.asarray(offset, dtype=np.float32)
        return np.clip(np.rint(scaled), -128, 127).astype(np.int8)

    outputs = [
        quantize(scales1, zero_points1),
        quantize(scales2, zero_points2) if scales2 is not None else None,
    ]
    if kwargs.get("output_rstd", False):
        outputs.append(
            np.reciprocal(
                np.sqrt(
                    np.mean(xf * xf, axis=-1, keepdims=True)
                    + kwargs.get("epsilon", 1e-6)
                )
            ).astype(np.float32)
        )
    return outputs


class RmsNormQuantRecomputeQueueSpec:
    golden = staticmethod(golden)
    tolerance = {"int8": {"standard": "quant"}, "float32": {"standard": "stat_rel_err"}}


__golden__ = {"kernel": {"rms_norm_quant_v2": "golden", "rms_norm_quant_v3": "golden"}}
__spec__ = {
    "rms_norm_quant_v2": "RmsNormQuantRecomputeQueueSpec",
    "rms_norm_quant_v3": "RmsNormQuantRecomputeQueueSpec",
}
