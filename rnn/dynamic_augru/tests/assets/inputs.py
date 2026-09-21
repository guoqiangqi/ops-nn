#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Input customization for DynamicAUGRU tests."""

import re

import numpy as np

_NONFINITE_CASE = re.compile(
    r"^dynamic_augru_special_\d+_nonfinite_"
    r"(?P<value>nan|posinf|neginf)_"
    r"(?P<input>x|weight_input|weight_hidden|weight_att|bias_input|bias_hidden|init_h)_"
    r"(?P<position>first|middle|tail|padding)_"
)


def dynamic_augru_inputs(
    x,
    weight_input,
    weight_hidden,
    weight_att,
    bias_input=None,
    bias_hidden=None,
    seq_length=None,
    init_h=None,
    **kwargs,
):
    """Constrain semantic inputs and inject named NaN/Inf test values."""
    testcase_name = str(kwargs.get("testcase_name", ""))
    np.asarray(weight_att)[...] = np.clip(weight_att, 0.0, 1.0)
    if seq_length is not None and np.asarray(seq_length).dtype == np.float16:
        time, batch, hidden = np.asarray(seq_length).shape
        lengths = np.arange(batch, dtype=np.int32) % (time + 1)
        mask = np.arange(time, dtype=np.int32)[:, None, None] < lengths[None, :, None]
        np.asarray(seq_length)[...] = np.broadcast_to(mask, (time, batch, hidden))

    match = _NONFINITE_CASE.match(testcase_name)
    if match is not None:
        arrays = {
            "x": x,
            "weight_input": weight_input,
            "weight_hidden": weight_hidden,
            "weight_att": weight_att,
            "bias_input": bias_input,
            "bias_hidden": bias_hidden,
            "init_h": init_h,
        }
        target_name = match.group("input")
        target = arrays[target_name]
        if target is None:
            raise ValueError(f"{testcase_name}: target input {target_name} is absent")
        target = np.asarray(target)
        value = {
            "nan": np.nan,
            "posinf": np.inf,
            "neginf": -np.inf,
        }[match.group("value")]
        position = match.group("position")
        if position == "padding":
            if target_name == "x":
                target[-1, 0, 0] = value
            elif target_name == "weight_att":
                target[-1, 0] = value
            else:
                raise ValueError(
                    f"{testcase_name}: padding position is invalid for {target_name}"
                )
        else:
            flat_index = {
                "first": 0,
                "middle": target.size // 2,
                "tail": target.size - 1,
            }[position]
            target.flat[flat_index] = value
        arrays[target_name] = target
        x = arrays["x"]
        weight_input = arrays["weight_input"]
        weight_hidden = arrays["weight_hidden"]
        weight_att = arrays["weight_att"]
        bias_input = arrays["bias_input"]
        bias_hidden = arrays["bias_hidden"]
        init_h = arrays["init_h"]
    return (
        x,
        weight_input,
        weight_hidden,
        weight_att,
        bias_input,
        bias_hidden,
        seq_length,
        init_h,
    )
