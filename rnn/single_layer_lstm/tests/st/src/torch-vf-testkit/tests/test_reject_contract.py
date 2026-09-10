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

"""The rejection contract: does this operator refuse what it says it refuses, for the stated reason.

WHY THIS IS NOT IN THE TTK MATRIX

TTK has no notion of an expected failure. `framework_api/profiling.py:310-313` turns any exception
into `precision_status = "FAIL"`, so a refusal and a defect are the same row in the report; upstream
scored theirs by re-reading the log afterwards and still lost two rows to it. Our case is worse:
both reference legs are `torch._VF.lstm`, which computes bidirectional, fp16 and hidden_size 256
without complaint, so a refusal would render as "only the tested leg died" -- exactly what a real
defect looks like.

It is also better in one way, and this file is that way: the refusal is our own TORCH_CHECK, so the
message can be asserted rather than merely observed.

TWO KINDS, TWO JUDGEMENTS

  A  semantically invalid   torch refuses too -- assert that BOTH refuse.
  B  outside our window     torch computes it -- assert only that WE refuse, and report these under
                            "operator window", never under "failures". Refusing is the design.

Run with the case table the generator writes:

    pytest tests/ --cases /path/to/torch-vf-lstm-reject.csv

Options and parametrisation are in conftest.py -- pytest only honours `pytest_addoption` there.
"""

from __future__ import annotations

import ast
import os
from contextlib import contextmanager

import pytest
import torch

import npu_vf_testkits


@contextmanager
def environment(overrides: dict):
    """Set, then restore. Safe to do mid-process: the plugin reads NPU_VF_TESTKITS_NO_PAD on every
    call rather than caching it, precisely so a switch flipped here actually takes effect."""
    saved = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _build(row, device, dtype_of):
    """Materialise the row's tensors. Shapes may be deliberately malformed -- that is the point --
    so nothing here validates them."""
    shapes = ast.literal_eval(row["tensor_view_shapes"])
    dtypes = ast.literal_eval(row["tensor_dtypes"])

    def make(shape, dt):
        return torch.empty(shape, dtype=dtype_of(dt), device=device).uniform_(-0.2, 0.2)

    x = make(shapes[0], dtypes[0])
    hx = [make(s, d) for s, d in zip(shapes[1], dtypes[1])]
    params = [make(s, d) for s, d in zip(shapes[2], dtypes[2])]
    return x, hx, params


def _call(api: str, x, hx, params, attrs):
    fn = npu_vf_testkits.lstm_train if api.endswith("lstm_train") else npu_vf_testkits.lstm
    return fn(
        x,
        hx,
        params,
        attrs["has_biases"],
        attrs["num_layers"],
        attrs["dropout"],
        attrs["train"],
        attrs["bidirectional"],
        attrs["batch_first"],
    )


def test_refuses(row, request):
    device = request.config.getoption("--device")
    attrs = ast.literal_eval(row["attributes"])
    env = ast.literal_eval(row["env"]) if row.get("env") else {}
    expect = row["expect_message"]

    dtype_of = {"float32": torch.float32, "float16": torch.float16, "float64": torch.float64,
                "bfloat16": torch.bfloat16, "int32": torch.int32, "int64": torch.int64}.get

    with environment(env):
        x, hx, params = _build(row, device, dtype_of)
        with pytest.raises(Exception) as ours:
            _call(row["api_name"], x, hx, params, attrs)

    message = str(ours.value)
    if expect:
        assert expect in message, (
            f"{row['testcase_name']} was refused, but for a different reason than the table names.\n"
            f"  expected to contain: {expect!r}\n  got: {message}"
        )

    if row["kind"] == "A":
        # torch has to turn it down as well, or the row is not describing an invalid call at all --
        # it is describing something we refuse and PyTorch supports, which belongs in kind B.
        cx, chx, cp = _build(row, "cpu", dtype_of)
        with pytest.raises(Exception):
            torch._VF.lstm(cx, chx, cp, attrs["has_biases"], attrs["num_layers"], attrs["dropout"],
                           attrs["train"], attrs["bidirectional"], attrs["batch_first"])
