# Copyright (c) 2026 Ethan_Zou.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP8/FP4 types already used by NN operators need valid runtime key codes."""

import pytest

import importlib.util
from pathlib import Path


def load_helper(filename, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts/util" / filename
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("key_tiling_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "dtype,code",
    [
        ("hifloat8", 34),
        ("float8_e5m2", 35),
        ("float8_e4m3fn", 36),
        ("float8_e8m0", 37),
        ("float4_e2m1", 40),
        ("float4_e1m2", 41),
        ("float16", 1),
        ("bfloat16", 27),
    ],
)
def test_supported_numeric_types_have_protocol_codes(monkeypatch, dtype, code):
    helper = load_helper("insert_simplified_keys.py", monkeypatch)
    support = {"inputs": [{"dtype": dtype, "format": "ND"}]}
    assert helper.get_all_input_parameters(support) == f"{code},2"
