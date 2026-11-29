# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Checks deterministic output formatting for generated compile scripts."""

import importlib.util
from pathlib import Path


def load_file(relative, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    path = root / relative
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("bin_param_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_op_debug_config_is_sorted(monkeypatch):
    helper = load_file("scripts/util/ascendc_bin_param_build.py", monkeypatch)

    assert (
        helper.format_op_debug_config({"oom", "dump_cce", "sanitizer"})
        == "dump_cce,oom,sanitizer"
    )
