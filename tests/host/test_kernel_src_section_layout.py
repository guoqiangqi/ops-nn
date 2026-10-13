# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""INI header lookup must use the index found after whitespace normalization."""

import configparser

import pytest

import importlib.util
from pathlib import Path


def load_helper(filename, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts/util" / filename
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("remaining_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("header", ["[Demo] \n", "  [Demo]\n", "[Demo]"])
def test_valid_section_header_layout_is_rewritten(tmp_path, monkeypatch, header):
    helper = load_helper("insert_kernel_src.py", monkeypatch)
    path = tmp_path / "aic-ascend950-ops-info.ini"
    path.write_text(header)
    helper.insert_ini_kernel_src(
        "Demo ascend950 arch35/kernel.cpp", str(tmp_path), "ascend950"
    )
    parsed = configparser.ConfigParser()
    parsed.read(path)
    assert parsed["Demo"]["kernelSrc.value"] == "arch35/kernel.cpp"
