# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile and execute the unchanged Host Init function emitted by the generator."""

import re
import shutil
import subprocess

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


@pytest.mark.parametrize("size", [1, 4, 8, 12, 13])
def test_generated_host_init_copies_every_tiling_byte(tmp_path, monkeypatch, size):
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("A Host C++ compiler is required")
    helper = load_helper("tiling_data_def_build.py", monkeypatch)
    input_header = tmp_path / "demo_tiling.h"
    input_header.write_text(
        f"BEGIN_TILING_DATA_DEF(DemoTiling)\nTILING_DATA_FIELD_DEF_ARR(uint8_t, {size}, bytes)\nEND_TILING_DATA_DEF\n"
    )
    generated = tmp_path / "generated.h"
    helper.gen_tiling(str(input_header), str(generated))
    text = generated.read_text()
    # The SDK metadata include and device-only attributes are irrelevant to the
    # generated Host function; extract its complete struct and #else branch.
    struct_match = re.search(r"#pragma pack\(1\).*?#pragma pack\(\)", text, re.S)
    assert struct_match is not None
    host_match = re.search(r"#else\n(.*?)#endif", text, re.S)
    assert host_match is not None
    code = (
        "#include <cstdint>\n#include <cstring>\n"
        + struct_match.group(0)
        + "\n"
        + host_match.group(1)
    )
    code += f"\nint main() {{ alignas(8) uint8_t input[{size}]; for (int i=0;i<{size};++i) input[i]=i+1; DemoTiling value{{}}; InitDemoTiling(input, &value); return std::memcmp(input, &value, {size}) == 0 ? 0 : 1; }}\n"
    cpp = tmp_path / "copy.cpp"
    cpp.write_text(code)
    binary = tmp_path / "copy"
    built = subprocess.run(
        [compiler, "-std=c++17", str(cpp), "-o", str(binary)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    result = subprocess.run([str(binary)], capture_output=True, timeout=10)
    assert result.returncode == 0
