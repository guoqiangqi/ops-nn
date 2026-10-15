# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The replay parser must accept actual wrapped macro calls already in NN headers."""

import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest


def load_generator(monkeypatch):
    root = Path(
        os.environ.get("REPLAY_TILING_SOURCE_ROOT", Path(__file__).resolve().parents[2])
    )
    path = root / "scripts/util/tiling_data_def_build.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("wrapped_tiling_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return root, module


@pytest.mark.parametrize(
    "relative",
    [
        "norm/batch_norm/op_host/arch35/batch_norm_tiling.h",
        "norm/batch_norm_ext2/op_host/arch35/batch_norm_ext2_tiling.h",
        "norm/batch_norm_v3/op_host/batch_norm_v3_tiling.h",
    ],
)
def test_actual_batchnorm_headers_generate_complete_fields(
    tmp_path, monkeypatch, relative
):
    root, generator = load_generator(monkeypatch)
    output = tmp_path / "generated.h"
    generator.gen_tiling(str(root / relative), str(output))
    generated = output.read_text()
    for name in [
        "formerBlockOuter",
        "formerCoreBinaryAddQuotient",
        "tailCoreBinaryAddQuotient",
    ]:
        assert f"int64_t {name} = 0;" in generated


def test_single_line_macro_control_remains_supported(tmp_path, monkeypatch):
    _, generator = load_generator(monkeypatch)
    source = tmp_path / "demo_tiling.h"
    source.write_text(
        "BEGIN_TILING_DATA_DEF(DemoTiling)\nTILING_DATA_FIELD_DEF(uint32_t, rows)\nEND_TILING_DATA_DEF\n"
    )
    output = tmp_path / "generated.h"
    generator.gen_tiling(str(source), str(output))
    assert "uint32_t rows = 0;" in output.read_text()


def run_generated_host_roundtrip(generated, tmp_path):
    text = generated.read_text()
    structures = re.findall(r"#pragma pack\(1\).*?#pragma pack\(\)", text, re.S)
    host_functions = re.findall(r"#else\n(.*?)#endif", text, re.S)
    assert len(structures) == len(host_functions) == 1
    name = re.search(r"struct\s+(\w+)", structures[0]).group(1)
    # Compile the complete unchanged generated structure and Host function.
    # Device attributes and the SDK metadata include are outside this Host test.
    cpp = tmp_path / "roundtrip.cpp"
    cpp.write_text(
        "#include <cstdint>\n#include <cstring>\n#include <iostream>\n"
        + structures[0]
        + "\n"
        + host_functions[0]
        + f"\nint main() {{ uint8_t storage[sizeof({name})+1]; uint8_t* input=storage+1; "
        + f"for (unsigned i=0;i<sizeof({name});++i) input[i]=i%251+1; "
        + f"{name} result{{}}; Init{name}(input,&result); "
        + f"std::cout << sizeof({name}); return std::memcmp(input,&result,sizeof(result))==0 ? 0 : 1; }}\n"
    )
    compiler = shutil.which("c++") or shutil.which("g++")
    assert compiler, "A native Host C++ compiler is required"
    executable = tmp_path / "roundtrip"
    built = subprocess.run(
        [compiler, "-std=c++17", str(cpp), "-o", str(executable)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    result = subprocess.run(
        [str(executable)], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, (
        f"Generated Host Init loses bytes (sizeof={result.stdout})"
    )
    return int(result.stdout)


@pytest.mark.parametrize("size", [1, 4, 8, 12, 13])
def test_parsed_layout_copies_all_bytes_including_small_tails(
    tmp_path, monkeypatch, size
):
    _, generator = load_generator(monkeypatch)
    source = tmp_path / "layout_tiling.h"
    source.write_text(
        "BEGIN_TILING_DATA_DEF(LayoutTiling)\n"
        f"TILING_DATA_FIELD_DEF_ARR(uint8_t,\n{size},\nbytes)\n"
        "END_TILING_DATA_DEF\n"
    )
    output = tmp_path / "generated.h"
    generator.gen_tiling(str(source), str(output))
    assert run_generated_host_roundtrip(output, tmp_path) == size


@pytest.mark.parametrize(
    "relative,size",
    [
        ("activation/heaviside/op_host/heaviside_tiling.h", 13),
        (
            "experimental/index/npu_scatter_add/op_host/arch22/npu_scatter_add_tiling.h",
            17,
        ),
    ],
)
def test_actual_odd_sized_header_host_roundtrip(tmp_path, monkeypatch, relative, size):
    root, generator = load_generator(monkeypatch)
    output = tmp_path / "generated.h"
    generator.gen_tiling(str(root / relative), str(output))
    assert run_generated_host_roundtrip(output, tmp_path) == size
