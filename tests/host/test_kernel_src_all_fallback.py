# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check real INI files after generic and SoC-specific kernel selection."""

import configparser

import pytest

import importlib.util
from pathlib import Path


def load_helper(filename):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "build_helper", root / "scripts/util" / filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_kernel_source(ini):
    parser = load_helper("opdesc_parser.py")
    descriptions = parser.get_op_desc(str(ini), [], [], parser.OpDesc, ["Demo"])
    assert len(descriptions) == 1
    return descriptions[0]


@pytest.mark.parametrize(
    "entries",
    [
        "Demo ALL common/kernel.cpp,Demo ascend950 arch35/kernel.cpp",
        "Demo ascend950 arch35/kernel.cpp,Demo ALL common/kernel.cpp",
    ],
)
@pytest.mark.parametrize(
    "key",
    [
        "kernelSrc.value=",
        "kernelSrc.value = ",
        "  KernelSrc.Value= ",
        "KERNELSRC.VALUE = ",
    ],
)
def test_soc_specific_source_survives_all_fallback(tmp_path, entries, key):
    helper = load_helper("insert_kernel_src.py")
    ini = tmp_path / "aic-ascend950-ops-info.ini"
    ini.write_text(f"[Demo]\n{key}old/kernel.cpp\nother.value=preserved\n")
    helper.insert_ini_kernel_src(entries, str(tmp_path), "ascend950")
    parsed = configparser.ConfigParser()
    parsed.read(ini)
    assert parsed["Demo"]["kernelSrc.value"] == "arch35/kernel.cpp"
    assert parsed["Demo"]["other.value"] == "preserved"
    assert ini.read_text().lower().count("kernelsrc.value") == 1
    assert parse_kernel_source(ini).kernel_src == "arch35/kernel.cpp"


@pytest.mark.parametrize(
    "key", ["kernelSrc.value=", "kernelSrc.value = ", "  KernelSrc.Value= "]
)
def test_all_fallback_preserves_an_existing_specific_source(tmp_path, key):
    helper = load_helper("insert_kernel_src.py")
    ini = tmp_path / "aic-ascend950-ops-info.ini"
    ini.write_text(f"[Demo]\n{key}arch35/kernel.cpp\n")
    before = ini.read_bytes()
    helper.insert_ini_kernel_src(
        "Demo ALL common/kernel.cpp", str(tmp_path), "ascend950"
    )
    assert ini.read_text() == "[Demo]\nkernelSrc.value=arch35/kernel.cpp\n"
    if key == "kernelSrc.value=":
        assert ini.read_bytes() == before
    assert parse_kernel_source(ini).kernel_src == "arch35/kernel.cpp"


def test_all_fallback_fills_missing_source(tmp_path):
    helper = load_helper("insert_kernel_src.py")
    ini = tmp_path / "aic-ascend950-ops-info.ini"
    ini.write_text("[Demo]\nother.value=preserved\n")
    helper.insert_ini_kernel_src(
        "Demo ALL common/kernel.cpp", str(tmp_path), "ascend950"
    )
    parsed = configparser.ConfigParser()
    parsed.read(ini)
    assert parsed["Demo"]["kernelSrc.value"] == "common/kernel.cpp"
    assert parse_kernel_source(ini).kernel_src == "common/kernel.cpp"


@pytest.mark.parametrize(
    "entry", ["Demo ALL common/kernel.cpp", "Demo ascend950 arch35/kernel.cpp"]
)
@pytest.mark.parametrize(
    "header, existing",
    [
        ("  [Demo]\n", False),
        ("  [Demo]\n", True),
        ("[Demo]  \n", False),
        ("[Demo]  \n", True),
        ("[Demo]", False),
    ],
)
def test_normalized_section_headers_and_final_header_without_newline(
    tmp_path, entry, header, existing
):
    helper = load_helper("insert_kernel_src.py")
    ini = tmp_path / "aic-ascend950-ops-info.ini"
    if header.endswith("\n"):
        content = header + ("kernelSrc.value=old/kernel.cpp\n" if existing else "")
        content += "[Unrelated]\nvalue=kept\n"
    else:
        content = "[Unrelated]\nvalue=kept\n" + header
    ini.write_text(content)
    helper.insert_ini_kernel_src(entry, str(tmp_path), "ascend950")
    parsed = configparser.ConfigParser()
    parsed.read(ini)
    expected = "old/kernel.cpp" if existing and " ALL " in entry else entry.split()[-1]
    assert parsed["Demo"]["kernelSrc.value"] == expected
    assert parse_kernel_source(ini).kernel_src == expected
    assert parsed["Unrelated"]["value"] == "kept"
    assert ini.read_text().lower().count("kernelsrc.value") == 1


@pytest.mark.parametrize(
    "key", ["kernelSrc.value=", "KernelSrc.Value = ", "KERNELSRC.VALUE\t=\t"]
)
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("mode", ["generic_first", "specific_first", "generic_only"])
def test_writer_output_is_consumed_by_production_parser(
    tmp_path, key, newline, dynamic, mode
):
    helper = load_helper("insert_kernel_src.py")
    path = "arch35/dynamic" if dynamic else "arch35/static"
    ini = tmp_path / "aic-ascend950-ops-info.ini"
    lines = [
        "; keep this comment",
        "[Demo]",
        "opFile.value=demo",
        f"{key}{path}  ",
        f"dynamicShapeSupport.flag={str(dynamic).lower()}",
        "other.value = untouched",
        "[Unrelated]",
        "value=kept",
    ]
    ini.write_bytes((newline.join(lines) + newline).encode())
    generic = "Demo ALL common/fallback"
    specific = f"Demo ascend950 {path}"
    entries = {
        "generic_first": f"{generic},{specific}",
        "specific_first": f"{specific},{generic}",
        "generic_only": generic,
    }
    helper.insert_ini_kernel_src(entries[mode], str(tmp_path), "ascend950")
    description = parse_kernel_source(ini)
    assert description.kernel_src == path
    assert description.dynamic_shape is dynamic
    assert description.op_file == "demo"
    assert ini.read_text().splitlines() == [
        *lines[:3],
        f"kernelSrc.value={path}",
        *lines[4:],
    ]
