# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run actual CMake packing and the actual Python INI generation CLI."""

import ast
import configparser
import json
import os
import shutil
import re
import subprocess
import sys
from pathlib import Path

import pytest


def test_include_option_path_survives_cmake_to_ini_round_trip(tmp_path):
    root = Path(
        os.environ.get("KERNEL_OPTION_SOURCE_ROOT", Path(__file__).resolve().parents[2])
    )
    producer = (root / "cmake/gen_ops_info.cmake").read_text()
    match = re.search(
        r"(?ms)^function\(_join_kernel_option_entries.*?^endfunction\(\)", producer
    )
    function = match.group(0) + "\n" if match else ""
    # Read the real packing statement from each tree, so baseline executes the
    # old string(JOIN) rather than a hand-written simulation.
    packing = re.search(
        r'(?m)^  (?:string\(JOIN "/" options_str|_join_kernel_option_entries\(options_str).*',
        producer,
    )
    assert packing is not None
    output = tmp_path / "packed.txt"
    script = tmp_path / "pack.cmake"
    script.write_text(
        function
        + 'set(option_list "Demo ascend950 -I/project/include" "Other ascend950 -O2")\n'
        + packing.group(0)
        + '\nfile(WRITE "'
        + str(output)
        + '" "${options_str}")\n'
    )
    native = shutil.which("cmake")
    packed = subprocess.run(
        [str(native), "-P", str(script)], capture_output=True, text=True, timeout=10
    )
    assert packed.returncode == 0, packed.stdout + packed.stderr
    generated = tmp_path / "config"
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/kernel/binary_script/gen_ops_compile_ini.py"),
            str(generated),
            "",
            "",
            "",
            output.read_text(),
            "--escaped-entries",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    parsed = configparser.ConfigParser()
    parsed.read(generated / "kernel-options-ascend950.ini")
    assert parsed["Demo"]["options"] == "-I/project/include"
    assert parsed["Other"]["options"] == "-O2"


@pytest.mark.parametrize(
    "options", ["-I/opt/inc,-Wno-x", r"-DP=a\b,-Werror", '-DNAME="hello",-O2']
)
def test_real_make_and_bash_keep_options_in_generated_adapter(tmp_path, options):
    root = Path(
        os.environ.get("KERNEL_OPTION_SOURCE_ROOT", Path(__file__).resolve().parents[2])
    )
    fixture = tmp_path / "source"
    fixture.mkdir()
    for directory in ("cmake", "scripts"):
        shutil.copytree(root / directory, fixture / directory)
    producer = (fixture / "cmake/gen_ops_info.cmake").read_text()
    target = re.search(
        r"(?ms)^  add_custom_target\(gen_kernel_options\b.*?^  \)", producer
    )
    assert target is not None
    build = fixture / "build"
    config = build / "tbe/config"
    config.mkdir(parents=True)
    native = shutil.which("cmake")
    (fixture / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(OptionTransport NONE)\n"
        'include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/gen_ops_info.cmake")\n'
        f'set(ASCEND_PYTHON_EXECUTABLE "{sys.executable}")\n'
        'set(OPS_KERNEL_BINARY_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/scripts/kernel/binary_script")\n'
        f"set(option_list [=[Demo ascend950 {options}]=])\n"
        "_join_kernel_option_entries(options_str ${option_list})\n"
        'set(simplified_key_str "simplified_key")\nset(impl_mode_str "impl_mode")\nset(auto_sync_str "auto_sync")\n'
        + target.group(0)
        + "\n"
    )
    for argv in (
        [str(native), "-S", str(fixture), "-B", str(build), "-G", "Unix Makefiles"],
        [str(native), "--build", str(build), "--target", "gen_kernel_options"],
    ):
        result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
    parsed = configparser.ConfigParser(interpolation=None)
    parsed.read(config / "kernel-options-ascend950.ini")
    assert parsed["Demo"]["options"] == options
    (config / "aic-ascend950-ops-info.ini").write_text(
        "[Demo]\nopFile.value=demo\nopInterface.value=demo\n"
        "input0.name=x\ninput0.paramType=required\ninput0.dtype=float16\ninput0.format=ND\n"
        "output0.name=y\noutput0.paramType=required\noutput0.dtype=float16\noutput0.format=ND\n"
    )
    impl = build / "tbe/ascendc/demo"
    impl.mkdir(parents=True)
    (impl / "demo.cpp").write_text("// Host fixture source: no kernel compilation.\n")
    (build / "tbe/dynamic").mkdir()
    result = subprocess.run(
        ["bash", str(fixture / "scripts/util/gen_compile_option.sh"), "Demo:ascend950"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    generated = build / "tbe/dynamic/demo.py"
    assert generated.exists(), result.stdout + result.stderr
    tree = ast.parse(generated.read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "compile_op"
    ]
    assert len(calls) == 1
    decoded = json.loads(ast.literal_eval(calls[0].args[-1]))
    assert decoded["compile_options"]["ascend950"] == options.split(",")


def _pack_real_cmake_option_records(root, tmp_path, option):
    producer = (root / "cmake/gen_ops_info.cmake").read_text()
    helper = re.search(
        r"(?ms)^function\(_join_kernel_option_entries.*?^endfunction\(\)", producer
    )
    packing = re.search(r"(?m)^  _join_kernel_option_entries\(options_str.*", producer)
    assert helper is not None and packing is not None
    output = tmp_path / "packed.txt"
    script = tmp_path / "pack.cmake"
    script.write_text(
        helper.group(0)
        + "\n"
        + f'set(option_list [=[Demo ascend950 {option}]=] "Other ascend950 -O2")\n'
        + packing.group(0)
        + "\n"
        + f'file(WRITE "{output}" "${{options_str}}")\n'
    )
    result = subprocess.run(
        [str(shutil.which("cmake")), "-P", str(script)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return output.read_text()


@pytest.mark.parametrize(
    "option, expected",
    [
        (r"-DPAIR=a\;b", "-DPAIR=a;b"),
        (r"-DPAIR=a\;b\;c", "-DPAIR=a;b;c"),
        (r"-I/project/include,-DPAIR=a\;b", "-I/project/include,-DPAIR=a;b"),
    ],
)
def test_escaped_semicolons_preserve_both_cmake_records(tmp_path, option, expected):
    root = Path(
        os.environ.get("KERNEL_OPTION_SOURCE_ROOT", Path(__file__).resolve().parents[2])
    )
    packed = _pack_real_cmake_option_records(root, tmp_path, option)
    generated = tmp_path / "config"
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/kernel/binary_script/gen_ops_compile_ini.py"),
            str(generated),
            "",
            "",
            "",
            packed,
            "--escaped-entries",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    parsed = configparser.ConfigParser(interpolation=None)
    parsed.read(generated / "kernel-options-ascend950.ini")
    assert parsed["Demo"]["options"] == expected
    assert parsed["Other"]["options"] == "-O2"


@pytest.mark.parametrize(
    "field_index, key",
    enumerate(("simplified_key", "impl_mode", "auto_sync", "options")),
)
def test_legacy_cli_preserves_trailing_backslashes_and_both_records(
    tmp_path, field_index, key
):
    root = Path(
        os.environ.get("KERNEL_OPTION_SOURCE_ROOT", Path(__file__).resolve().parents[2])
    )
    script = root / "scripts/kernel/binary_script/gen_ops_compile_ini.py"
    for index, value in enumerate(("plain", "tail" + chr(92), "tail" + chr(92) * 2)):
        output = tmp_path / str(index)
        packed = ["", "", "", ""]
        packed[field_index] = "Demo ascend950 " + value + "/Other ascend950 -O2"
        result = subprocess.run(
            [sys.executable, str(script), str(output), *packed],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        parsed = configparser.ConfigParser(interpolation=None)
        parsed.read(output / "kernel-options-ascend950.ini")
        assert parsed.sections() == ["Demo", "Other"]
        assert parsed["Demo"][key] == value
        assert parsed["Other"][key] == "-O2"


@pytest.mark.parametrize(
    "field_index, key",
    enumerate(("simplified_key", "impl_mode", "auto_sync", "options")),
)
def test_explicit_escaped_cli_decodes_each_packed_argument(tmp_path, field_index, key):
    root = Path(
        os.environ.get("KERNEL_OPTION_SOURCE_ROOT", Path(__file__).resolve().parents[2])
    )
    script = root / "scripts/kernel/binary_script/gen_ops_compile_ini.py"
    packed = ["", "", "", ""]
    value = "-I/project/include,-DTAIL=left" + chr(92)
    encoded = value.replace(chr(92), chr(92) * 2).replace("/", chr(92) + "/")
    packed[field_index] = "Demo ascend950 " + encoded + "/Other ascend950 -O2"
    output = tmp_path / "config"
    result = subprocess.run(
        [sys.executable, str(script), str(output), *packed, "--escaped-entries"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    parsed = configparser.ConfigParser(interpolation=None)
    parsed.read(output / "kernel-options-ascend950.ini")
    assert parsed.sections() == ["Demo", "Other"]
    assert parsed["Demo"][key] == value
    assert parsed["Other"][key] == "-O2"


def _build_actual_make_packed_field(root, tmp_path, output_field):
    source = (root / "cmake/gen_ops_info.cmake").read_text()
    target = re.search(
        r"(?ms)^  add_custom_target\(gen_kernel_options\b.*?^  \)", source
    )
    packing = re.search(
        r"(?m)^  _join_kernel_option_entries\(" + output_field + r" \$\{(\w+)\}\)",
        source,
    )
    assert target is not None and packing is not None
    fixture = tmp_path / "source"
    fixture.mkdir()
    build = tmp_path / "build"
    (build / "tbe/config").mkdir(parents=True)
    declarations = "".join(
        "set(" + name + ' "")\n'
        for name in (
            "simplified_key_str",
            "impl_mode_str",
            "auto_sync_str",
            "options_str",
        )
    )
    declarations += (
        "set("
        + packing.group(1)
        + r" [=[Demo ascend950 -I/project/include,-DPAIR=a\;b]=]"
        ' "Other ascend950 -O2")\n' + packing.group() + "\n"
    )
    (fixture / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(PackedProtocol NONE)\n"
        + 'include("'
        + str(root / "cmake/gen_ops_info.cmake")
        + '")\n'
        + 'set(ASCEND_PYTHON_EXECUTABLE "'
        + sys.executable
        + '")\n'
        + 'set(OPS_KERNEL_BINARY_SCRIPT "'
        + str(root / "scripts/kernel/binary_script")
        + '")\n'
        + declarations
        + target.group()
        + "\n"
    )
    for args in (
        ["cmake", "-S", str(fixture), "-B", str(build), "-G", "Unix Makefiles"],
        ["cmake", "--build", str(build), "--target", "gen_kernel_options"],
    ):
        result = subprocess.run(args, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
    parsed = configparser.ConfigParser(interpolation=None)
    parsed.read(build / "tbe/config/kernel-options-ascend950.ini")
    return parsed


@pytest.mark.parametrize(
    "output_field, key",
    [
        ("simplified_key_str", "simplified_key"),
        ("impl_mode_str", "impl_mode"),
        ("auto_sync_str", "auto_sync"),
        ("options_str", "options"),
    ],
)
def test_actual_make_declares_mode_and_preserves_other_empty_arguments(
    tmp_path, output_field, key
):
    root = Path(
        os.environ.get("KERNEL_OPTION_SOURCE_ROOT", Path(__file__).resolve().parents[2])
    )
    parsed = _build_actual_make_packed_field(root, tmp_path, output_field)
    assert parsed.sections() == ["Demo", "Other"]
    assert parsed["Demo"][key] == "-I/project/include,-DPAIR=a;b"
    assert parsed["Other"][key] == "-O2"
