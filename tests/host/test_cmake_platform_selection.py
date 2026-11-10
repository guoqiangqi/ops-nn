# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Platform declarations must retain every matching tiling source set."""

import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def run(*args):
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def host_project(
    tmp_path, declaration, expected, caller="add_modules_sources", soc="ascend950"
):
    if not shutil.which("cmake") or not shutil.which("c++"):
        pytest.skip("CMake and a host C++ compiler are required")
    source = tmp_path / "fixture"
    host = source / "op_host"
    definitions = {
        "root_tiling.cpp": ("root_value", 1),
        "op_tiling/shared.cpp": ("shared_value", 4),
        "arch_a/a_tiling.cpp": ("arch_value", 10),
        "arch_b/b_tiling.cpp": ("soc_value", 100),
    }
    for relative, (symbol, value) in definitions.items():
        path = host / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"int {symbol}() {{ return {value}; }}\n")
    (host / "fixture_def.cpp").write_text("OP_ADD(FixtureOp);\n")
    selected = [definitions[name] for name in expected]
    (source / "main.cpp").write_text(
        "\n".join(f"int {symbol}();" for symbol, _ in selected)
        + "\nint main() { return "
        + " + ".join(f"{symbol}()" for symbol, _ in selected)
        + f" == {sum(value for _, value in selected)} ? 0 : 1; }}\n"
    )
    paths = ";".join((host / name).as_posix() for name in expected)
    cmake = r"""
cmake_minimum_required(VERSION 3.16)
project(platform_selection LANGUAGES CXX)
include("@ROOT@/cmake/soc_arch_variables.cmake")
include("@ROOT@/cmake/func.cmake")
set(ASCEND_COMPUTE_UNIT @SOC@)
set(ASCEND_SUB_CONFIG_PATH "${CMAKE_BINARY_DIR}/ops_config.txt")
set(OPHOST_NAME fixture)
# The caller provides initialized build targets, as in an existing host build.
add_library(opbase_util_objs INTERFACE)
add_library(fixture_opdef_aclnn_obj INTERFACE)
add_library(fixture_tiling_obj OBJECT)
@CALLER@(@DECLARATION@ OPTYPE fixture ACLNNTYPE aclnn)
get_target_property(actual fixture_tiling_obj SOURCES)
set(expected "@EXPECTED@")
list(SORT actual)
list(SORT expected)
if(NOT "${actual}" STREQUAL "${expected}")
    message(FATAL_ERROR "Tiling source sets differ: ${actual}; expected: ${expected}")
endif()
add_executable(check_sources main.cpp $<TARGET_OBJECTS:fixture_tiling_obj>)
enable_testing()
add_test(NAME both_source_sets_link COMMAND check_sources)
"""
    for name, value in {
        "ROOT": ROOT.as_posix(),
        "SOC": soc,
        "CALLER": caller,
        "DECLARATION": declaration,
        "EXPECTED": paths,
    }.items():
        cmake = cmake.replace(f"@{name}@", value)
    (source / "CMakeLists.txt").write_text(cmake)
    build = tmp_path / "build"
    run("cmake", "-S", str(source), "-B", str(build))
    run("cmake", "--build", str(build), "--parallel", "2")
    run("ctest", "--test-dir", str(build), "--output-on-failure")


def test_host_keeps_both_matching_source_sets(tmp_path):
    host_project(
        tmp_path,
        "NPU_ARCH dav_3510 TILING_DIR arch_a "
        "COMPUTE_UNIT ascend950 COMPUTE_UNIT_TILING_DIR arch_b",
        [
            "root_tiling.cpp",
            "op_tiling/shared.cpp",
            "arch_a/a_tiling.cpp",
            "arch_b/b_tiling.cpp",
        ],
    )


def test_host_wrapper_keeps_both_matching_source_sets(tmp_path):
    host_project(
        tmp_path,
        "COMPUTE_UNIT_TILING_DIR arch_b NPU_ARCH dav_3510 "
        "TILING_DIR arch_a COMPUTE_UNIT ascend950",
        [
            "root_tiling.cpp",
            "op_tiling/shared.cpp",
            "arch_a/a_tiling.cpp",
            "arch_b/b_tiling.cpp",
        ],
        caller="add_all_modules_sources",
    )


@pytest.mark.parametrize("caller", ["add_modules_sources", "add_all_modules_sources"])
@pytest.mark.parametrize(
    "declaration, extra_sources, soc",
    [
        ("NPU_ARCH dav_3510 TILING_DIR arch_a", ["arch_a/a_tiling.cpp"], "ascend950"),
        (
            "COMPUTE_UNIT ascend950 TILING_DIR arch_b",
            ["arch_b/b_tiling.cpp"],
            "ascend950",
        ),
        (
            "NPU_ARCH dav_3510 TILING_DIR arch_a "
            "COMPUTE_UNIT ascend950 COMPUTE_UNIT_TILING_DIR arch_a",
            ["arch_a/a_tiling.cpp"],
            "ascend950",
        ),
        (
            "NPU_ARCH dav_3510 TILING_DIR arch_a "
            "COMPUTE_UNIT mc62 COMPUTE_UNIT_TILING_DIR arch_b",
            ["arch_a/a_tiling.cpp"],
            "ascend950",
        ),
        (
            "NPU_ARCH dav_9201 TILING_DIR arch_a "
            "COMPUTE_UNIT ascend950 COMPUTE_UNIT_TILING_DIR arch_b",
            ["arch_b/b_tiling.cpp"],
            "ascend950",
        ),
        (
            "NPU_ARCH dav_9201 TILING_DIR arch_a "
            "COMPUTE_UNIT mc62 COMPUTE_UNIT_TILING_DIR arch_b",
            [],
            "ascend950",
        ),
        ("", [], "ascend950"),
        (
            "NPU_ARCH dav_3510 TILING_DIR arch_a "
            "COMPUTE_UNIT custom_chip COMPUTE_UNIT_TILING_DIR arch_b",
            ["arch_b/b_tiling.cpp"],
            "custom_chip",
        ),
    ],
    ids=[
        "arch-only",
        "soc-only",
        "same-directory-once",
        "only-arch-matches",
        "only-soc-matches",
        "neither-matches",
        "default-common-sources",
        "soc-without-architecture-map",
    ],
)
def test_host_platform_selection(tmp_path, caller, declaration, extra_sources, soc):
    host_project(
        tmp_path,
        declaration,
        ["root_tiling.cpp", "op_tiling/shared.cpp", *extra_sources],
        caller=caller,
        soc=soc,
    )


@pytest.mark.parametrize(
    "declaration, soc, expected_unit",
    [
        ("NPU_ARCH dav_3510", "ascend950", "ascend950"),
        ("COMPUTE_UNITS ascend950", "ascend950", "ascend950"),
        ("NPU_ARCH dav_3510 COMPUTE_UNITS mc62", "ascend950", "ascend950"),
        ("NPU_ARCH dav_9201 COMPUTE_UNITS ascend950", "ascend950", "ascend950"),
        ("NPU_ARCH dav_3510 COMPUTE_UNITS ascend950", "ascend950", "ascend950"),
        ("NPU_ARCH dav_9201 COMPUTE_UNITS mc62", "ascend950", None),
        ("NPU_ARCH dav_9201", "ascend950", None),
        ("COMPUTE_UNITS mc62", "ascend950", None),
        ("", "ascend950", "ALL"),
        ("NPU_ARCH dav_3510 COMPUTE_UNITS custom_chip", "custom_chip", "custom_chip"),
    ],
    ids=[
        "arch-only",
        "soc-only",
        "arch-match-survives-soc-miss",
        "soc-match-survives-arch-miss",
        "both-match-once",
        "neither-matches",
        "arch-miss",
        "soc-miss",
        "default-all",
        "soc-without-architecture-map",
    ],
)
def test_kernel_platform_selection(tmp_path, declaration, soc, expected_unit):
    if not shutil.which("cmake"):
        pytest.skip("CMake is required")
    source = tmp_path / "fixture"
    (source / "op_host").mkdir(parents=True)
    (source / "op_kernel").mkdir()
    (source / "op_host/fixture_def.cpp").write_text("OP_ADD(FixtureOp);\n")
    output = tmp_path / "selected.txt"
    script = tmp_path / "select.cmake"
    script.write_text(
        f"""
cmake_minimum_required(VERSION 3.16)
include("{ROOT.as_posix()}/cmake/soc_arch_variables.cmake")
include("{ROOT.as_posix()}/cmake/func.cmake")
set(CMAKE_CURRENT_SOURCE_DIR "{source.as_posix()}/op_kernel")
set(ASCEND_COMPUTE_UNIT "{soc}")
add_kernel_sources(KERNEL_SRC fixture.cpp {declaration} OPTIONS "--cce-no-dcache-flush")
file(WRITE "{output.as_posix()}" "${{kernel_src_list}}\n${{option_list}}\n")
"""
    )
    run("cmake", "-P", str(script))
    if expected_unit is None:
        assert output.read_text() == "\n\n"
    else:
        assert output.read_text() == (
            f"FixtureOp {expected_unit} fixture\n"
            f"FixtureOp {expected_unit} --cce-no-dcache-flush\n"
        )
