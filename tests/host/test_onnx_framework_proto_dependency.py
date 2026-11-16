# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the real ONNX plugin and framework UT build graph without CANN."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[2]


def run(*command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def prepare_project(source, plugin_first):
    source.mkdir()
    proto_dir = source / "sdk/include/proto"
    proto_dir.mkdir(parents=True)
    (proto_dir / "ge_onnx.proto").write_text('syntax = "proto3";\n', encoding="utf-8")
    runtime = source / "runtime"
    runtime.mkdir()
    (runtime / "protobuf_runtime.h").write_text(
        "#define PROTOBUF_RUNTIME_MARKER 42\n", encoding="utf-8"
    )
    protoc = source / "protoc"
    protoc.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "import sys\n"
        "output = Path(next(arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--cpp_out=')))\n"
        "output.mkdir(parents=True, exist_ok=True)\n"
        "(output / 'ge_onnx.pb.h').write_text('#include <protobuf_runtime.h>\\n')\n"
        "(output / 'ge_onnx.pb.cc').write_text('// generated\\n')\n"
        "with (output / 'generation_count').open('a') as count:\n"
        "    count.write('generated\\n')\n",
        encoding="utf-8",
    )
    protoc.chmod(0o755)
    (source / "probe.cpp").write_text(
        '#include "onnx/proto/ge_onnx.pb.h"\n'
        'static_assert(PROTOBUF_RUNTIME_MARKER == 42, "protobuf headers required");\n',
        encoding="utf-8",
    )
    producer = source / "producer"
    producer.mkdir()
    (producer / "CMakeLists.txt").write_text(
        "add_onnx_plugin_modules()\n"
        'target_sources(fixture_plugin_obj PRIVATE "${PROJECT_SOURCE_DIR}/probe.cpp")\n',
        encoding="utf-8",
    )
    consumer = source / "consumer"
    consumer.mkdir()
    (consumer / "CMakeLists.txt").write_text(
        "add_framework_ut_modules(fixture_framework)\n"
        'target_sources(fixture_framework_cases_obj PRIVATE "${PROJECT_SOURCE_DIR}/probe.cpp")\n',
        encoding="utf-8",
    )
    order = ("producer", "consumer") if plugin_first else ("consumer", "producer")
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(onnx_framework_dependency LANGUAGES CXX)\n"
        "set(ENABLE_TEST TRUE)\n"
        "set(ONNX_PLUGIN_NAME fixture_plugin)\n"
        'set(ASCEND_DIR "${PROJECT_SOURCE_DIR}/sdk")\n'
        'set(ONNX_PLUGIN_INCLUDE "${CMAKE_BINARY_DIR}/proto")\n'
        'set(Protobuf_PROTOC_EXECUTABLE "${PROJECT_SOURCE_DIR}/protoc")\n'
        "add_executable(host_protoc IMPORTED GLOBAL)\n"
        'set_target_properties(host_protoc PROPERTIES IMPORTED_LOCATION "${Protobuf_PROTOC_EXECUTABLE}")\n'
        "add_custom_target(json)\n"
        "add_library(GTest::gtest INTERFACE IMPORTED GLOBAL)\n"
        "foreach(dependency IN ITEMS opbase_ut_common intf_llt_pub_asan_cxx17 dlog_headers metadef graph ascend_protobuf_static ascend_protobuf)\n"
        "  add_library(${dependency} INTERFACE)\n"
        "endforeach()\n"
        'target_include_directories(ascend_protobuf INTERFACE "${PROJECT_SOURCE_DIR}/runtime")\n'
        "target_link_libraries(ascend_protobuf_static INTERFACE ascend_protobuf)\n"
        f'include("{REPO.as_posix()}/cmake/func.cmake")\n'
        f'include("{REPO.as_posix()}/cmake/ut.cmake")\n'
        + "".join(f"add_subdirectory({directory})\n" for directory in order),
        encoding="utf-8",
    )


@pytest.mark.parametrize("plugin_first", [True, False])
@pytest.mark.parametrize("generator", ["Unix Makefiles", "Ninja"])
def test_framework_target_generates_onnx_header(tmp_path, plugin_first, generator):
    if not shutil.which("cmake") or not shutil.which("c++"):
        pytest.skip("CMake and a C++ compiler are required")
    if generator == "Ninja" and not shutil.which("ninja"):
        pytest.skip("Ninja is not installed")
    source = tmp_path / "source"
    prepare_project(source, plugin_first)
    build = tmp_path / "build"
    run("cmake", "-S", str(source), "-B", str(build), "-G", generator)
    run(
        "cmake",
        "--build",
        str(build),
        "--target",
        "fixture_framework_cases_obj",
        "--parallel",
        "8",
    )
    output = build / "proto/onnx/proto"
    count = output / "generation_count"
    assert count.read_text(encoding="utf-8").splitlines() == ["generated"]

    # Building the other consumer must reuse the same generation rule.
    run(
        "cmake",
        "--build",
        str(build),
        "--target",
        "fixture_plugin_obj",
        "--parallel",
        "8",
    )
    assert count.read_text(encoding="utf-8").splitlines() == ["generated"]

    # Preserve the cache and object files, but remove both generated outputs.
    (output / "ge_onnx.pb.h").unlink()
    (output / "ge_onnx.pb.cc").unlink()
    run(
        "cmake",
        "--build",
        str(build),
        "--target",
        "fixture_framework_cases_obj",
        "--parallel",
        "8",
    )
    assert (output / "ge_onnx.pb.h").is_file()
    assert count.read_text(encoding="utf-8").splitlines() == ["generated", "generated"]
