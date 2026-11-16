# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise real CMake routing without requiring CANN or compiling operator code."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("cmake"), "requires CMake")
class ComputeUnitArchRoutingTest(unittest.TestCase):
    def run_cmake(self, body, soc="ascend950", error=None):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "demo"
            directory.mkdir()
            script = directory / "test.cmake"
            script.write_text(
                'cmake_minimum_required(VERSION 3.16)\n'
                f'include("{ROOT}/cmake/soc_arch_variables.cmake")\n'
                f'include("{ROOT}/cmake/func.cmake")\n'
                f'set(CMAKE_CURRENT_SOURCE_DIR "{directory}")\n'
                f'set(ASCEND_SUB_CONFIG_PATH "{directory}/sub_config")\n'
                f'set(ASCEND_COMPUTE_UNIT {soc})\n'
                f'set(kernel_src_demo_{soc} Demo)\n'
                'set(OP_NAME demo)\nset(ENABLE_BINARY TRUE)\n'
                # Empty operator fixture; isolate only unrelated build registration.
                'function(add_opbase_modules)\nendfunction()\n'
                'function(add_tf_plugin_sources)\nendfunction()\n'
                'function(add_onnx_plugin_sources)\nendfunction()\n'
                'function(add_tiling_sources source dirs disabled)\n'
                ' set(routed_tiling "${dirs}" CACHE INTERNAL "")\nendfunction()\n'
                'function(add_all_ut_sources)\n'
                ' cmake_parse_arguments(UT "" "OP_NAME" "UT_TILING_DIR" ${ARGN})\n'
                ' set(routed_ut "${UT_UT_TILING_DIR}" CACHE INTERNAL "")\nendfunction()\n'
                + body,
                encoding="utf8",
            )
            result = subprocess.run(
                ["cmake", "-P", str(script)], capture_output=True, text=True
            )
            output = result.stdout + result.stderr
            if error:
                self.assertNotEqual(result.returncode, 0, output)
                self.assertIn(error, " ".join(output.split()))
            else:
                self.assertEqual(result.returncode, 0, output)
            return output

    def test_mixed_arch_and_soc_kernel_selection(self):
        for soc in ("ascend950", "ascend350", "ascend960dt", "ascend960pr"):
            with self.subTest(soc=soc):
                self.run_cmake(
                    'add_kernel_sources(KERNEL_SRC arch35/demo.cpp '
                    'COMPUTE_UNITS dav_3510 dav_9201 ascend960pr '
                    'AUTO_SYNC false OPTIONS --cce-no-dcache-flush)\n'
                    f'if(NOT kernel_src_list STREQUAL "Demo {soc} arch35/demo")\n'
                    ' message(FATAL_ERROR "wrong kernel: ${kernel_src_list}")\nendif()\n'
                    f'if(NOT option_list STREQUAL "Demo {soc} --cce-no-dcache-flush")\n'
                    ' message(FATAL_ERROR "lost compile options")\nendif()\n', soc
                )

    def test_soc_declaration_does_not_select_sibling_soc(self):
        self.run_cmake(
            'add_kernel_sources(COMPUTE_UNITS ascend950 dav_9201)\n'
            'if(kernel_src_list)\n message(FATAL_ERROR "selected sibling soc")\nendif()\n',
            "ascend350",
        )

    def test_legacy_arch_argument(self):
        self.run_cmake(
            'add_kernel_sources(NPU_ARCH dav_3510 AUTO_SYNC false)\n'
            'if(NOT kernel_src_list STREQUAL "Demo ascend350 demo")\n'
            ' message(FATAL_ERROR "legacy argument ignored")\nendif()\n', "ascend350"
        )

    def test_conflicting_soc_and_arch_declarations(self):
        for calls in (
            'add_kernel_sources(COMPUTE_UNITS ascend950 dav_3510)\n',
            'add_kernel_sources(KERNEL_SRC first.cpp COMPUTE_UNITS ascend950)\n'
            'add_kernel_sources(KERNEL_SRC second.cpp COMPUTE_UNITS dav_3510)\n',
        ):
            with self.subTest(calls=calls):
                self.run_cmake(calls, error="declaration conflict")

    def test_duplicate_source_including_unrestricted_segment(self):
        for first in ("", "COMPUTE_UNITS dav_3510"):
            with self.subTest(first=first):
                self.run_cmake(
                    f'add_kernel_sources(KERNEL_SRC demo.cpp {first})\n'
                    'add_kernel_sources(KERNEL_SRC demo.cpp COMPUTE_UNITS dav_3510)\n',
                    error="registered duplicated",
                )

    def test_distinct_sources_for_one_soc(self):
        self.run_cmake(
            'add_kernel_sources(KERNEL_SRC first.cpp COMPUTE_UNITS dav_3510)\n'
            'add_kernel_sources(KERNEL_SRC second.cpp COMPUTE_UNITS dav_3510)\n'
            'list(LENGTH kernel_src_list count)\n'
            'if(NOT count EQUAL 2)\n message(FATAL_ERROR "lost source")\nendif()\n'
        )

    def test_tiling_and_ut_match_arch_and_deduplicate_directories(self):
        for keyword, units in (
            ("COMPUTE_UNIT", "ascend950 ascend350 dav_9201 dav_9201"),
            ("NPU_ARCH", "dav_3510 dav_3510 dav_9201 dav_9201"),
        ):
            for soc, expected in (("ascend350", "arch35"), ("ascend960dt", "arch35;shared")):
                with self.subTest(keyword=keyword, soc=soc):
                    self.run_cmake(
                        f'add_all_modules_sources(ACLNNTYPE aclnn_exclude {keyword} {units} '
                        'TILING_DIR arch35 arch35 arch35 shared)\n'
                        f'if(NOT routed_tiling STREQUAL "{expected}" '
                        f'OR NOT routed_ut STREQUAL "{expected}")\n'
                        ' message(FATAL_ERROR "host/UT routing mismatch: '
                        '${routed_tiling} / ${routed_ut}")\nendif()\n', soc
                    )

    def test_tiling_pairs_must_have_equal_lengths(self):
        self.run_cmake(
            'add_modules_sources(COMPUTE_UNIT dav_3510 dav_9201 TILING_DIR arch35)\n',
            error="not equal",
        )

    def test_legacy_and_new_arguments_are_mutually_exclusive(self):
        for call in (
            'add_kernel_sources(COMPUTE_UNITS ascend950 NPU_ARCH dav_3510)',
            'add_modules_sources(COMPUTE_UNIT ascend950 NPU_ARCH dav_3510)',
            'add_all_modules_sources(COMPUTE_UNIT ascend950 NPU_ARCH dav_3510)',
        ):
            with self.subTest(call=call):
                self.run_cmake(call, error="mutually exclusive")


if __name__ == "__main__":
    unittest.main()
