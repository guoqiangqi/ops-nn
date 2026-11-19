#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/util/parse_ini_to_json.py"


class ParseIniNoInputsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-opinfo-inputs-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "ops.json"
        self.inputs = [
            self.root / "main.ini",
            self.root / "inner.ini",
            self.root / "exc.ini",
        ]

    def run_generator(self):
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                *(str(p) for p in self.inputs),
                str(self.output),
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_last_input_removed_clears_existing_output(self):
        self.inputs[0].write_text(
            "[Example]\noutput0.name=out\noutput0.paramType=required\n",
            encoding="utf-8",
        )
        self.run_generator()
        self.assertIn("Example", json.loads(self.output.read_text(encoding="utf-8")))
        self.inputs[0].unlink()
        self.run_generator()
        self.assertFalse(self.output.exists())

    def test_no_inputs_or_output_is_a_successful_empty_selection(self):
        self.run_generator()
        self.assertFalse(self.output.exists())

    def test_existing_optional_input_is_still_converted(self):
        self.inputs[1].write_text(
            "[Other]\noutput0.name=out\noutput0.paramType=required\n", encoding="utf-8"
        )
        self.run_generator()
        self.assertIn("Other", json.loads(self.output.read_text(encoding="utf-8")))

    @unittest.skipUnless(
        shutil.which("cmake") and shutil.which("ninja"), "CMake and Ninja required"
    )
    def test_cmake_incremental_removal_drops_stale_output(self):
        util = self.root / "scripts/util"
        util.mkdir(parents=True)
        shutil.copyfile(SCRIPT, util / "parse_ini_to_json.py")
        source = (REPO / "cmake/gen_ops_info.cmake").read_text(encoding="utf-8")
        if os.name == "nt":
            source = source.replace(
                "COMMAND mkdir -p ${opinfo_file_path}",
                "COMMAND ${CMAKE_COMMAND} -E make_directory ${opinfo_file_path}",
            )
        (self.root / "gen_ops_info.cmake").write_text(source, encoding="utf-8")
        autogen = self.root / "autogen"
        (autogen / "inner").mkdir(parents=True)
        (autogen / "exc").mkdir()
        ini = autogen / "aic-test-ops-info.ini"
        ini.write_text(
            "[Example]\noutput0.name=out\noutput0.paramType=required\n",
            encoding="utf-8",
        )
        (self.root / "CMakeLists.txt").write_text(
            f'''cmake_minimum_required(VERSION 3.16)
project(opinfo NONE)
set(ASCEND_PYTHON_EXECUTABLE "{Path(sys.executable).as_posix()}")
include("{(self.root / "gen_ops_info.cmake").as_posix()}")
add_ops_info_target_v1(TARGET opinfo OPS_INFO_DIR "{autogen.as_posix()}" COMPUTE_UNIT test OUTPUT "${{CMAKE_BINARY_DIR}}/out/ops.json")
''',
            encoding="utf-8",
        )
        build = self.root / "build"
        for args in (
            ("cmake", "-S", str(self.root), "-B", str(build), "-G", "Ninja"),
            ("cmake", "--build", str(build), "--target", "opinfo"),
        ):
            result = subprocess.run(
                args, capture_output=True, text=True, errors="replace"
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        output = build / "out/ops.json"
        self.assertIn("Example", json.loads(output.read_text(encoding="utf-8")))
        ini.unlink()
        result = subprocess.run(
            ("cmake", "--build", str(build), "--target", "opinfo"),
            capture_output=True,
            text=True,
            errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(output.exists(), result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
