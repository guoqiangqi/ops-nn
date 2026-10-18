# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Host regressions for CLI failures consumed by the actual CMake merge target."""

import configparser
import signal
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


try:
    import resource
except ImportError:
    resource = None


SCRIPT = Path(__file__).with_name("merge_ini_files.py")
ROOT = SCRIPT.parents[3]


class MergeIniFilesTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="merge-ini-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.source = self.directory / "source.ini"
        self.source.write_text("[First]\nKeepCase=原始值\n", encoding="utf-8")

    def run_merge(self, sources, output, *, file_limit=None):
        options = {}
        if file_limit is not None:

            def limit_output_size():
                signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
                resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))

            options["preexec_fn"] = limit_output_size
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                *map(str, sources),
                "--output-file",
                str(output),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
            **options,
        )

    def test_output_open_failures_return_nonzero(self):
        for output in (self.directory / "missing" / "output.ini", self.directory):
            with self.subTest(output=output):
                result = self.run_merge([self.source], output)
                self.assertIn("[ERROR] merge ini files failed:", result.stdout)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("success merged", result.stdout)

    def test_success_preserves_first_section_and_optional_inputs(self):
        second = self.directory / "second.ini"
        second.write_text(
            "[First]\nKeepCase=ignored\n[Second]\nAnotherKey=2\n", encoding="utf-8"
        )
        output = self.directory / "output.ini"
        result = self.run_merge(
            [self.source, self.directory / "optional.ini", second], output
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("not exist, skip", result.stdout)
        self.assertIn("has existed, skip", result.stdout)
        self.assertIn("success merged", result.stdout)
        merged = configparser.RawConfigParser()
        merged.optionxform = str
        merged.read(output, encoding="utf-8")
        self.assertEqual(merged.sections(), ["First", "Second"])
        self.assertEqual(dict(merged.items("First")), {"KeepCase": "原始值"})
        self.assertEqual(dict(merged.items("Second")), {"AnotherKey": "2"})

    @unittest.skipUnless(
        shutil.which("cmake") and shutil.which("make"), "Host CMake and make required"
    )
    def test_actual_cmake_merge_target_propagates_write_failure(self):
        source_dir = self.directory / "project"
        source_dir.mkdir()
        inputs = source_dir / "inputs"
        inputs.mkdir()
        (inputs / "aic-fixture-ops-info.ini").write_text(
            self.source.read_text(encoding="utf-8"), encoding="utf-8"
        )
        (source_dir / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(MergeIniHost LANGUAGES NONE)\n"
            f'include("{(ROOT / "cmake/gen_ops_info.cmake").as_posix()}")\n'
            f'set(ASCEND_PYTHON_EXECUTABLE "{Path(sys.executable).as_posix()}")\n'
            f'set(OPS_KERNEL_BINARY_SCRIPT "{SCRIPT.parent.as_posix()}")\n'
            'set(ASCEND_KERNEL_CONF_DST "${CMAKE_BINARY_DIR}/missing/config")\n'
            'merge_ini_files(TARGET merge_fixture OPS_INFO_DIR "${CMAKE_SOURCE_DIR}/inputs" COMPUTE_UNIT fixture)\n',
            encoding="utf-8",
        )
        build = self.directory / "build"
        configured = subprocess.run(
            ["cmake", "-S", str(source_dir), "-B", str(build), "-G", "Unix Makefiles"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            configured.returncode, 0, configured.stdout + configured.stderr
        )
        output = build / "missing/config/aic-fixture-ops-info.ini"
        self.assertFalse(output.exists())
        built = subprocess.run(
            ["cmake", "--build", str(build), "--target", "merge_fixture"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertIn("[ERROR] merge ini files failed:", built.stdout)
        self.assertNotEqual(built.returncode, 0, built.stdout + built.stderr)
        self.assertFalse(output.exists())

    def test_invalid_or_unreadable_inputs_fail_without_replacing_output(self):
        for name, data in (
            ("duplicate.ini", b"[Bad]\nkey=one\n[Bad]\nkey=two\n"),
            ("no-section.ini", b"key=one\n"),
            ("invalid-utf8.ini", b"[Bad]\nkey=\xff\n"),
            ("input-directory", None),
        ):
            with self.subTest(name=name):
                invalid = self.directory / name
                if data is None:
                    invalid.mkdir()
                else:
                    invalid.write_bytes(data)
                output = self.directory / "existing.ini"
                output.write_bytes(b"[Existing]\nKeep=valid\n")
                result = self.run_merge([self.source, invalid], output)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("read ini file", result.stdout)
                self.assertNotIn("success merged", result.stdout)
                self.assertEqual(output.read_bytes(), b"[Existing]\nKeep=valid\n")

    @unittest.skipUnless(
        resource is not None and hasattr(signal, "SIGXFSZ"),
        "Host per-process file-size limits required",
    )
    def test_partial_write_failure_leaves_no_output(self):
        self.source.write_text("[Large]\nValue=" + "x" * 8192 + "\n", encoding="utf-8")
        output = self.directory / "partial.ini"
        result = self.run_merge([self.source], output, file_limit=512)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("merge ini files failed", result.stdout)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.directory.glob(".merge-ini-*")))

    @unittest.skipUnless(
        resource is not None and hasattr(signal, "SIGXFSZ"),
        "Host per-process file-size limits required",
    )
    def test_partial_write_failure_preserves_valid_previous_output(self):
        self.source.write_text("[Large]\nValue=" + "x" * 8192 + "\n", encoding="utf-8")
        output = self.directory / "existing.ini"
        output.write_bytes(b"[Existing]\nKeep=valid\n")
        result = self.run_merge([self.source], output, file_limit=512)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(output.read_bytes(), b"[Existing]\nKeep=valid\n")
        self.assertFalse(list(self.directory.glob(".merge-ini-*")))


if __name__ == "__main__":
    unittest.main()
