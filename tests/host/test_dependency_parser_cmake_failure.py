# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


class DependencyParserCMakeFailureTest(unittest.TestCase):
    def test_cmake_failure_stops_dependency_parser(self):
        root = Path(__file__).resolve().parents[2]
        parser_path = root / "scripts/util/dependency_parser.py"
        spec = importlib.util.spec_from_file_location("dependency_parser", parser_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as directory:
            build_path = Path(directory)
            config_path = build_path / "tmp" / "ops_config.txt"
            config_path.parent.mkdir()
            config_path.write_text("", encoding="utf-8")

            def run_cmake(*args, **kwargs):
                self.assertTrue(kwargs["check"])
                raise subprocess.CalledProcessError(1, args[0])

            with patch.object(
                sys,
                "argv",
                ["dependency_parser.py", "--ops", "add_example", "-p", directory],
            ):
                with patch.object(module.subprocess, "run", side_effect=run_cmake):
                    with self.assertRaises(subprocess.CalledProcessError):
                        module.main()


if __name__ == "__main__":
    unittest.main()
