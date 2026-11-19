#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class TestIncludeDiscovery(unittest.TestCase):
    def run_discovery(self, root, header):
        script = Path(__file__).parents[1] / "compile_ascend950_pkg.sh"
        functions = script.read_text(encoding="utf-8").split(
            "\nset -euo pipefail\n", 1
        )[0]
        command = (
            functions
            + '\nset -euo pipefail\nrecursive_find_includes "$1" "$PWD/activation"\nprintf \'%s\\n\' "${ALL_INCLUDE_FILES[@]}"\n'
        )
        proc = subprocess.run(
            [os.environ.get("BASH", "bash"), "-s", "--", header],
            input=command,
            text=True,
            cwd=root,
            capture_output=True,
            check=True,
        )
        return {line for line in proc.stdout.splitlines() if line}

    def check_chain(self, root):
        header = root / "activation/op_alpha/include/a.h"
        source = root / "activation/op_alpha/op_kernel/arch35/a.cpp"
        header.parent.mkdir(parents=True)
        source.parent.mkdir(parents=True)
        header.write_text('#include "shared.h"\n', encoding="utf-8")
        source.write_text('#include "shared.h"\n#include "a.h"\n', encoding="utf-8")
        self.assertEqual(
            self.run_discovery(root, "shared.h"),
            {
                "activation/op_alpha/include/a.h",
                "activation/op_alpha/op_kernel/arch35/a.cpp",
            },
        )

    def test_working_directory_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="nn build ") as tmp:
            self.check_chain(Path(tmp))

    def test_working_directory_without_spaces(self):
        with tempfile.TemporaryDirectory(prefix="nn-build-") as tmp:
            self.check_chain(Path(tmp))

    def test_no_matching_include(self):
        with tempfile.TemporaryDirectory(prefix="nn build ") as tmp:
            root = Path(tmp)
            (root / "activation").mkdir()
            self.assertEqual(self.run_discovery(root, "absent.h"), set())


if __name__ == "__main__":
    unittest.main()
