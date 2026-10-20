# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise build.sh cleanup/reuse with a fake compiler; no CANN required.

Run: python -m unittest discover -s tests/host -p test_build_incremental.py
Set BUILD_TEST_BASH to a Bash executable when it is not available on PATH.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


SOURCE = (Path(__file__).resolve().parents[2] / "build.sh").read_text(encoding="utf-8")


def function(name):
    match = re.search(r"^" + name + r"\(\) \{\n.*?^\}", SOURCE, re.M | re.S)
    if not match:
        raise AssertionError("Missing function: " + name)
    return match.group(0)


class IncrementalBuildTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ops_nn_build_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bash = os.environ.get("BUILD_TEST_BASH") or shutil.which("bash")
        if not self.bash:
            self.skipTest("Bash is required")

    def run_shell(self, body, success=True):
        functions = "\n".join(function(name) for name in [
            "clean_build_binary", "prepare_build_artifacts", "complete_incremental_build", "main",
        ])
        prelude = r'''set -e
set -o pipefail
BASE_PATH="$PWD/source"
BUILD_PATH="$PWD/build"
mkdir -p "$BASE_PATH" "$BUILD_PATH"
CMAKE_ARGS='-DASCEND_OP_NAME=batch_mat_mul_v3 -DVENDOR_NAME=caseA'
ENABLE_INCREMENTAL=TRUE
ENABLE_CCACHE=FALSE
ENABLE_STATIC=FALSE
ENABLE_RUN_EXAMPLE=FALSE
ENABLE_BINARY=TRUE
ENABLE_PACKAGE=TRUE
ENABLE_JIT=FALSE
ENABLE_TEST=FALSE
checkopts() { :; }
assemble_cmake_args() { :; }
cmake_init() { :; }
cmake() { :; }
parse_op_dependencies() { :; }
build_torch_extension_whl() { :; }
build_pkg() { :; }
build_binary() {
  echo compile >> "$PWD/compiler_calls"
  if [[ "${FAIL_BUILD:-FALSE}" == TRUE ]]; then
    return 9
  fi
  mkdir -p "$BUILD_PATH/binary"
  echo compiled > "$BUILD_PATH/binary/output.o"
}
build_example() {
  test -f "$BUILD_PATH/binary/keep"
  test -f "$BUILD_PATH/autogen/keep"
  test -f "$BUILD_PATH/.incremental_config.sha256"
  echo example
}
'''
        script = self.root / "run.sh"
        script.write_text(prelude + functions + "\n" + body, encoding="utf-8", newline="\n")
        result = subprocess.run([self.bash, "run.sh"], cwd=self.root, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
        return result

    def test_first_build_cleans_untrusted_outputs(self):
        self.run_shell(r'''mkdir -p "$BUILD_PATH/binary"
echo old > "$BUILD_PATH/binary/old"
prepare_build_artifacts
test ! -e "$BUILD_PATH/binary/old"
test ! -e "$INCREMENTAL_STATE"
complete_incremental_build
test -s "$INCREMENTAL_STATE"
''')

    def test_matching_build_preserves_binary_but_refreshes_generated_inputs(self):
        self.run_shell(r'''prepare_build_artifacts
complete_incremental_build
mkdir -p "$BUILD_PATH/binary" "$BUILD_PATH/autogen" "$BUILD_PATH/tbe/ascendc" "$BUILD_PATH/tbe/config"
touch "$BUILD_PATH/binary/keep" "$BUILD_PATH/autogen/stale" "$BUILD_PATH/tbe/ascendc/deleted.h" "$BUILD_PATH/tbe/config/stale"
prepare_build_artifacts
test -f "$BUILD_PATH/binary/keep"
test ! -e "$BUILD_PATH/autogen/stale"
test ! -e "$BUILD_PATH/tbe/ascendc/deleted.h"
test ! -e "$BUILD_PATH/tbe/config/stale"
test ! -e "$INCREMENTAL_STATE"
''')

    def test_changed_flags_or_environment_clean_binary(self):
        for change in ["CMAKE_ARGS+=' -DBISHENG_FLAGS=oom'", "export CPATH=/changed/includes"]:
            with self.subTest(change=change):
                self.run_shell("prepare_build_artifacts\ncomplete_incremental_build\n"
                               'mkdir -p "$BUILD_PATH/binary"\ntouch "$BUILD_PATH/binary/old"\n' +
                               change + '\nprepare_build_artifacts\ntest ! -e "$BUILD_PATH/binary/old"\n')

    def test_changed_variant_config_cleans_binary(self):
        self.run_shell(r'''mkdir -p "$BASE_PATH/matmul/test/op_host/config"
echo variant1 > "$BASE_PATH/matmul/test/op_host/config/test.json"
prepare_build_artifacts
complete_incremental_build
mkdir -p "$BUILD_PATH/binary"
touch "$BUILD_PATH/binary/old"
echo variant2 > "$BASE_PATH/matmul/test/op_host/config/test.json"
prepare_build_artifacts
test ! -e "$BUILD_PATH/binary/old"
''')

    def test_default_build_still_cleans_binary(self):
        self.run_shell(r'''prepare_build_artifacts
complete_incremental_build
mkdir -p "$BUILD_PATH/binary"
touch "$BUILD_PATH/binary/old"
ENABLE_INCREMENTAL=FALSE
prepare_build_artifacts
test ! -e "$BUILD_PATH/binary/old"
test ! -e "$INCREMENTAL_STATE"
''')

    def test_main_never_skips_compiler_on_source_changes(self):
        self.run_shell(r'''main
mkdir -p "$BASE_PATH/matmul/test/op_kernel"
echo changed > "$BASE_PATH/matmul/test/op_kernel/test.h"
main
test "$(wc -l < compiler_calls)" -eq 2
test -f "$BUILD_PATH/.incremental_config.sha256"
''')

    def test_failed_build_invalidates_reuse(self):
        self.run_shell("main\n")
        self.run_shell("FAIL_BUILD=TRUE\nmain\n", success=False)
        self.assertFalse((self.root / "build/.incremental_config.sha256").exists())
        self.run_shell(r'''touch "$BUILD_PATH/binary/partial"
prepare_build_artifacts
test ! -e "$BUILD_PATH/binary/partial"
''')

    def test_example_preserves_build_outputs_and_state(self):
        self.run_shell(r'''mkdir -p "$BUILD_PATH/binary" "$BUILD_PATH/autogen"
touch "$BUILD_PATH/binary/keep" "$BUILD_PATH/autogen/keep" "$BUILD_PATH/.incremental_config.sha256"
ENABLE_RUN_EXAMPLE=TRUE
main
''')

    def test_rejects_unsupported_modes(self):
        for mode in ["ENABLE_TEST=TRUE", "ENABLE_STATIC=TRUE", "ENABLE_JIT=TRUE", "ENABLE_BINARY=FALSE"]:
            with self.subTest(mode=mode):
                self.run_shell(function("check_param") + "\nprint_error() { echo \"$*\"; }\n" +
                               mode + "\ncheck_param\n", success=False)


if __name__ == "__main__":
    unittest.main()
