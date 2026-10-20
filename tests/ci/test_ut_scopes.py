# Copyright (c) 2026 dhltat.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise UT orchestration with fake build/lcov executables, without CANN."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCOPES = ROOT / ".gitcode/scripts/ut_scopes.sh"
KERNEL = ROOT / "scripts/ci/check_kernel_ut.sh"


@unittest.skipUnless(os.name == "posix", "Bash integration tests run on Linux")
class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ut scopes ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        (self.root / "build.sh").write_text(
            "#!/bin/bash\n"
            "scope=builtin\n"
            'for arg in "$@"; do [[ "$arg" == --experimental ]] && scope=experimental; done\n'
            'printf "%s\\n" "$scope" >> "$WORKSPACE/calls.txt"\n'
            'if [[ "$scope" == experimental ]]; then ret=${MOCK_EXP_RET:-0}; '
            "else ret=${MOCK_RET:-0}; fi\n"
            '[[ "$ret" -eq 0 ]] || exit "$ret"\n'
            'if [[ " $* " == *" --cov "* && "${MOCK_NO_DATA:-0}" != 1 ]]; then\n'
            '  mkdir -p "$WORKSPACE/build/tests/ut/cov_report/cpp_utest"\n'
            '  printf "TN:%s\\nSF:/source/%s.cpp\\nDA:1,1\\nend_of_record\\n" "$scope" "$scope" '
            '> "$WORKSPACE/build/tests/ut/cov_report/cpp_utest/ops.info"\n'
            "fi\nexit 0\n",
            encoding="utf-8",
        )
        lcov = self.bin / "lcov"
        lcov.write_text(
            "#!/bin/bash\n"
            '[[ "${MOCK_LCOV_RET:-0}" -eq 0 ]] || exit "$MOCK_LCOV_RET"\n'
            "inputs=()\nwhile [[ $# -gt 0 ]]; do\n"
            '  case "$1" in -a) inputs+=("$2"); shift 2;; '
            '-o) output="$2"; shift 2;; *) exit 1;; esac\ndone\n'
            'cat "${inputs[@]}" > "$output"\n',
            encoding="utf-8",
        )
        lcov.chmod(0o755)

    def run_scope(self, paths, cov=True, **environment):
        (self.root / "pr_filelist.txt").write_text(
            "\n".join(paths) + "\n", encoding="utf-8"
        )
        env = {
            **os.environ,
            "WORKSPACE": str(self.root),
            "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
            **environment,
        }
        return subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; run_native_ut ophost "${@:2}"',
                "test",
                str(SCOPES),
                *(["--cov", "--asan"] if cov else []),
            ],
            cwd=self.root,
            env=env,
            text=True,
            capture_output=True,
            timeout=20,
        )

    def calls(self):
        path = self.root / "calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def test_builtin_scope(self):
        result = self.run_scope(["index/example/op_host/tiling.cpp"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.calls(), ["builtin"])
        self.assertIn("TN:builtin", (self.root / "ut_ophost_scopes.info").read_text())

    def test_experimental_scope(self):
        result = self.run_scope(["experimental/index/example/op_host/tiling.cpp"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.calls(), ["experimental"])

    def test_mixed_scopes_merge_both_real_artifacts(self):
        result = self.run_scope(
            [
                "index/example/op_host/tiling.cpp",
                "experimental/loss/new_op/op_host/tiling.cpp",
            ]
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.calls(), ["builtin", "experimental"])
        report = (self.root / "ut_ophost_scopes.info").read_text()
        self.assertIn("TN:builtin", report)
        self.assertIn("TN:experimental", report)

    def test_native_no_target_status_is_explicitly_not_coverage(self):
        result = self.run_scope(
            ["experimental/index/example/op_host/tiling.cpp"], MOCK_EXP_RET="200"
        )
        self.assertEqual(result.returncode, 200)
        self.assertFalse((self.root / "ut_ophost_scopes.info").exists())

    def test_test_failure_is_not_soft_passed(self):
        result = self.run_scope(["index/example/op_host/tiling.cpp"], MOCK_RET="17")
        self.assertEqual(result.returncode, 17)

    def test_selected_tests_without_coverage_fail(self):
        result = self.run_scope(["index/example/op_host/tiling.cpp"], MOCK_NO_DATA="1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("no fresh coverage", result.stdout)

    def test_stale_coverage_cannot_satisfy_current_run(self):
        path = self.root / "build/tests/ut/cov_report/cpp_utest/ops.info"
        path.parent.mkdir(parents=True)
        path.write_text("stale data")
        os.utime(path, (1, 1))
        result = self.run_scope(["index/example/op_host/tiling.cpp"], MOCK_NO_DATA="1")
        self.assertEqual(result.returncode, 1)

    def test_second_scope_failure_is_not_hidden(self):
        result = self.run_scope(
            [
                "index/example/op_host/tiling.cpp",
                "experimental/index/new_op/op_host/tiling.cpp",
            ],
            MOCK_EXP_RET="19",
        )
        self.assertEqual(result.returncode, 19)
        self.assertFalse((self.root / "ut_ophost_scopes.info").exists())

    def test_failed_lcov_merge_is_not_hidden(self):
        result = self.run_scope(
            [
                "index/example/op_host/tiling.cpp",
                "experimental/index/new_op/op_host/tiling.cpp",
            ],
            MOCK_LCOV_RET="23",
        )
        self.assertEqual(result.returncode, 1)

    def test_no_applicable_files_returns_no_target_status(self):
        result = self.run_scope(["README.md"])
        self.assertEqual(result.returncode, 200)
        self.assertEqual(self.calls(), [])

    def test_non_coverage_run_does_not_claim_coverage(self):
        result = self.run_scope(
            ["index/example/op_host/tiling.cpp"], cov=False, MOCK_NO_DATA="1"
        )
        self.assertEqual(result.returncode, 0)
        self.assertFalse((self.root / "ut_ophost_scopes.info").exists())

    def test_absolute_crlf_paths_select_experimental(self):
        result = self.run_scope(
            [str(self.root / "experimental/index/example/op_host/tiling.cpp") + "\r"]
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.calls(), ["experimental"])


@unittest.skipUnless(os.name == "posix", "Bash integration tests run on Linux")
class KernelSelectionTests(unittest.TestCase):
    def test_no_affected_kernel_target_returns_200(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cmake").mkdir()
            (root / "cmake/variables.cmake").write_text(
                'set(OP_CATEGORY_LIST "index")\n'
            )
            (root / "pr_filelist.txt").write_text(
                "experimental/index/example/op_host/tiling.cpp\n"
            )
            result = subprocess.run(
                ["bash", str(KERNEL), "pr_filelist.txt"],
                cwd=root,
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(result.returncode, 200, result.stdout + result.stderr)


@unittest.skipUnless(os.name == "posix", "Bash integration tests run on Linux")
class NativeTargetTests(unittest.TestCase):
    def selected(self, targets, triggers):
        source = (ROOT / "build.sh").read_text(encoding="utf-8")
        function = (
            "ci_ut_has_targets() {"
            + source.split("ci_ut_has_targets() {", 1)[1].split("\n}", 1)[0]
            + "\n}"
        )
        # Inputs here are fixed native target identifiers, not shell commands.
        script = (
            function
            + '\nREPOSITORY_NAME=nn\nUT_TARGES=("$1")\nTRIGGER_UTS=("$2")\nci_ut_has_targets\n'
        )
        return subprocess.run(
            ["bash", "-c", script, "test", targets, triggers],
            text=True,
            capture_output=True,
            timeout=20,
        ).returncode

    def test_native_repository_prefix_is_matched(self):
        self.assertEqual(
            self.selected("nn_op_host_ut", "op_host_ut:example:example:ascend910b"), 0
        )

    def test_other_component_is_not_selected(self):
        self.assertEqual(
            self.selected("nn_op_api_ut", "op_host_ut:example:example:ascend910b"), 1
        )

    def test_empty_target_set_is_not_selected(self):
        self.assertEqual(self.selected("nn_op_host_ut", ""), 1)


if __name__ == "__main__":
    unittest.main()
