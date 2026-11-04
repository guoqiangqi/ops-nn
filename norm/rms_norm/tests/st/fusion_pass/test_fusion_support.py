# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host-only regressions for version gating and the GE device-test adapter."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import torch

import ge_rms_norm_test as adapter


class FusionSupportTest(unittest.TestCase):
    def test_non_matrix_input_fails_before_runner_or_artifact_access(self):
        for entry in (adapter.fused, adapter.baseline):
            for shape in ((), (64,), (2, 4, 16)):
                with self.subTest(entry=entry.__name__, shape=shape):
                    with (
                        mock.patch.dict(os.environ, {}, clear=True),
                        mock.patch.object(adapter.subprocess, "run") as launch,
                    ):
                        with self.assertRaisesRegex(
                            ValueError, "requires a 2-D x tensor"
                        ):
                            entry(torch.empty(shape), torch.empty(64))
                        launch.assert_not_called()

    def test_official_applied_count_does_not_require_stdout(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            report = {
                "session_and_graph_id_0_0": {"graph_fusion": {}},
                "session_and_graph_id_0_1": {
                    "graph_fusion": {
                        "RmsNormFusionPass": {"match_times": "1", "effect_times": "1"}
                    }
                },
            }
            (directory / "fusion_result.json").write_text(json.dumps(report))
            adapter._require_fusion(directory)

    def test_stdout_or_another_pass_does_not_prove_fusion(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "run.log").write_text(
                "[RmsNormFusionPass] Replacement: candidate\n"
            )
            for statistics in (
                {},
                {"AnotherPass": {"effect_times": "1"}},
                {"RmsNormFusionPass": {"match_times": "1", "effect_times": "0"}},
            ):
                with self.subTest(statistics=statistics):
                    report = {"session_and_graph_id_0_0": {"graph_fusion": statistics}}
                    (directory / "fusion_result.json").write_text(json.dumps(report))
                    with self.assertRaisesRegex(RuntimeError, "fusion did not run"):
                        adapter._require_fusion(directory)

    def test_unavailable_or_invalid_statistics_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
                adapter._require_fusion(directory)
            for content in ("invalid JSON", "[]", '{"graph": null}'):
                with self.subTest(content=content):
                    (directory / "fusion_result.json").write_text(content)
                    with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
                        adapter._require_fusion(directory)

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler unavailable")
    def test_older_compiler_needs_no_pattern_v2_headers(self):
        # This is a compile-gate probe, not a substitute for a full CANN 9.0 build.
        source = (
            Path(__file__).resolve().parents[3]
            / "op_graph/fusion_pass/rms_norm_fusion_pass.cpp"
        )
        with tempfile.TemporaryDirectory() as temporary:
            include = Path(temporary)
            (include / "version").mkdir()
            for definition in (
                "#define GE_COMPILER_VERSION_NUM 90000000U\n",
                "// version unavailable\n",
            ):
                with self.subTest(definition=definition):
                    (include / "version/ge-compiler_version.h").write_text(definition)
                    result = subprocess.run(
                        [
                            "c++",
                            "-std=c++17",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            "-fsyntax-only",
                            "-I",
                            str(include),
                            str(source),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )


if __name__ == "__main__":
    unittest.main()
