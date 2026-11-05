# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for real graph evidence and plugin-isolated baselines."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from google.protobuf import text_format
from onnx import ModelProto
import torch
import ge_rms_norm_test as adapter
from fusion_evidence import check_plugin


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

    @staticmethod
    def write_graph(directory, count):
        model = ModelProto()
        for i in range(count):
            model.graph.node.add(name="norm" + str(i), op_type="ge:RmsNorm")
        (directory / "graph_RunCustomPass_AfterInferShape.pbtxt").write_text(
            text_format.MessageToString(model)
        )

    def test_real_graph_proves_fusion_without_context_statistics(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.write_graph(directory, 1)
            adapter._require_fusion(directory)

    def test_stdout_or_statistics_do_not_replace_actual_graph(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "run.log").write_text("RmsNormFusionPass applied")
            (directory / "fusion_result.json").write_text('{"effect_times": 1}')
            with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
                adapter._require_fusion(directory)
            for count in (0, 2):
                self.write_graph(directory, count)
                with self.assertRaisesRegex(RuntimeError, "did not run exactly once"):
                    adapter._require_fusion(directory)

    def test_missing_malformed_or_ambiguous_dump_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for filename, content in (
                ("graph", "invalid"),
                ("graph", ""),
                ("second", ""),
            ):
                path = directory / (filename + "_RunCustomPass_AfterInferShape.pbtxt")
                path.write_text(content)
                with self.assertRaises(RuntimeError):
                    adapter._require_fusion(directory)

    def test_plugin_mapping_requires_exact_binary_and_clean_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            library = directory / "librms_norm_fusion.so"
            library.write_bytes(b"test")
            (directory / "plugin.json").write_text('{"enabled": false}')
            (directory / "plugin.maps").write_text("")
            check_plugin(directory, library, False)
            line = "1000-2000 r-xp 0000 00:00 1 " + str(library) + "\n"
            (directory / "plugin.maps").write_text(line)
            with self.assertRaisesRegex(ValueError, "baseline unexpectedly"):
                check_plugin(directory, library, False)
            (directory / "plugin.json").write_text('{"enabled": true}')
            check_plugin(directory, library, True)
            (directory / "plugin.maps").write_text("")
            with self.assertRaisesRegex(ValueError, "wrong or missing"):
                check_plugin(directory, library, True)
            (directory / "plugin.maps").write_text(
                line.replace(str(directory), "/wrong")
            )
            with self.assertRaisesRegex(ValueError, "wrong or missing"):
                check_plugin(directory, library, True)


if __name__ == "__main__":
    unittest.main()
