#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "util"))
import parse_changed_files  # noqa: E402


class TestParseChangedFilesGraphInfer(unittest.TestCase):
    def match_graph_file(self, relative_path):
        matcher = parse_changed_files.OpGraphUt("default")
        with patch.dict(os.environ, {"BASE_PATH": str(REPO_ROOT)}):
            with patch.object(parse_changed_files, "OP_CATEGORY_LIST", ["activation"]):
                matched = matcher.match(str(REPO_ROOT / relative_path))
        return matched, matcher.ops

    def test_graph_infer_file_selects_graph_ut(self):
        matched, ops = self.match_graph_file(
            "activation/hardtanh_grad/op_graph/hardtanh_grad_graph_infer.cpp"
        )

        self.assertTrue(matched)
        self.assertIn("hardtanh_grad", ops)

    def test_generic_infer_file_remains_excluded(self):
        matched, ops = self.match_graph_file(
            "activation/hardtanh_grad/op_graph/hardtanh_grad_infer.cpp"
        )

        self.assertFalse(matched)
        self.assertNotIn("hardtanh_grad", ops)


if __name__ == "__main__":
    unittest.main()
