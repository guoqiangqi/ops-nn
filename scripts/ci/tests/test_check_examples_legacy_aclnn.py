# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_examples_ut import check_op, has_aclnn_entry


class LegacyAclnnDetectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def write(self, relative, content=""):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def test_legacy_op_api_is_detected_for_example_check(self):
        self.write("op_host/op_api/aclnn_max_pool_v3.h")
        self.write("tests/ut/test_max_pool_v3.cpp")
        self.assertTrue(has_aclnn_entry(str(self.root)))
        issue = check_op(str(self.root))
        self.assertIsNotNone(issue)
        self.assertTrue(issue.missing_examples)
        self.assertFalse(issue.missing_ut)

    def test_legacy_cmake_declaration_is_detected(self):
        for declared in ("aclnn", "aclnn_inner"):
            with self.subTest(declared=declared):
                self.write(
                    "op_host/CMakeLists.txt",
                    f"add_modules_sources(ACLNNTYPE {declared})\n",
                )
                self.assertTrue(has_aclnn_entry(str(self.root)))

    def test_current_layout_and_excluded_type(self):
        self.write("op_api/aclnn_current.h")
        self.assertTrue(has_aclnn_entry(str(self.root)))
        (self.root / "op_api/aclnn_current.h").unlink()
        self.write("CMakeLists.txt", "add_modules_sources(ACLNNTYPE aclnn)\n")
        self.assertTrue(has_aclnn_entry(str(self.root)))
        self.write("CMakeLists.txt", "add_modules_sources(ACLNNTYPE aclnn_exclude)\n")
        self.write(
            "op_host/CMakeLists.txt",
            "# add_modules_sources(ACLNNTYPE aclnn)\n"
            "add_modules_sources(ACLNNTYPE aclnn_exclude) # ACLNNTYPE aclnn_inner\n",
        )
        self.assertFalse(has_aclnn_entry(str(self.root)))


if __name__ == "__main__":
    unittest.main()
