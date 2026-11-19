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
from changed_ops import expand_ops_with_dependencies, parse_filelist_ops


class CommonChangeSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.write(
            "cmake/variables.cmake", 'set(OP_CATEGORY_LIST "loss" "activation")\n'
        )
        self.write("loss/common/level2_base_loss.h", "// shared header\n")
        for prefix in ("loss", "experimental/loss"):
            self.write(
                f"{prefix}/mse_loss/op_host/mse_loss_def.cpp", "// op definition\n"
            )
        self.write(
            "loss/kl_div_target_loss_grad/op_host/kl_div_target_loss_grad_def.cpp",
            "// op definition\n",
        )
        for prefix in ("activation", "experimental/loss"):
            self.write(f"{prefix}/relu/op_host/relu_def.cpp", "// op definition\n")
        self.write(
            "build/tmp/ops_config.txt",
            "\n".join(
                (
                    "OP_CATEGORY;loss;OP_NAME;common;OPTYPE;common",
                    "OP_CATEGORY;loss;OP_NAME;mse_loss;OPTYPE;mse_loss",
                    "OP_CATEGORY;loss;OP_NAME;kl_div_target_loss_grad;OPTYPE;kl_div_target_loss_grad",
                    "OP_CATEGORY;activation;OP_NAME;relu;OPTYPE;relu",
                )
            )
            + "\n",
        )

    def write(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def select(self, changed):
        filelist = self.root / "changed.txt"
        filelist.write_text(changed + "\n", encoding="utf-8")
        prefixes, dirs, names = parse_filelist_ops(str(self.root), str(filelist))
        expanded, direct = expand_ops_with_dependencies(
            str(self.root), dirs, names, prefixes
        )
        return (
            {Path(p).relative_to(self.root).as_posix() for p in expanded},
            {Path(p).relative_to(self.root).as_posix() for p in direct},
        )

    def test_shared_common_change_selects_both_implementations(self):
        expanded, direct = self.select("loss/common/level2_base_loss.h")
        self.assertEqual(direct, set())
        self.assertEqual(
            expanded,
            {
                "loss/mse_loss",
                "experimental/loss/mse_loss",
                "loss/kl_div_target_loss_grad",
            },
        )

    def test_direct_operator_change_does_not_add_same_named_experiment(self):
        expanded, direct = self.select("loss/mse_loss/op_host/mse_loss_def.cpp")
        self.assertEqual(direct, {"loss/mse_loss"})
        self.assertEqual(expanded, {"loss/mse_loss"})

    def test_common_and_unrelated_direct_change_keep_prefixes_separate(self):
        expanded, direct = self.select(
            "loss/common/level2_base_loss.h\nactivation/relu/op_host/relu_def.cpp"
        )
        self.assertEqual(direct, {"activation/relu"})
        self.assertEqual(
            expanded,
            {
                "activation/relu",
                "loss/mse_loss",
                "experimental/loss/mse_loss",
                "loss/kl_div_target_loss_grad",
            },
        )

    def test_common_and_direct_same_name_keep_both_real_dependents(self):
        expanded, direct = self.select(
            "loss/common/level2_base_loss.h\nloss/mse_loss/op_host/mse_loss_def.cpp"
        )
        self.assertEqual(direct, {"loss/mse_loss"})
        self.assertEqual(
            expanded,
            {
                "loss/mse_loss",
                "experimental/loss/mse_loss",
                "loss/kl_div_target_loss_grad",
            },
        )

    def test_unrelated_file_has_no_selected_operator(self):
        expanded, direct = self.select("docs/README.md")
        self.assertEqual(expanded, set())
        self.assertEqual(direct, set())


if __name__ == "__main__":
    unittest.main()
