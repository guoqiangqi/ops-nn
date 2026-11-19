# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import tempfile
import unittest
from pathlib import Path

from gen_ops_soc import grouped


class TestOperatorSocAlias(unittest.TestCase):
    def test_950_alias_selects_same_registered_operators(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            host = Path(temp_dir) / "activation" / "elu" / "op_host"
            host.mkdir(parents=True)
            (host / "elu_def.cpp").write_text(
                "opbase::ArchConfigHelper::AddConfigByArch("
                "this->AICore(), Ops::Base::DAV_3510, aicoreConfig);",
                encoding="utf-8",
            )

            def selected(soc):
                return {op for group in grouped(temp_dir, soc, 10) for op in group}

            self.assertEqual(selected("950"), {"elu"})
            self.assertEqual(selected("ascend950"), {"elu"})
            self.assertEqual(selected("ascend350"), {"elu"})
            self.assertEqual(selected("ascend910b"), set())


if __name__ == "__main__":
    unittest.main()
