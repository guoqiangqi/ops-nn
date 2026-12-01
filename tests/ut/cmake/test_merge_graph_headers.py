# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the real CMake graph-header target and production merge CLI."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]


class MergeGraphHeadersTest(unittest.TestCase):
    def _build(self, headers):
        cmake = shutil.which("cmake")
        self.assertIsNotNone(cmake, "CMake is required; the pre-commit hook pins it")
        with tempfile.TemporaryDirectory(prefix="merge-graph-headers-") as temp:
            source = Path(temp) / "source"
            build = Path(temp) / "build"
            for relative in (
                "scripts/util/merge_proto.py",
                "common/inc/op_graph/op_nn_proto_extend.h",
            ):
                target = source / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / relative, target)
            output = build / "merged"
            output.mkdir(parents=True)
            extra = "".join(
                f'target_sources(fixture_proto_headers INTERFACE "{header.as_posix()}")\n'
                for header in headers
            )
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.20)\n"
                "project(GraphHeadersFixture NONE)\n"
                'set(GRAPH_PLUGIN_NAME "fixture")\n'
                f'set(ASCEND_PYTHON_EXECUTABLE "{Path(sys.executable).as_posix()}")\n'
                f'include("{(ROOT / "cmake/gen_ops_info.cmake").as_posix()}")\n'
                "add_library(fixture_proto_headers INTERFACE)\n"
                + extra
                + f'merge_graph_headers(TARGET merged_proto OUT_DIR "{output.as_posix()}")\n',
                encoding="utf-8",
            )
            configure = subprocess.run(
                [cmake, "-S", str(source), "-B", str(build)],
                capture_output=True,
                text=True,
                check=False,
            )
            if configure.returncode:
                return (
                    configure.returncode,
                    configure.stdout + configure.stderr,
                    None,
                    None,
                )
            result = subprocess.run(
                [cmake, "--build", str(build), "--target", "merged_proto"],
                capture_output=True,
                text=True,
                check=False,
            )
            header = output / "ops_proto_nn.h"
            cpp = output / "ops_proto_nn.cpp"
            return (
                result.returncode,
                result.stdout + result.stderr,
                header.read_text(encoding="utf-8") if header.exists() else None,
                cpp.read_text(encoding="utf-8") if cpp.exists() else None,
            )

    def test_empty_selected_headers_keep_common_prototypes(self):
        code, log, header, cpp = self._build([])
        self.assertEqual(code, 0, log)
        self.assertEqual(header, cpp)
        self.assertIn("REG_OP(ApplyAdamWithAmsgradV2)", header)
        self.assertNotIn("REG_OP(ReluGrad)", header)

    def test_selected_header_is_merged_with_common_prototypes(self):
        code, log, header, cpp = self._build(
            [ROOT / "activation/relu_grad/op_graph/relu_grad_proto.h"]
        )
        self.assertEqual(code, 0, log)
        self.assertEqual(header, cpp)
        self.assertEqual(header.count("REG_OP(ReluGrad)"), 1)
        self.assertIn("REG_OP(ApplyAdamWithAmsgradV2)", header)

    def test_missing_selected_header_still_fails(self):
        code, log, _, _ = self._build([ROOT / "missing-selected-proto.h"])
        self.assertNotEqual(code, 0, log)
        self.assertIn("missing-selected-proto.h", log)


if __name__ == "__main__":
    unittest.main()
