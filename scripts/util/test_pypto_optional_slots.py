# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regression for the generated PyPTO wrapper's optional-pointer ABI."""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest


SCRIPTS = Path(__file__).resolve().parent


class PyptoOptionalSlotsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="pypto-optional-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        config = self.directory / "aic-ascend950-ops-info.ini"
        config.write_text(
            "[Fixture]\n"
            "input0.name=scores\ninput0.dtype=float32\ninput0.format=ND\ninput0.paramType=required\n"
            "input1.name=labels\ninput1.dtype=int64\ninput1.format=ND\ninput1.paramType=required\n"
            "input2.name=weights\ninput2.dtype=float32\ninput2.format=ND\ninput2.paramType=optional\n"
            "output0.name=loss\noutput0.dtype=float32\noutput0.format=ND\noutput0.paramType=required\n"
            "output1.name=aux\noutput1.dtype=float32\noutput1.format=ND\noutput1.paramType=optional\n"
            "dynamicShapeSupport.flag=true\nopFile.value=fixture\nopInterface.value=fixture\n",
            encoding="utf-8",
        )
        generated = subprocess.run(
            [sys.executable, str(SCRIPTS / "ascendc_impl_build.py"), "", "", "", "",
             str(self.directory), str(self.directory), "--opsinfo-dir", str(self.directory),
             "--pypto-ops", "fixture"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(generated.returncode, 0, generated.stdout + generated.stderr)
        wrapper = self.directory / "dynamic" / "fixture.py"
        tree = ast.parse(wrapper.read_text(encoding="utf-8"))
        entry_functions = {"_pypto_preserve_optional_slots", "_build_args", "fixture",
                           "get_shortsoc_compile_option"}
        functions = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in entry_functions]
        for node in functions:
            node.decorator_list = []
        self.context = SimpleNamespace(get_build_res=lambda key: str(self.json_path))
        self.namespace = {
            "os": os, "json": json, "shutil": shutil, "PYF_PATH": str(wrapper.parent),
            "OpInfo": SimpleNamespace, "get_current_build_config": lambda key: 0,
            "get_dtype_fmt_options": lambda inputs, outputs: [],
            "get_soc_spec": lambda key: "Ascend950",
            "get_kernel_source": lambda *args: str(wrapper),
            "_PyptoOpContext": SimpleNamespace(get_context=lambda: self.context),
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(wrapper), "exec"), self.namespace)

    @property
    def json_path(self):
        return self.directory / "fixture.json"

    def test_missing_optional_pointers_keep_their_launch_positions(self):
        for weights, auxiliary in ((None, "aux"), ("weights", None)):
            with self.subTest(weights=weights, auxiliary=auxiliary):
                def compile_leaf(src, main, op_info, *args):
                    self.json_path.write_text(json.dumps({
                        "kernelName": op_info.kernel_name,
                        "parameters": [None] * 6,
                        "optionalOutputMode": "no_placeholder",
                    }), encoding="utf-8")
                self.namespace["pypto_compile_op"] = compile_leaf
                self.namespace["fixture"]("scores", "labels", weights, "loss", auxiliary)
                metadata = json.loads(self.json_path.read_text(encoding="utf-8"))
                inputs = ["scores", "labels", weights]
                outputs = ["loss", auxiliary]
                if metadata.get("optionalInputMode") != "gen_placeholder":
                    inputs = [value for value in inputs if value is not None]
                if metadata.get("optionalOutputMode") != "gen_placeholder":
                    outputs = [value for value in outputs if value is not None]
                self.assertEqual(inputs + outputs + ["workspace", "tiling"],
                                 ["scores", "labels", weights, "loss", auxiliary, "workspace", "tiling"])
                self.assertEqual(metadata["kernelName"], "fixture")
                self.assertEqual(metadata["parameters"], [None] * 6)

    def test_compile_without_a_json_result_does_not_create_one(self):
        self.context.get_build_res = lambda key: None
        self.namespace["pypto_compile_op"] = lambda *args: None
        self.namespace["fixture"]("scores", "labels", None, "loss", "aux")
        self.assertFalse(self.json_path.exists())


if __name__ == "__main__":
    unittest.main()
