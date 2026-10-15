# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Protocol and batch preflight regressions for the real simplified-key utility."""

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(
    os.environ.get("SIMPLIFIED_KEY_SOURCE_ROOT", Path(__file__).resolve().parents[2])
)
SCRIPT = ROOT / "scripts/util/insert_simplified_keys.py"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HELPER = load_module(SCRIPT, "simplified_key_helper")


class SimplifiedKeyProtocolTest(unittest.TestCase):
    def run_cli(self, directory):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "-p", str(directory)],
            capture_output=True,
            text=True,
            timeout=15,
        )

    def write_input(self, path, dtype="float32", format_name="ND"):
        data = {
            "binFileName": "Demo_0",
            "supportInfo": {
                "inputs": [{"dtype": dtype, "format": format_name}],
                "staticKey": "existing",
            },
        }
        raw = json.dumps(data, indent=2).encode()
        path.write_bytes(raw)
        return raw

    def test_all_repository_dtype_constants_and_aliases(self):
        header = (ROOT / "common/inc/op_host/op_const_def_nn.h").read_text()
        constants = re.findall(
            r"DT_(\w+)\s*=\s*static_cast<ge::DataType>\((\d+)\)", header
        )
        self.assertGreaterEqual(len(constants), 43)
        for name, code in constants:
            dtype = name.lower()
            with self.subTest(dtype=dtype):
                self.assertEqual(
                    HELPER.get_parameters({"dtype": dtype, "format": "ND"}),
                    (code, "2"),
                )
        for dtype, code in (("float32", 0), ("float64", 11), ("bfloat16", 27)):
            with self.subTest(alias=dtype):
                self.assertEqual(HELPER.get_parameters({"dtype": dtype})[0], str(code))

    def test_parser_formats_and_confirmed_c0_protocol_values(self):
        parser = load_module(ROOT / "scripts/util/parse_ini_to_json.py", "ini_parser")
        self.assertFalse(set(parser.FORMAT_LIST) - set(HELPER.FORMAT_DICT))
        # Values verified against graph/types.h; C0 widths are not sequential.
        for width, code in ((2, 52), (4, 53), (8, 54), (16, 50), (32, 51)):
            with self.subTest(width=width):
                name = f"FRACTAL_NZ_C0_{width}"
                self.assertEqual(
                    HELPER.get_parameters({"dtype": "float32", "format": name}),
                    ("0", str(code)),
                )

    def test_real_cli_writes_new_dtype_and_format_vectors(self):
        vectors = (
            ("hifloat4_scale", "ND", "43,2"),
            ("float", "ND", "0,2"),
            ("dual_sub_int8", "ND", "14,2"),
            ("dual_sub_uint8", "ND", "15,2"),
            ("string_ref", "ND", "24,2"),
            ("float6_e3m2", "ND", "38,2"),
            ("float6_e2m3", "ND", "39,2"),
            ("float8_e5m2", "FRACTAL_NZ_C0_2", "35,52"),
            ("float4_e2m1", "FRACTAL_NZ_C0_16", "40,50"),
            ("complex32", "ND", "33,2"),
        )
        for dtype, format_name, expected in vectors:
            with (
                self.subTest(dtype=dtype, format=format_name),
                tempfile.TemporaryDirectory() as tmp,
            ):
                path = Path(tmp) / "metadata.json"
                self.write_input(path, dtype, format_name)
                result = self.run_cli(tmp)
                self.assertEqual(result.returncode, 0, result.stderr)
                written = json.loads(path.read_text())
                self.assertEqual(
                    written["supportInfo"]["simplifiedKey"],
                    f"Demo/d=0,p=0,o=0/{expected}/",
                )

    def test_unknown_dtype_or_format_has_file_context_and_preserves_input(self):
        for dtype, format_name, field in (
            ("unregistered_dtype", "ND", "dtype"),
            ("float32", "UNREGISTERED_FORMAT", "format"),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "invalid-metadata.json"
                raw = self.write_input(path, dtype, format_name)
                result = self.run_cli(tmp)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"Unsupported {field}", result.stderr)
                self.assertIn(str(path), result.stderr)
                self.assertEqual(path.read_bytes(), raw)

    def test_invalid_later_file_does_not_partially_update_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a-valid.json"
            later = Path(tmp) / "z-invalid.json"
            originals = (
                self.write_input(first),
                self.write_input(later, format_name="UNREGISTERED_FORMAT"),
            )
            result = self.run_cli(tmp)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(str(later), result.stderr)
            for path, raw in zip((first, later), originals):
                self.assertEqual(path.read_bytes(), raw)

    def test_optional_defaults_and_dynamic_inputs_remain_compatible(self):
        self.assertEqual(HELPER.get_parameters(None), ("0", "0"))
        self.assertEqual(HELPER.get_parameters({}), ("0", "0"))
        self.assertEqual(
            HELPER.get_all_input_parameters(
                {"inputs": [[{"dtype": "float16", "format": "ND"}], {}]}
            ),
            "1,2/0,0",
        )
        with tempfile.TemporaryDirectory() as tmp:
            skipped = Path(tmp) / "skipped.json"
            skipped.write_text('{"other": true}\n')
            raw = skipped.read_bytes()
            result = self.run_cli(tmp)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(skipped.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
