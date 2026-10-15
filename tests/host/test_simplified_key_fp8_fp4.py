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

    def test_mixed_layout_batches_are_valid_and_idempotent(self):
        layouts = ("compact", "pretty", "crlf", "tabs", "escaped_keys")
        for layout in layouts:
            for reverse in (False, True):
                with (
                    self.subTest(layout=layout, reverse=reverse),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    paths = [Path(tmp) / "a.json", Path(tmp) / "z.json"]
                    raw = self.write_input(paths[0], "float8_e5m2")
                    data = json.loads(raw)
                    if layout == "compact":
                        text = json.dumps(data, separators=(",", ":"))
                    elif layout == "crlf":
                        text = json.dumps(data, indent=4).replace("\n", "\r\n")
                    elif layout == "tabs":
                        text = json.dumps(data, indent="\t")
                    elif layout == "escaped_keys":
                        text = (
                            json.dumps(data)
                            .replace('"supportInfo"', '"support\\u0049nfo"')
                            .replace('"staticKey"', '"static\\u004bey"')
                        )
                    else:
                        text = json.dumps(data, indent=2)
                    raws = [raw, text.encode("utf-8")]
                    if reverse:
                        raws.reverse()
                    for path, payload in zip(paths, raws):
                        path.write_bytes(payload)
                    result = self.run_cli(tmp)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    for path, payload in zip(paths, raws):
                        expected = json.loads(payload)
                        expected["supportInfo"]["simplifiedKey"] = (
                            "Demo/d=0,p=0,o=0/35,2/"
                        )
                        self.assertEqual(json.loads(path.read_bytes()), expected)
                    written = [path.read_bytes() for path in paths]
                    second = self.run_cli(tmp)
                    self.assertEqual(second.returncode, 0, second.stderr)
                    self.assertEqual([path.read_bytes() for path in paths], written)

    def test_json_tokens_and_escaped_generated_keys_are_preserved(self):
        from decimal import Decimal

        for layout in ("compact", "pretty", "escaped_keys"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "metadata.json"
                data = {
                    "decoy": {"staticKey": "not the support object"},
                    "note": 'a string containing "staticKey": and braces {}',
                    "binFileName": '德莫"\\_0',
                    "supportInfo": {
                        "inputs": [{"dtype": "float32", "format": "ND"}],
                        "staticKey": "existing",
                    },
                    "precise": "NUMBER_TOKEN",
                    "huge": "HUGE_TOKEN",
                }
                raw = json.dumps(
                    data, indent=2 if layout == "pretty" else None, ensure_ascii=False
                )
                raw = raw.replace(
                    '"NUMBER_TOKEN"', "1.2345678901234567890123456789"
                ).replace('"HUGE_TOKEN"', "1e400")
                if layout == "escaped_keys":
                    raw = raw.replace('"supportInfo"', '"support\\u0049nfo"').replace(
                        '"staticKey"', '"static\\u004bey"'
                    )
                path.write_bytes(raw.encode("utf-8"))
                expected = json.loads(raw, parse_float=Decimal)
                expected["supportInfo"]["simplifiedKey"] = '德莫"\\/d=0,p=0,o=0/0,2/'
                result = self.run_cli(tmp)
                self.assertEqual(result.returncode, 0, result.stderr)
                written = path.read_text(encoding="utf-8")
                self.assertEqual(json.loads(written, parse_float=Decimal), expected)
                self.assertIn("1.2345678901234567890123456789", written)
                self.assertIn("1e400", written)

    def test_invalid_later_output_encoding_preserves_every_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.json"
            later = Path(tmp) / "z.json"
            self.write_input(first)
            self.write_input(later)
            data = json.loads(later.read_bytes())
            data["binFileName"] = "\ud800_0"
            later.write_bytes(json.dumps(data, indent=2).encode("utf-8"))
            before = [path.read_bytes() for path in (first, later)]
            result = self.run_cli(tmp)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual([path.read_bytes() for path in (first, later)], before)
            self.assertIn(str(later), result.stderr)

    def test_missing_anchor_and_existing_key_keep_original_bytes(self):
        for support in (
            {"inputs": []},
            {"staticKey": "old", "simplifiedKey": "original"},
        ):
            with self.subTest(support=support), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "metadata.json"
                raw = json.dumps(
                    {"binFileName": "Demo_0", "supportInfo": support}
                ).encode()
                path.write_bytes(raw)
                result = self.run_cli(tmp)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(path.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
