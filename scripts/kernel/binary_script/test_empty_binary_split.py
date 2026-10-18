# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Host CLI regressions for zero-task binary configs and unchanged nonempty splits."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parent


class EmptyBinarySplitTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="binary-split-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def run_script(self, name, *arguments):
        return subprocess.run(
            [sys.executable, str(SCRIPTS / name), *map(str, arguments)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def split(self, config, count, filename):
        source = self.directory / filename
        source.write_text(json.dumps(config), encoding="utf-8")
        result = self.run_script("gen_opc_json_with_threadnum.py", source, count)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        paths = sorted(self.directory.glob(filename + "_*"))
        self.assertEqual(len(paths), max(1, count))
        return [json.loads(path.read_text(encoding="utf-8")) for path in paths]

    def test_empty_list_creates_valid_empty_fragments(self):
        config = {
            "op_type": "Fixture",
            "op_list": [],
            "optional_input_mode": "optional",
        }
        for count in (0, 1, 3):
            with self.subTest(count=count):
                fragments = self.split(config, count, f"empty-{count}.json")
                self.assertEqual(fragments, [config] * max(1, count))

    def test_missing_list_uses_existing_empty_default(self):
        self.assertEqual(
            self.split({"op_type": "Fixture"}, 1, "missing.json"),
            [{"op_type": "Fixture", "op_list": []}],
        )

    def test_actual_merge_and_impl_mode_produce_consumable_empty_config(self):
        configs = self.directory / "fixture"
        configs.mkdir()
        (configs / "source.json").write_text(
            json.dumps({"op_type": "Fixture", "op_list": []}), encoding="utf-8"
        )
        merged = self.run_script("merge_ops_config_json.py", configs)
        self.assertEqual(merged.returncode, 0, merged.stdout + merged.stderr)
        merged_path = configs / "fixture_binary.json"
        self.assertEqual(
            json.loads(merged_path.read_text(encoding="utf-8")),
            {"op_type": "Fixture", "op_list": []},
        )
        generated = self.directory / "impl.json"
        impl = self.run_script(
            "gen_opc_json_with_impl_mode.py", merged_path, generated, "hp"
        )
        self.assertEqual(impl.returncode, 0, impl.stdout + impl.stderr)
        split = self.run_script("gen_opc_json_with_threadnum.py", generated, 0)
        self.assertEqual(split.returncode, 0, split.stdout + split.stderr)
        self.assertEqual(
            json.loads(Path(str(generated) + "_0").read_text(encoding="utf-8")),
            {"op_type": "Fixture", "op_list": []},
        )

    def test_nonempty_fragments_preserve_order_and_padding(self):
        entries = [{"bin_filename": f"Fixture_{index}"} for index in range(4)]
        for count, sizes in ((1, [4]), (3, [2, 2, 0])):
            with self.subTest(count=count):
                fragments = self.split(
                    {"op_type": "Fixture", "op_list": entries},
                    count,
                    f"nonempty-{count}.json",
                )
                self.assertEqual(
                    [len(fragment["op_list"]) for fragment in fragments], sizes
                )
                self.assertEqual(
                    [item for fragment in fragments for item in fragment["op_list"]],
                    entries,
                )
                self.assertTrue(
                    all(fragment["op_type"] == "Fixture" for fragment in fragments)
                )


if __name__ == "__main__":
    unittest.main()
