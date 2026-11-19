#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import io
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "merge_static_packages.sh"
BASH = os.environ.get("BASH", "bash")


def bash_path(path):
    if os.name == "nt":
        return subprocess.check_output(
            [BASH, "-c", 'cygpath -u "$1"', "--", str(path)], text=True
        ).strip()
    return str(path)


class TestMergeTemporaryDirectory(unittest.TestCase):
    def run_merge(self, packages, output):
        return subprocess.run(
            [BASH, bash_path(SCRIPT), bash_path(packages), bash_path(output)],
            capture_output=True,
            text=True,
        )

    def assert_existing_temp_survives(self, packages):
        keep = packages / "tmp/keep.txt"
        self.assertTrue(keep.is_file(), "pre-existing tmp directory was removed")
        self.assertEqual(keep.read_text(encoding="utf-8"), "keep")
        self.assertEqual(list(packages.glob(".merge-static.*")), [])

    def prepare(self, root):
        packages = root / "packages"
        (packages / "tmp").mkdir(parents=True)
        self.assertEqual((packages / "tmp").resolve().parent.parent, root.resolve())
        (packages / "tmp/keep.txt").write_text("keep", encoding="utf-8")
        return packages

    def test_existing_directory_survives_empty_input(self):
        with tempfile.TemporaryDirectory(prefix="nn-static-test-") as tmp:
            root = Path(tmp)
            packages = self.prepare(root)
            result = self.run_merge(packages, root / "output")
            self.assertIn("no .tar.gz files found", result.stderr + result.stdout)
            self.assert_existing_temp_survives(packages)

    def test_existing_directory_survives_invalid_package_layout(self):
        with tempfile.TemporaryDirectory(prefix="nn-static-test-") as tmp:
            root = Path(tmp)
            packages = self.prepare(root)
            with tarfile.open(packages / "invalid.tar.gz", "w:gz") as archive:
                data = b"not a static package"
                info = tarfile.TarInfo("other/file.txt")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            result = self.run_merge(packages, root / "output")
            self.assertIn("no cann-ops-nn-static-", result.stderr + result.stdout)
            self.assert_existing_temp_survives(packages)

    def test_successful_merge_preserves_existing_directory(self):
        if subprocess.run(
            [BASH, "-c", "command -v ar"], capture_output=True
        ).returncode:
            self.skipTest("ar is required to build a sample archive")
        with tempfile.TemporaryDirectory(prefix="nn-static-test-") as tmp:
            root = Path(tmp)
            packages = self.prepare(root)
            src = root / "source/cann-ops-nn-static-test_linux-x86_64"
            (src / "lib64").mkdir(parents=True)
            (src / "include").mkdir()
            obj = root / "sample.o"
            obj.write_bytes(b"sample object contents")
            archive = src / "lib64/libcann_nn_static.a"
            subprocess.run(
                [
                    BASH,
                    "-c",
                    'ar rcs "$1" "$2"',
                    "--",
                    bash_path(archive),
                    bash_path(obj),
                ],
                check=True,
            )
            (src / "include/sample.h").write_text("sample header", encoding="utf-8")
            with tarfile.open(packages / "one.tar.gz", "w:gz") as out:
                out.add(src, arcname=src.name)
            result = self.run_merge(packages, root / "output")
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            outputs = list((root / "output").glob("*.tar.gz"))
            self.assertEqual(len(outputs), 1)
            with tarfile.open(outputs[0], "r:gz") as out:
                names = out.getnames()
                self.assertTrue(
                    any(name.endswith("/lib64/libcann_nn_static.a") for name in names)
                )
                self.assertTrue(
                    any(name.endswith("/include/sample.h") for name in names)
                )
            self.assert_existing_temp_survives(packages)


if __name__ == "__main__":
    unittest.main()
