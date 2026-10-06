# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host integration regressions for the documented offline dependency downloader."""

import runpy
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("third_lib_download.py")
DEPENDENCIES = ("json", "abseil-cpp", "eigen", "gtest", "protobuf", "makeself-fetch")


class OfflineDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.project = self.root / "project"
        self.script = self.project / "scripts" / "tools" / SCRIPT.name
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.script)
        configuration = self.project / "cmake" / "third_party"
        configuration.mkdir(parents=True)
        (configuration / "fetch_cann_cmake.cmake").write_text(
            "GIT_REPOSITORY https://example.invalid/cmake.git\n", encoding="utf-8"
        )
        self.repository = self.root / "local-cmake"
        manifests = self.repository / "third_party"
        manifests.mkdir(parents=True)
        for dependency in DEPENDENCIES:
            (manifests / f"{dependency}.cmake").write_text(
                f'URL "https://example.invalid/{dependency}.tar.gz"\n', encoding="utf-8"
            )
        self.real_run = subprocess.run
        self.git("init", "-q")
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=Ethan_Zou",
            "-c",
            "user.email=tianjun.zou@foxmail.com",
            "commit",
            "-qm",
            "local manifests",
        )

    def git(self, *arguments):
        self.real_run(
            ["git", *arguments], cwd=self.repository, check=True, capture_output=True
        )

    def run_downloader(self):
        downloaded = []

        def retrieve(url, filename):
            downloaded.append(url)
            Path(filename).write_bytes(b"local dependency fixture")
            return filename, None

        def execute(arguments, **kwargs):
            if arguments[:2] == ["git", "clone"]:
                arguments = ["git", "clone", str(self.repository), arguments[3]]
            return self.real_run(arguments, **kwargs)

        with (
            patch("urllib.request.urlretrieve", side_effect=retrieve),
            patch("subprocess.run", side_effect=execute),
        ):
            runpy.run_path(str(self.script), run_name="__main__")
        self.assertCountEqual(
            downloaded,
            [f"https://example.invalid/{name}.tar.gz" for name in DEPENDENCIES],
        )
        output = self.script.parent / "cann_3rd_lib_path_download"
        self.assertTrue(
            (output / "cann-cmake" / "third_party" / "json.cmake").is_file()
        )
        for dependency in DEPENDENCIES:
            self.assertEqual(
                (output / f"{dependency}.tar.gz").read_bytes(),
                b"local dependency fixture",
            )
        return output

    def test_fresh_checkout_downloads_transitive_dependencies(self):
        self.assertFalse((self.project / "third_party").exists())
        self.run_downloader()

    def test_ignores_unrelated_preexisting_build_cache(self):
        stale = self.project / "third_party" / "cann-cmake" / "third_party"
        stale.mkdir(parents=True)
        for dependency in DEPENDENCIES:
            (stale / f"{dependency}.cmake").write_text(
                f'URL "https://example.invalid/stale-{dependency}.tar.gz"\n',
                encoding="utf-8",
            )
        output = self.run_downloader()
        self.assertFalse(any(output.glob("stale-*.tar.gz")))
        self.assertIn("stale-json", (stale / "json.cmake").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
