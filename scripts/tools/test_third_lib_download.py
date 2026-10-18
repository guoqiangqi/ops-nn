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

from contextlib import ExitStack, redirect_stdout
import io
import os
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
        self.expected_downloads = [
            f"https://example.invalid/{name}.tar.gz" for name in DEPENDENCIES
        ]
        self.repositories = {"https://example.invalid/cmake.git": self.repository}
        self.real_run = subprocess.run
        self.git_env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("GIT_")
        }
        self.git_env.update(
            GIT_AUTHOR_NAME="cann-ci",
            GIT_AUTHOR_EMAIL="ci@example.invalid",
            GIT_COMMITTER_NAME="cann-ci",
            GIT_COMMITTER_EMAIL="ci@example.invalid",
        )
        self.git("init", "-q")
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=cann-ci",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "local manifests",
        )

    def git(self, *arguments):
        self.real_run(
            ["git", *arguments],
            cwd=self.repository,
            env=self.git_env,
            check=True,
            capture_output=True,
        )

    def run_downloader(self):
        downloaded = []

        def retrieve(url, filename):
            downloaded.append(url)
            Path(filename).write_bytes(b"local dependency fixture")
            return filename, None

        def execute(arguments, **kwargs):
            if arguments[0] == "git":
                kwargs["env"] = self.git_env
            if arguments[:2] == ["git", "clone"]:
                arguments = [
                    "git",
                    "clone",
                    str(self.repositories[arguments[2]]),
                    arguments[3],
                ]
            return self.real_run(arguments, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(
                patch("urllib.request.urlretrieve", side_effect=retrieve)
            )
            stack.enter_context(patch("subprocess.run", side_effect=execute))
            runpy.run_path(str(self.script), run_name="__main__")
        self.assertCountEqual(
            downloaded,
            self.expected_downloads,
        )
        output = self.script.parent / "cann_3rd_lib_path_download"
        self.assertTrue((output / "cann-cmake" / "third_party").is_dir())
        for url in self.expected_downloads:
            self.assertEqual(
                (output / url.rsplit("/", 1)[-1]).read_bytes(),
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

    def test_discovers_added_and_renamed_manifests(self):
        manifests = self.repository / "third_party"
        (manifests / "json.cmake").rename(manifests / "renamed-json.cmake")
        (manifests / "new-library.cmake").write_text(
            'URL "https://example.invalid/new-library.tar.gz"\n', encoding="utf-8"
        )
        self.expected_downloads.append("https://example.invalid/new-library.tar.gz")
        self.git("add", "-A")
        self.git(
            "-c",
            "user.name=cann-ci",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "changed manifests",
        )
        self.run_downloader()

    def test_downloads_transitive_git_repository(self):
        dependency = self.root / "transitive-repository"
        dependency.mkdir()
        (dependency / "dependency.txt").write_text(
            "real git dependency", encoding="utf-8"
        )
        for args in (
            ["init", "-q"],
            ["add", "."],
            [
                "-c",
                "user.name=cann-ci",
                "-c",
                "user.email=ci@example.invalid",
                "commit",
                "-qm",
                "dependency",
            ],
        ):
            self.real_run(
                ["git", *args],
                cwd=dependency,
                env=self.git_env,
                check=True,
                capture_output=True,
            )
        self.repositories["https://example.invalid/transitive.git"] = dependency
        (self.repository / "third_party" / "transitive.cmake").write_text(
            "GIT_REPOSITORY https://example.invalid/transitive.git\n", encoding="utf-8"
        )
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=cann-ci",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "git manifest",
        )
        output = self.run_downloader()
        self.assertEqual(
            (output / "transitive" / "dependency.txt").read_text(encoding="utf-8"),
            "real git dependency",
        )

    def test_missing_transitive_directory_uses_failure_summary(self):
        shutil.rmtree(self.repository / "third_party")
        self.git("add", "-A")
        self.git(
            "-c",
            "user.name=cann-ci",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "missing manifests",
        )
        captured = io.StringIO()
        with redirect_stdout(captured):
            with self.assertRaises(SystemExit) as raised:
                self.run_downloader()
        self.assertEqual(raised.exception.code, 1)
        self.assertIn(
            "Failed to read cann-cmake dependency manifests:", captured.getvalue()
        )
        self.assertIn("Third-party library download failed", captured.getvalue())


if __name__ == "__main__":
    unittest.main()
