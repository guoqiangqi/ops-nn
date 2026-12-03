# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare real CPack outputs while exercising the repository install script."""

from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest


INSTALLER = Path(__file__).resolve().parents[2] / "cmake/cpack_install.cmake"


class TestCPackInstall(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def package(self, mode, fail=False):
        source = self.root / mode
        source.mkdir()
        build = source / "build"
        (source / "excluded.txt").write_text("excluded component\n")
        (source / "produce.cmake").write_text(
            'file(APPEND "${OUTPUT}/trace.txt" "built\\n")\n'
            'file(WRITE "${OUTPUT}/payload.txt" "generated payload\\n")\n'
        )
        command = (
            'COMMAND "${CMAKE_COMMAND}" -E false'
            if fail
            else 'COMMAND "${CMAKE_COMMAND}" -DOUTPUT=${CMAKE_BINARY_DIR} '
            '-P "${CMAKE_SOURCE_DIR}/produce.cmake"'
        )
        optimized = (
            'set(CPACK_INSTALL_CMAKE_PROJECTS "")\n'
            f'set(CPACK_INSTALL_SCRIPTS "{INSTALLER.as_posix()}")\n'
            if mode != "original"
            else ""
        )
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(package_fixture LANGUAGES NONE)\n"
            f"add_custom_target(producer ALL {command})\n"
            'install(FILES "${CMAKE_BINARY_DIR}/payload.txt" DESTINATION share '
            "COMPONENT selected PERMISSIONS OWNER_READ OWNER_WRITE GROUP_READ WORLD_READ)\n"
            'install(FILES "${CMAKE_SOURCE_DIR}/excluded.txt" DESTINATION share COMPONENT excluded)\n'
            "set(CPACK_GENERATOR TGZ)\n"
            "set(CPACK_PACKAGE_NAME fixture)\n"
            "set(CPACK_PACKAGE_VERSION 1.0.0)\n"
            "set(CPACK_COMPONENTS_ALL selected)\n"
            "set(CPACK_ARCHIVE_COMPONENT_INSTALL ON)\n"
            "set(CPACK_INCLUDE_TOPLEVEL_DIRECTORY OFF)\n"
            'set(CPACK_CMAKE_BINARY_DIR "${CMAKE_BINARY_DIR}")\n'
            + optimized
            + "include(CPack)\n"
        )
        configured = subprocess.run(
            ["cmake", "-S", str(source), "-B", str(build), "-G", "Unix Makefiles"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            configured.returncode, 0, configured.stdout + configured.stderr
        )
        result = subprocess.run(
            ["cmake", "--build", str(build), "--target", "package", "--parallel", "2"],
            capture_output=True,
            text=True,
        )
        return build, result

    def test_components_and_contents_match_with_one_build(self):
        packages = []
        for mode, expected_builds in [("original", 2), ("optimized", 1)]:
            build, result = self.package(mode)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                (build / "trace.txt").read_text().splitlines(),
                ["built"] * expected_builds,
            )
            archives = list(build.glob("*.tar.gz"))
            self.assertEqual(len(archives), 1)
            with tarfile.open(archives[0]) as archive:
                files = {
                    item.name: (item.mode, archive.extractfile(item).read())
                    for item in archive.getmembers()
                    if item.isfile()
                }
            self.assertFalse(any("excluded.txt" in name for name in files))
            self.assertTrue(any(name.endswith("share/payload.txt") for name in files))
            packages.append(files)
        self.assertEqual(packages[0], packages[1])

    def test_failed_producer_stops_before_packaging(self):
        build, result = self.package("failed", fail=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Run CPack packaging tool", result.stdout)
        self.assertEqual(list(build.glob("*.tar.gz")), [])


if __name__ == "__main__":
    unittest.main()
