#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "ops_run_repackage.sh"
BASH = os.environ.get("BASH", "bash")


def bash_path(path):
    if os.name == "nt":
        return subprocess.check_output(
            [BASH, "-c", 'cygpath -u "$1"', "--", str(path)], text=True
        ).strip()
    return str(path)


class TestRepackagePaths(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-repackage-paths-")
        self.addCleanup(self.temp.cleanup)
        self.temp_root = Path(self.temp.name)

    def run_case(self, workspace_name, host_name, group_names=("group_0",)):
        root = self.temp_root / workspace_name
        work, packages, fakebin = root / "project", root / "packages", root / "fakebin"
        work.mkdir(parents=True)
        packages.mkdir()
        fakebin.mkdir()
        makeself = root / "open_source/makeself"
        makeself.mkdir(parents=True)
        (makeself / "placeholder").write_text("data", encoding="utf-8")
        shutil.copyfile(SCRIPT, work / "repackage.sh")
        host = packages / host_name
        host.write_text(
            """#!/bin/bash
for arg in "$@"; do
  if [[ "$arg" == --extract=* ]]; then
    dir="${arg#*=}"
    mkdir -p "$dir/share/info/ops_nn/script"
    printf x > "$dir/share/info/ops_nn/script/filelist.csv"
  fi
done
""",
            encoding="utf-8",
        )
        host.chmod(0o755)
        for group_name in group_names:
            group = packages / group_name
            group.mkdir()
            kernel = group / "cann-test-custom_operator_group0.run"
            kernel.write_text(
                """#!/bin/bash
for arg in "$@"; do
  if [[ "$arg" == --extract=* ]]; then
    dir="${arg#*=}/packages/vendors/custom_demo_nn/op_impl/ai_core/tbe/kernel"
    mkdir -p "$dir/ascend950" "$dir/config/ascend950"
    printf '{}' > "$dir/config/ascend950/binary_info_config.json"
  fi
done
""",
                encoding="utf-8",
            )
            kernel.chmod(0o755)
        (fakebin / "rsync").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        (fakebin / "python3").write_text(
            """#!/bin/bash
if [[ "$1" == */merge_binary_info_config.py ]]; then
  shift
  [[ "$1" == --input-files ]] || exit 2
  shift
  while [[ $# -gt 0 && "$1" != --output-file ]]; do
    [[ -f "$1" ]] || exit 3
    shift
  done
  [[ "$1" == --output-file && -n "$2" ]] || exit 4
  printf '{}' > "$2"
  exit 0
fi
echo package > package-called
mkdir -p build/_CPack_Packages/makeself_staging
printf run > build/_CPack_Packages/makeself_staging/cann-test.run
""",
            encoding="utf-8",
        )
        (fakebin / "rsync").chmod(0o755)
        (fakebin / "python3").chmod(0o755)
        env = os.environ.copy()
        env["PARALLEL_EXTRACT_NUM"] = "1"
        command = 'export PATH="$1/fakebin:$PATH"; shift; exec bash repackage.sh "$@"'
        args = [
            BASH,
            "-c",
            command,
            "--",
            bash_path(root),
            "--top_dir=" + bash_path(root),
            "--pkg_path=project",
            "--run_pkg_save_path=packages",
            "--pkg_name=testpkg",
            "--soc=ascend950",
        ]
        result = subprocess.run(
            args, cwd=work, env=env, text=True, capture_output=True, timeout=20
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((work / "package-called").exists())
        self.assertTrue(
            (root / "vendor/hisi/build/delivery/ascend950/cann-test.run").is_file()
        )

    def test_workspace_with_spaces(self):
        self.run_case("workspace with spaces", "cann-ops-nn-host.run")

    def test_host_package_name_with_spaces(self):
        self.run_case("workspace", "cann-ops-nn host.run")

    def test_plain_paths(self):
        self.run_case("workspace", "cann-ops-nn-host.run")

    def test_kernel_package_directories_with_spaces(self):
        self.run_case(
            "workspace", "cann-ops-nn-host.run", ("first group", "second group")
        )


if __name__ == "__main__":
    unittest.main()
