# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Invalid change lists must not turn the kernel UT job into a successful no-op."""

from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci/check_kernel_ut.sh"


def invoke(root, *arguments):
    (root / "cmake").mkdir(exist_ok=True)
    (root / "cmake/variables.cmake").write_text(
        'set(OP_CATEGORY_LIST "activation")\n', encoding="utf-8"
    )
    return subprocess.run(
        ["bash", str(SCRIPT), *map(str, arguments)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("kind", ["missing", "directory", "missing_default"])
def test_unreadable_change_list_fails(tmp_path, kind):
    path = tmp_path / "changed.txt"
    if kind == "directory":
        path.mkdir()
    result = invoke(tmp_path, *([] if kind == "missing_default" else [path]))
    assert result.returncode != 0, result.stdout + result.stderr
    assert "pr_filelist" in result.stderr or str(path) in result.stderr


@pytest.mark.parametrize("contents", ["", "docs/zh/install/compile.md\n"])
def test_valid_list_without_kernel_changes_succeeds(tmp_path, contents):
    path = tmp_path / "changed.txt"
    path.write_text(contents, encoding="utf-8")
    result = invoke(tmp_path, path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[EXECUTE_COMMAND]" not in result.stdout
