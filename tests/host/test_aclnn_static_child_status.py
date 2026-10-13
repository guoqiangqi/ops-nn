# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run real successful/failing child processes, without patching Popen."""

import sys

import pytest

import importlib.util
from pathlib import Path


def load_helper(filename):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "build_helper", root / "scripts/util" / filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_child_failure_is_not_silently_accepted():
    helper = load_helper("modify_gen_aclnn_static.py")
    with pytest.raises(SystemExit) as error:
        helper.shell_exec([sys.executable, "-c", "raise SystemExit(7)"])
    assert error.value.code == 7


def test_successful_child_still_completes(tmp_path):
    helper = load_helper("modify_gen_aclnn_static.py")
    output = tmp_path / "rewritten.txt"
    helper.shell_exec(
        [
            sys.executable,
            "-c",
            "from pathlib import Path;import sys;Path(sys.argv[1]).write_text('done')",
            str(output),
        ]
    )
    assert output.read_text() == "done"
