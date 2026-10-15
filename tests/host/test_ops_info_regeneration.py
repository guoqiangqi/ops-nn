# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise incremental ops-info generation through its actual CLI."""

import json
from pathlib import Path
import stat
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/util/parse_ini_to_json.py"


def op_section(name):
    return (
        f"[{name}]\n"
        "input0.name=x\ninput0.paramType=required\n"
        "input0.dtype=float32\ninput0.format=ND\n"
        "output0.name=y\noutput0.paramType=required\n"
        "output0.dtype=float32\noutput0.format=ND\n"
    )


def generate(source, output):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(source), str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("new_name", ["SmallOp", "算子"])
def test_shorter_regeneration_removes_old_json_tail(tmp_path, new_name):
    source = tmp_path / "ops.ini"
    output = tmp_path / "ops.json"
    source.write_text(
        "\n".join(op_section(f"PreviousLongOperator{i}") for i in range(8)),
        encoding="utf-8",
    )
    generate(source, output)
    assert len(json.loads(output.read_text(encoding="utf-8"))) == 8
    old_size = output.stat().st_size

    source.write_text(op_section(new_name), encoding="utf-8")
    generate(source, output)

    document = json.loads(output.read_text(encoding="utf-8"))
    assert list(document) == [new_name]
    assert output.stat().st_size < old_size
    assert stat.S_IMODE(output.stat().st_mode) == 0o640


def test_first_generation_is_valid_and_keeps_output_permissions(tmp_path):
    source = tmp_path / "ops.ini"
    output = tmp_path / "ops.json"
    source.write_text(op_section("FirstOp"), encoding="utf-8")
    generate(source, output)
    assert list(json.loads(output.read_text(encoding="utf-8"))) == ["FirstOp"]
    assert stat.S_IMODE(output.stat().st_mode) == 0o640
