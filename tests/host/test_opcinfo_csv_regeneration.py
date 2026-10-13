# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A regenerated operator CSV must contain only the new JSON input."""

import csv
import json
import subprocess
import sys
import stat
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "new_ops", [{}, {"Short": {"dynamicShapeSupport": {"flag": "true"}}}]
)
def test_regeneration_truncates_old_csv(tmp_path, new_ops):
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts/kernel/binary_script/gen_opcinfo_from_opinfo.py"
    )
    source = tmp_path / "ops.json"
    output = tmp_path / "operators.csv"
    old = {
        "VeryLongOperatorName" + str(i): {"dynamicShapeSupport": {"flag": "true"}}
        for i in range(8)
    }
    for data in [old, new_ops]:
        source.write_text(json.dumps(data))
        completed = subprocess.run(
            [sys.executable, str(script), str(source), str(output)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert output.read_text().splitlines()[0] == "op_type,file_name,file_func"
    assert [row["op_type"] for row in rows] == list(new_ops)
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert "VeryLongOperatorName" not in output.read_text()
