# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host-only checks for nested output paths in the kernel options generator."""

import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/kernel/binary_script/gen_ops_compile_ini.py"


def test_missing_parent_directories_are_created(tmp_path):
    output_dir = tmp_path / "build" / "tbe" / "config"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(output_dir),
            "Demo ascend950 0",
            "Demo ascend950 high_performance",
            "",
            "",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (output_dir / "kernel-options-ascend950.ini").read_text(
        encoding="utf-8"
    ) == "[Demo]\nsimplified_key=0\nimpl_mode=high_performance\n\n"
