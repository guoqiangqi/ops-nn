# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fail closed on ATK summary and actual instrumented kernel coverage."""

import re
import sys
from pathlib import Path

scope, arch, root = sys.argv[1], sys.argv[2], Path(sys.argv[3])
log = (root / "task.log").read_text(errors="replace")
ansi = re.compile(r"\x1b\[[0-9;]*m")
log = ansi.sub("", log)
count = 200 if scope == "accuracy" else 5
assert f"Total Task: {count}, success {count}, failed 0" in log, (
    "ATK case counts failed or incomplete"
)
field = {
    "accuracy": "acc_pass_result",
    "determinism": "is_acc_dc_pass",
    "memory": "is_memory_check_pass",
}[scope]
assert field + ":Pass" in log and field + ":Failed" not in log, field + " did not pass"
if scope == "memory":
    text = (root / "memcheck.log").read_text(errors="replace")
    assert "ERROR" not in text, "sanitizer reported an error"
    keys = set(
        map(
            int,
            re.findall(
                r"Sanitizer finished on kernel UnionSparseGen_\w+_(\d+)\. No error detected",
                text,
            ),
        )
    )
    expected = {0, 8, 108, 1, 2} if arch == "a2" else {0, 1, 2, 16, 32}
    assert expected <= keys, (expected, keys)
print("VERIFIED", scope, arch, count)
