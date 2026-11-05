# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate only missing ES builders from repository IR using the selected SDK."""

from pathlib import Path
import re
import sys


def prepare(sdk, output):
    repo = Path(__file__).resolve().parents[5]
    source = (
        repo / "norm/rms_norm/tests/common/rms_norm_fusion_graph_builder.h"
    ).read_text()
    source += (
        repo / "norm/rms_norm/op_graph/fusion_pass/rms_norm_fusion_pass.cpp"
    ).read_text()
    existing = {path.name for path in (sdk / "include/es").glob("*/*.h")}
    used = sorted(set(re.findall(r"ge::es::([A-Za-z0-9]+)\(", source)))
    missing = [name for name in used if "es_" + name + ".h" not in existing]
    declarations = (repo / "common/stub/op_graph/math_proto_stub.cpp").read_text()
    declarations += (repo / "norm/rms_norm/op_graph/rms_norm_proto.h").read_text()
    chunks = []
    for name in missing:
        start = declarations.index("REG_OP(" + name + ")")
        end_marker = ".OP_END_FACTORY_REG(" + name + ")"
        end = declarations.index(end_marker, start) + len(end_marker)
        chunks.append(declarations[start:end] + ";")
    # Only IR signatures are supplied here; inference/checking/runtime still come from the real SDK.
    output.mkdir(parents=True, exist_ok=True)
    files = {
        "missing_proto.cpp": '#include "graph/operator_reg.h"\nnamespace ge {\n'
        + "\n".join(chunks)
        + "\n}\n",
        "missing.cmake": "set(RMSNORM_MISSING_ES " + " ".join(missing) + ")\n",
    }
    if not (sdk / "include/es/es_nn/es_nn_ops.h").exists():
        files["es_nn_ops.h"] = '#pragma once\n#include "es_rmsnorm_test_ops.h"\n'
    for name, content in files.items():
        path = output / name
        if not path.exists() or path.read_text() != content:
            path.write_text(content)
    print("Missing ES builders:", ", ".join(missing) or "none")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
