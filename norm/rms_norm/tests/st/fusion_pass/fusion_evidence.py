# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify real plugin mappings and GE stage dumps without context counters."""

import json
from pathlib import Path
from google.protobuf import text_format
from onnx import ModelProto


def check_plugin(directory, library, enabled):
    mode = json.loads((directory / "plugin.json").read_text())
    if type(mode.get("enabled")) is not bool or mode["enabled"] != bool(enabled):
        raise ValueError("plugin mode mismatch")
    expected = library.resolve(strict=True)
    mappings = []
    for line in (directory / "plugin.maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and "librms_norm_fusion.so" in fields[5]:
            mappings.append(Path(fields[5]))
    if enabled:
        if not mappings or any(path.resolve() != expected for path in mappings):
            raise ValueError("wrong or missing loaded plugin")
    elif mappings:
        raise ValueError("baseline unexpectedly loaded the fusion plugin")


def count_stage_norms(directory):
    paths = list(directory.glob("*RunCustomPass_AfterInferShape.pbtxt"))
    if len(paths) != 1:
        raise ValueError("missing or ambiguous fusion stage dump")
    model = ModelProto()
    text_format.Parse(paths[0].read_text(), model)
    # At this stage the fixture is a single graph; nested compiled subgraphs
    # are checked separately by the complete matrix auditor.
    return sum(node.op_type == "ge:RmsNorm" for node in model.graph.node)
