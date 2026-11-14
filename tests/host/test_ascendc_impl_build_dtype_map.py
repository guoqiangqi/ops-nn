# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generated apt.py must keep every supported dtype reachable in DTYPE_MAP.

FR-23 regression guard: scripts/util/ascendc_impl_build.py renders the per-operator
adaptation file (xxx_apt.py) from the IMPL_HEAD template. A dtype string accepted by
the CANN dtype table (e.g. "float64", an alias spelling of "double") must resolve in
the rendered DTYPE_MAP, otherwise DTYPE_MAP.get(x_dtype) returns None and the [1]
subscript raises an uncontrolled TypeError.
"""

import ast
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_builder(monkeypatch):
    path = REPO / "scripts" / "util" / "ascendc_impl_build.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("ascendc_impl_build", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_impl_head(module):
    # _write_head 的等价渲染：5 个占位（former_year, curr_year, import_header,
    # input_ori_name, output_ori_name）——不触发文件写入，只取渲染文本
    return module.IMPL_HEAD.format(2025, 2026, "", "x,axes", "y")


def extract_dtype_map(rendered):
    tree = ast.parse(rendered)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "DTYPE_MAP":
                    return ast.literal_eval(node.value)
    raise AssertionError("DTYPE_MAP not found in rendered IMPL_HEAD")


def test_dtype_map_contains_float64_alias(monkeypatch):
    module = load_builder(monkeypatch)
    dtype_map = extract_dtype_map(render_impl_head(module))
    assert "float64" in dtype_map, (
        "float64 key missing: get() -> None -> TypeError on [1]"
    )
    assert dtype_map["float64"] == ["DT_DOUBLE", "double"]
    # 与既有 "double" 行同映射：同一 GE DataType（DT_DOUBLE）的两个合法拼写
    assert dtype_map["float64"] == dtype_map["double"]


def test_dtype_map_keeps_canonical_entries(monkeypatch):
    module = load_builder(monkeypatch)
    dtype_map = extract_dtype_map(render_impl_head(module))
    # 既有主 dtype 不得被 float64 附带行扰动（表头 14 键为已知集合）
    for key in ("float32", "float16", "int32", "int64", "double"):
        assert key in dtype_map
    assert dtype_map["float32"] == ["DT_FLOAT", "float"]
    assert dtype_map["float16"] == ["DT_FLOAT16", "half"]
    assert dtype_map["int32"] == ["DT_INT32", "int32_t"]
