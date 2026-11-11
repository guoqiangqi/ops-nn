# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Rewrite actual generated C++ files in paths containing spaces."""

import importlib.util
from pathlib import Path


def load_helper(filename, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts/util" / filename
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("remaining_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resource_rewrite_is_independent_of_shell_path_splitting(tmp_path, monkeypatch):
    helper = load_helper("modify_gen_aclnn_static.py", monkeypatch)
    build = tmp_path / "build directory with spaces"
    generated = build / "autogen" / "nested directory" / "aclnn_demo.cpp"
    generated.parent.mkdir(parents=True)
    generated.write_text(
        '#include "demo_op_resource.h"\nnamespace op {\nint value = demo_RESOURCES;\n}\n'
    )
    helper.modify_gen_aclnn(str(build))
    text = generated.read_text()
    assert '#include "op_resource_nn.h"' in text
    assert "AUTO_GEN_OP_RESOURCE(demo)" in text
    assert text.index("EXTERN_OP_RESOURCE(demo)") < text.index("namespace op")
    helper.modify_gen_aclnn(str(build))
    assert generated.read_text() == text


def test_file_without_operator_resource_header_is_preserved(tmp_path, monkeypatch):
    helper = load_helper("modify_gen_aclnn_static.py", monkeypatch)
    generated = tmp_path / "autogen" / "aclnn_other.cpp"
    generated.parent.mkdir()
    original = "#include <cstdint>\nnamespace op {}\n"
    generated.write_text(original)
    helper.modify_gen_aclnn(str(tmp_path))
    assert generated.read_text() == original
