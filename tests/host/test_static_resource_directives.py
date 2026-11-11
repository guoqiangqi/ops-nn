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

import pytest


@pytest.mark.parametrize(
    "lines,expected",
    [
        ('// #include "Wrong_op_resource.h"\nnamespace op {\n', (None, 2)),
        (
            '#include "Add_op_resource.h"\n// namespace op {\nnamespace op {\n',
            ("Add", 3),
        ),
        ('# include   "Add_op_resource.h"\nnamespace op {\n', ("Add", 2)),
    ],
)
def test_only_real_resource_directives_control_insertion(tmp_path, lines, expected):
    source = (
        Path(__file__).resolve().parents[2] / "scripts/util/modify_gen_aclnn_static.py"
    )
    spec = importlib.util.spec_from_file_location("actual_static_aclnn", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated = tmp_path / "aclnn_add.cpp"
    generated.write_text(lines, encoding="utf-8")
    assert module.search_file(generated) == expected


@pytest.mark.parametrize(
    "comment",
    [
        "// EXTERN_OP_RESOURCE(Add)\n",
        "// note " + chr(92) + "\nEXTERN_OP_RESOURCE(Add)\n",
        "// note " + chr(92) + "\r\nEXTERN_OP_RESOURCE(Add)\n",
        'const char *note = R"tag("quoted"\nEXTERN_OP_RESOURCE(Add)\n'
        'namespace op {\n)tag";\n',
        "/* EXTERN_OP_RESOURCE(Add) */\n",
        "#if " + chr(92) + "\n0\nEXTERN_OP_RESOURCE(Add)\n#endif\n",
        "#if 0\nEXTERN_OP_RESOURCE(Add)\n#endif\n",
        "#if 0\n#if 1\nEXTERN_OP_RESOURCE(Add)\n#endif\n#endif\n",
        "#if 1\n#else\nEXTERN_OP_RESOURCE(Add)\n#endif\n",
        "#if FEATURE\n#elif 0\nEXTERN_OP_RESOURCE(Add)\n#endif\n",
        "/*\nEXTERN_OP_RESOURCE(Add)\nnamespace op {\n*/\n",
        'const char *note = "EXTERN_OP_RESOURCE(Add)";\n',
        'const char *url = "https://example.invalid"; // EXTERN_OP_RESOURCE(Add)\n',
    ],
)
def test_commented_declaration_does_not_prevent_real_insertion(tmp_path, comment):
    source = (
        Path(__file__).resolve().parents[2] / "scripts/util/modify_gen_aclnn_static.py"
    )
    spec = importlib.util.spec_from_file_location("actual_static_aclnn", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated = tmp_path / "autogen" / "aclnn_add.cpp"
    generated.parent.mkdir()
    generated.write_text(
        '#include "Add_op_resource.h"\n' + comment + "namespace op {\n}\n",
        encoding="utf-8",
    )
    module.modify_gen_aclnn(tmp_path)
    expected = (
        '#include "op_resource_nn.h"\n'
        + comment.replace("\r\n", "\n")
        + "EXTERN_OP_RESOURCE(Add)\nnamespace op {\n}\n"
    )
    assert generated.read_text(encoding="utf-8") == expected
    module.modify_gen_aclnn(tmp_path)
    assert generated.read_text(encoding="utf-8") == expected


@pytest.mark.parametrize(
    "opening, closing",
    [("", ""), ("#if 0\n#else\n", "#endif\n"), ("#if 0\n#elif 1\n", "#endif\n")],
)
def test_existing_spaced_resource_declaration_is_not_duplicated(
    tmp_path, opening, closing
):
    source = (
        Path(__file__).resolve().parents[2] / "scripts/util/modify_gen_aclnn_static.py"
    )
    spec = importlib.util.spec_from_file_location("actual_static_aclnn", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated = tmp_path / "autogen" / "aclnn_add.cpp"
    generated.parent.mkdir()
    declaration = (
        opening + "EXTERN_OP_RESOURCE ( Add )\n" + closing + "namespace op {\n}\n"
    )
    generated.write_text('#include "Add_op_resource.h"\n' + declaration)
    module.modify_gen_aclnn(tmp_path)
    assert generated.read_text() == '#include "op_resource_nn.h"\n' + declaration
