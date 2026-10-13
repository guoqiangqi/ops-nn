# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run real successful/failing child processes, without patching Popen."""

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
