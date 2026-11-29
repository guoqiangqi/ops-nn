# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression tests for the operator example and UT checker."""

from pathlib import Path

import pytest

from scripts.ci.check_examples_ut import check_op, has_ut_content


def prepare_operator(root: Path) -> Path:
    op = root / "activation" / "Probe"
    (op / "op_api").mkdir(parents=True)
    (op / "examples").mkdir()
    (op / "tests" / "ut" / "op_host").mkdir(parents=True)
    (op / "op_api" / "aclnn_probe.cpp").touch()
    (op / "examples" / "test_aclnn_probe.cpp").touch()
    return op


def test_python_helper_does_not_count_as_ut(tmp_path: Path) -> None:
    op = prepare_operator(tmp_path)
    helper = op / "tests" / "ut" / "op_host" / "helper.py"
    helper.write_text("def helper(): return 1\n", encoding="utf-8")

    issue = check_op(str(op))

    assert issue is not None
    assert issue.missing_ut
    assert not has_ut_content(str(helper.parent))


@pytest.mark.parametrize(
    "relative_path",
    [
        "op_host/test_probe_tiling.cpp",
        "op_host/op_api/test_aclnn_probe.cpp",
        "op_graph/test_probe_pass.cpp",
        "op_kernel/test_probe.cpp",
    ],
)
def test_cmake_style_cpp_test_counts_as_ut(tmp_path: Path, relative_path: str) -> None:
    test_file = tmp_path / relative_path
    test_file.parent.mkdir(parents=True)
    test_file.touch()

    assert has_ut_content(str(tmp_path))


def test_uncollected_cpp_helper_does_not_count_as_ut(tmp_path: Path) -> None:
    helper = tmp_path / "op_host" / "helper.cpp"
    helper.parent.mkdir(parents=True)
    helper.touch()

    assert not has_ut_content(str(tmp_path))
