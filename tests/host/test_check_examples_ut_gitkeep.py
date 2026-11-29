# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression coverage for ignored .gitkeep files in arch35 example checks."""

import importlib.util
from pathlib import Path


def load_check_examples_ut(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts/ci/check_examples_ut.py"
    monkeypatch.syspath_prepend(str(root / "scripts/util"))
    spec = importlib.util.spec_from_file_location(
        "check_examples_ut_under_test", script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gitkeep_does_not_hide_arch35_only_examples(tmp_path, monkeypatch):
    checker = load_check_examples_ut(monkeypatch)
    op = tmp_path / "activation" / "Probe"
    examples = op / "examples"

    (op / "op_host").mkdir(parents=True)
    (op / "op_api").mkdir()
    (examples / "arch35").mkdir(parents=True)
    (op / "tests/ut").mkdir(parents=True)
    (op / "op_host/Probe_def.cpp").write_text(
        'AddConfig("ascend910b")', encoding="utf-8"
    )
    (op / "op_api/aclnn_probe.cpp").touch()
    (examples / "arch35/test.cpp").touch()
    (examples / ".gitkeep").touch()
    (op / "tests/ut/test.cpp").touch()

    issue = checker.check_op(str(op))

    assert issue is not None
    assert issue.arch35_only_examples
