# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it
# under the terms and conditions of CANN Open Software License Agreement
# Version 2.0. Please refer to the License for details.
"""Regression coverage for Python helpers in UT directories."""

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


def test_python_helper_does_not_count_as_ut(tmp_path, monkeypatch):
    checker = load_check_examples_ut(monkeypatch)
    op = tmp_path / "activation" / "Probe"
    op_host = op / "op_host"
    op_api = op / "op_api"
    examples = op / "examples"
    ut = op / "tests" / "ut"

    op_host.mkdir(parents=True)
    op_api.mkdir()
    examples.mkdir()
    ut.mkdir(parents=True)
    (op_host / "Probe_def.cpp").write_text("OP_ADD(Probe)", encoding="utf-8")
    (op_api / "aclnn_probe.cpp").touch()
    (examples / "test_aclnn_probe.cpp").touch()
    (ut / "helper.py").write_text("def helper(): return 1", encoding="utf-8")

    issue = checker.check_op(str(op))

    assert issue is not None
    assert issue.missing_ut

    (ut / "test_probe_tiling.cpp").touch()
    assert checker.check_op(str(op)) is None
