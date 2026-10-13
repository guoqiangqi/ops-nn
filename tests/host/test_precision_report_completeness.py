# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Only actual reported precision successes may pass the summary gate."""

import csv

import pytest

import importlib.util
from pathlib import Path


def load_file(relative, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    path = root / relative
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("metadata_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "content",
    [
        "case,precision_status\n",
        "case,precision_status\nmissing_status\n",
        "case,precision_status\ngood,PASS\nmissing_status\n",
    ],
)
def test_empty_or_truncated_results_fail(tmp_path, monkeypatch, content):
    helper = load_file("scripts/ci/ops_test_util.py", monkeypatch)
    report = tmp_path / "result.csv"
    report.write_text(content)
    assert helper.check_precision(str(report)) == 1


def test_missing_precision_column_is_not_summarized_as_pass(tmp_path, monkeypatch):
    helper = load_file("scripts/ci/ops_test_util.py", monkeypatch)
    report = tmp_path / "result.csv"
    report.write_text("case,time\nnot_verified,0.1\n")
    summary = tmp_path / "summary.csv"
    helper.summarize(str(report), "Demo", "kernel", str(summary))
    with summary.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["status"] == "FAIL"


def test_real_pass_and_fail_statuses_are_preserved(tmp_path, monkeypatch):
    helper = load_file("scripts/ci/ops_test_util.py", monkeypatch)
    report = tmp_path / "result.csv"
    report.write_text("case,precision_status\ngood,PASS\n")
    assert helper.check_precision(str(report)) == 0
    report.write_text("case,precision_status\nbad,FAIL\n")
    assert helper.check_precision(str(report)) == 1
