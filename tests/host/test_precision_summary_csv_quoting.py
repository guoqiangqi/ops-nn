# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Round-trip real CSV fields containing separators and quotes."""

import csv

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


def test_summary_quotes_report_paths_and_case_names(tmp_path, monkeypatch):
    helper = load_file("scripts/ci/ops_test_util.py", monkeypatch)
    report = tmp_path / "result,quoted.csv"
    case_name = 'case,with "quotes"'
    with report.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "precision_status"])
        writer.writerow([case_name, "PASS"])
    summary = tmp_path / "summary.csv"
    helper.summarize(str(report), "Demo", "kernel", str(summary))
    with summary.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["testcase_name"] == case_name
    assert rows[0]["result_csv"] == str(report)
    assert rows[0]["status"] == "PASS"
    assert None not in rows[0]


def test_simple_case_remains_a_five_column_report(tmp_path, monkeypatch):
    helper = load_file("scripts/ci/ops_test_util.py", monkeypatch)
    report = tmp_path / "result.csv"
    report.write_text("case,precision_status\nnormal,FAIL\n")
    summary = tmp_path / "summary.csv"
    helper.summarize(str(report), "Demo", "aclnn", str(summary))
    with summary.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["status"] == "FAIL"
    assert len(rows[0]) == 5
