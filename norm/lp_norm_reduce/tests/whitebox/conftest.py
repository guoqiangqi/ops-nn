#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""pytest 收集/结果记录器：由 pytest 运行过程自身写 results/pytest_collect.json 与
pytest_result.json（真实执行证据，非事后合成）。"""

import json
import pathlib

WB = pathlib.Path(__file__).resolve().parent
RESULTS = WB / "results"
RESULTS.mkdir(exist_ok=True)

_REPORTS = []  # (nodeid, outcome) 由 pytest 运行过程填充


def pytest_collection_modifyitems(session, config, items):
    collected = []
    for item in items:
        cid = (
            item.callspec.params.get("case_id")
            if hasattr(item, "callspec")
            else item.nodeid
        )
        collected.append({"case_id": str(cid)})
    json.dump(
        {"collected_case_ids": collected},
        open(RESULTS / "pytest_collect.json", "w"),
        indent=1,
        ensure_ascii=False,
    )


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        _REPORTS.append((report.nodeid, report.outcome))


def pytest_sessionfinish(session, exitstatus):
    by_node = dict(_REPORTS)
    results = []
    for item in session.items:
        cid = (
            item.callspec.params.get("case_id")
            if hasattr(item, "callspec")
            else item.nodeid
        )
        results.append(
            {"case_id": str(cid), "status": by_node.get(item.nodeid, "failed")}
        )
    json.dump(
        {"results": results},
        open(RESULTS / "pytest_result.json", "w"),
        indent=1,
        ensure_ascii=False,
    )
