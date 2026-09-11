#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Options and parametrisation for the rejection contract.

The case table lives in the paperwork repo (LongTailInfo), not here, so there is no default worth
guessing: `--cases` is required and its absence is an error with a usable message rather than a
confusing empty run.

The generator writes the rejects as two tables, one per direction, so `--cases` repeats. Passing
only one is legal and runs only that direction -- it is not silently the whole contract.
"""

import csv
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--cases", action="append", default=None,
                     help="path to a reject CSV; repeat for forward and backward")
    parser.addoption("--device", default="npu:0", help="device the tested leg runs on")


def pytest_generate_tests(metafunc):
    if "row" not in metafunc.fixturenames:
        return
    given = metafunc.config.getoption("--cases")
    if not given:
        raise pytest.UsageError(
            "--cases is required: point it at the reject tables that "
            "generate_torch_vf_cases.py writes into LongTailInfo/single_layer_lstm/测试用例/, e.g. "
            "--cases .../torch-vf-lstm-forward-reject.csv --cases .../torch-vf-lstm-backward-reject.csv"
        )
    rows = []
    for one in given:
        path = Path(one)
        if not path.exists():
            raise pytest.UsageError(f"--cases {path} does not exist")
        with path.open(encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    metafunc.parametrize("row", rows, ids=[r["testcase_name"] for r in rows])
