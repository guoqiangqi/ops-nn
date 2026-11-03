# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pytest options scoped to FlashKDAGrad tests."""

from pathlib import Path


_KDAG_TEST_DIR = Path(__file__).resolve().parent


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "whitebox: extended FlashKDAGrad coverage; include with --whitebox.",
    )


def pytest_addoption(parser):
    parser.addoption(
        "--whitebox",
        action="store_true",
        default=False,
        help="include extended FlashKDAGrad whitebox cases",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("whitebox", default=False):
        return

    selected = []
    deselected = []
    for item in items:
        if (
            Path(item.path).is_relative_to(_KDAG_TEST_DIR)
            and item.get_closest_marker("whitebox") is not None
        ):
            deselected.append(item)
        else:
            selected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
