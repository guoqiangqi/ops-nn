# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
import pytest
import torch

TORCH_EXTENSION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACKAGE_DIR = os.path.join(TORCH_EXTENSION_DIR, "ascend_ops_nn")


def pytest_collection_modifyitems(config, items):
    keywordexpr = config.option.keyword
    markexpr = config.option.markexpr
    if keywordexpr or markexpr:
        return
    skip_performance = pytest.mark.skip(reason="needs --run-performance option to run")
    skip_stability = pytest.mark.skip(reason="needs --run-stability option to run")
    for item in items:
        if any(mark.name == "performance" for mark in item.iter_markers()):
            item.add_marker(skip_performance)
        if any(mark.name == "stability" for mark in item.iter_markers()):
            item.add_marker(skip_stability)


def pytest_addoption(parser):
    parser.addoption("--run-builder", action="store_true", default=False, help="run builder tests")
    parser.addoption("--run-performance", action="store_true", default=False, help="run performance tests")
    parser.addoption("--run-stability", action="store_true", default=False, help="run stability tests")


@pytest.fixture(scope="session")
def torch_extension_dir():
    return TORCH_EXTENSION_DIR


@pytest.fixture(scope="session")
def package_dir():
    return PACKAGE_DIR


@pytest.fixture(scope="session")
def cann_path():
    return os.environ.get("ASCEND_HOME_PATH", "")


@pytest.fixture(scope="session")
def npu_available():
    return torch.npu.is_available()


@pytest.fixture(scope="session")
def ascend_ops_nn_available():
    try:
        import ascend_ops_nn
        return True
    except ImportError:
        return False


@pytest.fixture(scope="session")
def torch_npu_available():
    try:
        import torch_npu
        return True
    except ImportError:
        return False


@pytest.fixture(scope="session")
def torchair_available():
    try:
        import torchair
        return True
    except ImportError:
        return False