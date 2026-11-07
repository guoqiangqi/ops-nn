# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared pytest configuration and markers for CANNBotDSL tests."""

import os
import sys

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-mc2", action="store_true", default=False,
        help="Collect MC2 tests explicitly; device/communication runs still require qrun-next.",
    )


class _SkippedMC2Item(pytest.Item):
    def runtest(self):
        pytest.skip("MC2 tests are opt-in on build hosts; use --run-mc2 to enable")

    def reportinfo(self):
        return self.path, 0, "MC2 tests (disabled)"


class _SkippedMC2Module(pytest.Module):
    def collect(self):
        return [_SkippedMC2Item.from_parent(self, name="mc2_disabled")]


def pytest_pycollect_makemodule(module_path, parent):
    # Skip before importing a test module, including explicit file selections.
    # Build hosts need not provide torch_npu, devices or communication support.
    if ("mega_recurrent_kda_replayssm_mc2" in module_path.parts
            and not parent.config.getoption("--run-mc2")):
        return _SkippedMC2Module.from_parent(parent, path=module_path)

_samples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "samples")
_samples_dir = os.path.abspath(_samples_dir)
if _samples_dir not in sys.path:
    sys.path.insert(0, _samples_dir)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "cannir_install: needs external CANNIR command-line tools, which are not distributed in the wheel.",
    )
    config.addinivalue_line(
        "markers",
        "ascendc_toolchain: exercises AscendC translation or compilation.",
    )
    config.addinivalue_line(
        "markers",
        "npu: needs Ascend NPU device / runtime.",
    )
    config.addinivalue_line(
        "markers",
        "slow: heavier/broader sweep (e.g. full shape-pool precision); deselect with -m 'not slow'.",
    )
    # PyTorch deprecates torch.jit.script_method; torch_npu (and similar) still hit torch.jit._script.
    # Not actionable in CANNBotDSL; remove when upstream stops emitting this.
    config.addinivalue_line(
        "filterwarnings",
        "ignore:.*torch\\.jit\\.script_method.*:DeprecationWarning:torch.jit._script",
    )


@pytest.fixture
def dump_ascendc(monkeypatch, tmp_path):
    monkeypatch.setenv("CANNBOTDSL_DUMP_ASCENDC", "1")


@pytest.fixture
def dump_mlir(monkeypatch, tmp_path):
    monkeypatch.setenv("CANNBOTDSL_DUMP_MLIR", "1")


@pytest.fixture
def auto_sync(monkeypatch, tmp_path):
    monkeypatch.setenv("CANNBOTDSL_AUTO_SYNC", "1")


@pytest.fixture
def auto_bufid_sync(monkeypatch, tmp_path):
    monkeypatch.setenv("CANNBOTDSL_AUTO_BUFID_SYNC", "1")


@pytest.fixture
def auto_intrablock_sync(monkeypatch, tmp_path):
    monkeypatch.setenv("CANNBOTDSL_AUTO_INTRABLOCKSYNC", "1")


@pytest.fixture
def pipe_stage_transform(monkeypatch):
    monkeypatch.setenv("CANNBOTDSL_PIPE_STAGE", "transform")


@pytest.fixture
def pipe_stage_translate(monkeypatch):
    monkeypatch.setenv("CANNBOTDSL_PIPE_STAGE", "translate")


@pytest.fixture
def pipe_stage_compile(monkeypatch):
    monkeypatch.setenv("CANNBOTDSL_PIPE_STAGE", "compile")
